/* attn_bench.m — op-level M4 harness for the MiniMax-H3 DiT attention.
 *
 * Registered benchmark for task attn-kernel-substrate-a.  Standalone ObjC +
 * Metal, built with build.sh.  Per point it runs:
 *   K0   MPSGraph BF16 SDPA (the incumbent) — the census's sweep.m graph
 *   REF  FP32 MPSGraph SDPA (inputs cast up) — the FP32 reference
 *   K1/K2/K3/N1/N2  custom NAX kernels from attn_nax.metal
 * and reports median ms, TF/s, speedup vs K0, error vs the FP32 reference
 * (rel-L2, max-abs, min per-row cosine), M4 = kernel error − K0 error, the
 * same error against a CPU double-precision attention on 64 sampled rows, and
 * (real points) a comparison of K0's output against the engine's own SDPA
 * dump.
 *
 * Points:  --all   -> the 3 random N *and* the 9 real (step, block) points
 *          --n a,b  -> random points only
 *          --real <dir> -> real points only
 * Random inputs are BF16 from a fixed-seed LCG, scaled per head to match the
 * real activations' per-head RMS when the dumps are available (TASK §1.2).
 *
 * Usage: attn_bench --all --metal kernels/attn_nax.metal [--real DIR] [--out F]
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const NSUInteger HEADS = 56;
static const NSUInteger HEAD_DIM = 128;
static const int WARMUP = 2;
static const int TIMED  = 5;
static const int CPU_ROWS = 64;

static uint64_t gSeed = 42;
static uint32_t nextRand(void) {
    gSeed = gSeed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(gSeed >> 33);
}
static void seedRand(uint64_t s) { gSeed = s; }

/* uniform FP32 in [-1,1) truncated to BF16 (high 16 bits), as uint16. */
static void fillBF16Scaled(void *raw, size_t elements, NSUInteger heads,
                           NSUInteger headDim, const float *gain) {
    uint16_t *out = (uint16_t *)raw;
    for (size_t i = 0; i < elements; i++) {
        NSUInteger h = (i / headDim) % heads;
        float v = ((float)(nextRand() % 2000001) / 1000000.0f) - 1.0f;
        v *= gain ? gain[h] : 1.0f;
        uint32_t bits; memcpy(&bits, &v, sizeof(bits));
        out[i] = (uint16_t)(bits >> 16);
    }
}
static inline float bf16ToFloat(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f; memcpy(&f, &bits, sizeof(f)); return f;
}
static double nowSeconds(void) { return CFAbsoluteTimeGetCurrent(); }
static int cmpDouble(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

typedef struct { double rel_l2, max_abs, min_cos; long n_nan, n_inf; } Err;

static Err errVsF32Rows(const uint16_t *got, const float *ref, size_t rows, size_t cols) {
    Err e = {0,0,1.0,0,0};
    double num = 0, den = 0, mincos = 1.0;
    for (size_t r = 0; r < rows; r++) {
        double dot=0, na=0, nb=0;
        for (size_t c = 0; c < cols; c++) {
            float g = bf16ToFloat(got[r*cols+c]);
            if (isnan(g)) e.n_nan++;
            if (isinf(g)) e.n_inf++;
            double d = (double)g - (double)ref[r*cols+c];
            num += d*d; den += (double)ref[r*cols+c]*(double)ref[r*cols+c];
            if (fabs(d) > e.max_abs) e.max_abs = fabs(d);
            dot += (double)g*ref[r*cols+c]; na += (double)g*g; nb += (double)ref[r*cols+c]*ref[r*cols+c];
        }
        if (na>0 && nb>0) { double cs = dot/(sqrt(na)*sqrt(nb)); if (cs<mincos) mincos=cs; }
    }
    e.rel_l2 = (den>0)? sqrt(num/den) : 0.0;
    e.min_cos = mincos;
    return e;
}
/* error of a head-major [heads, N, dim] output on the sampled rows vs the CPU
 * double reference */
static Err errVsCpuRows(const uint16_t *got, const double *cpuref,
                        const size_t *ch, const size_t *cr, int cnt,
                        size_t N, size_t D) {
    Err e = {0,0,1.0,0,0};
    double num = 0, den = 0;
    for (int i = 0; i < cnt; i++) {
        const uint16_t *row = got + ((size_t)ch[i]*N + cr[i])*D;
        for (size_t d = 0; d < D; d++) {
            double g = (double)bf16ToFloat(row[d]);
            double b = cpuref[(size_t)i*D + d];
            double diff = g - b;
            num += diff*diff; den += b*b;
            if (fabs(diff) > e.max_abs) e.max_abs = fabs(diff);
        }
    }
    e.rel_l2 = (den>0)? sqrt(num/den) : 0.0;
    return e;
}

static BOOL mpsSDPA(id<MTLCommandQueue> queue, NSUInteger N, MPSDataType dt,
                    id<MTLBuffer> bq, id<MTLBuffer> bk, id<MTLBuffer> bv,
                    id<MTLBuffer> bo, int warmups, int timed, double *median_ms) {
    NSArray<NSNumber *> *shape = @[@1, @(HEADS), @(N), @(HEAD_DIM)];
    MPSGraph *graph = [[MPSGraph alloc] init];
    MPSGraphTensor *q = [graph placeholderWithShape:shape dataType:dt name:nil];
    MPSGraphTensor *k = [graph placeholderWithShape:shape dataType:dt name:nil];
    MPSGraphTensor *v = [graph placeholderWithShape:shape dataType:dt name:nil];
    MPSGraphTensor *out = [graph scaledDotProductAttentionWithQueryTensor:q keyTensor:k
        valueTensor:v scale:1.0/sqrt((double)HEAD_DIM) name:nil];
    MPSGraphTensorData *dq = [[MPSGraphTensorData alloc] initWithMTLBuffer:bq shape:shape dataType:dt];
    MPSGraphTensorData *dk = [[MPSGraphTensorData alloc] initWithMTLBuffer:bk shape:shape dataType:dt];
    MPSGraphTensorData *dv = [[MPSGraphTensorData alloc] initWithMTLBuffer:bv shape:shape dataType:dt];
    MPSGraphTensorData *dout = [[MPSGraphTensorData alloc] initWithMTLBuffer:bo shape:shape dataType:dt];
    NSDictionary *feeds = @{q: dq, k: dk, v: dv};
    NSDictionary *results = @{out: dout};
    double times[64];
    for (int run = 0; run < warmups + timed; run++) {
        MPSCommandBuffer *cb = [MPSCommandBuffer commandBufferWithCommandBuffer:[queue commandBuffer]];
        [graph encodeToCommandBuffer:cb feeds:feeds targetOperations:nil
                   resultsDictionary:results executionDescriptor:nil];
        double w0 = nowSeconds();
        [cb commit]; [cb waitUntilCompleted];
        double w1 = nowSeconds();
        if (cb.error) return NO;
        if (run >= warmups) times[run-warmups] = (w1-w0)*1000.0;
    }
    qsort(times, timed, sizeof(double), cmpDouble);
    *median_ms = times[timed/2];
    return YES;
}

static void cpuDoubleRows(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                          NSUInteger N, const size_t *hs, const size_t *rs, int cnt,
                          double *out) {
    double scale = 1.0/sqrt((double)HEAD_DIM);
    for (int i = 0; i < cnt; i++) {
        NSUInteger h = hs[i], r = rs[i];
        const uint16_t *qr = q + ((size_t)h*N + r)*HEAD_DIM;
        const uint16_t *kb = k + (size_t)h*N*HEAD_DIM;
        const uint16_t *vb = v + (size_t)h*N*HEAD_DIM;
        double *s = malloc(sizeof(double)*N);
        double mx = -1e300;
        for (NSUInteger j = 0; j < N; j++) {
            double acc = 0; const uint16_t *kj = kb + (size_t)j*HEAD_DIM;
            for (NSUInteger d = 0; d < HEAD_DIM; d++) acc += (double)bf16ToFloat(qr[d])*(double)bf16ToFloat(kj[d]);
            s[j] = acc*scale; if (s[j] > mx) mx = s[j];
        }
        double sum = 0;
        for (NSUInteger j = 0; j < N; j++) { s[j] = exp(s[j]-mx); sum += s[j]; }
        for (NSUInteger d = 0; d < HEAD_DIM; d++) {
            double acc = 0;
            for (NSUInteger j = 0; j < N; j++) acc += s[j]*(double)bf16ToFloat(vb[(size_t)j*HEAD_DIM + d]);
            out[(size_t)i*HEAD_DIM + d] = acc/sum;
        }
        free(s);
    }
}

typedef struct { const char *name; BOOL needs_int8; BOOL is_ref; } KernelDef;
static NSString *gResultsPath = nil, *gFilter = nil, *gRealDir = nil;
static int gNoReal = 0;
static char gRealNames[16][4][80];
static int gRealCount = 0;
static float gGainQ[HEADS], gGainK[HEADS], gGainV[HEADS];
static int gHaveGain = 0;

static BOOL runCustom(id<MTLComputePipelineState> ps, NSUInteger N,
                      id<MTLBuffer> bq, id<MTLBuffer> bk, id<MTLBuffer> bv, id<MTLBuffer> bo,
                      id<MTLBuffer> bkmean, id<MTLBuffer> bqscratch, id<MTLBuffer> bqkten,
                      id<MTLCommandQueue> queue, BOOL is_ref, int warmups, int timed, double *median_ms) {
    double times[64];
    for (int run = 0; run < warmups + timed; run++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        struct { uint32_t n, heads; float scale; } args;
        args.n = (uint32_t)N; args.heads = (uint32_t)HEADS; args.scale = 1.0f/sqrtf((float)HEAD_DIM);
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        if (bkmean)   [enc setBuffer:bkmean   offset:0 atIndex:5];
        if (bqscratch)[enc setBuffer:bqscratch offset:0 atIndex:6];
        if (bqkten)   [enc setBuffer:bqkten   offset:0 atIndex:7];
        if (is_ref) {
            [enc dispatchThreads:MTLSizeMake(N, HEADS, 1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((N+63)/64, HEADS, 1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [enc endEncoding];
        double w0 = nowSeconds();
        [cb commit]; [cb waitUntilCompleted];
        double w1 = nowSeconds();
        if (cb.error) { fprintf(stderr, "kernel error: %s\n", cb.error.localizedDescription.UTF8String); return NO; }
        if (run >= warmups) times[run-warmups] = (w1-w0)*1000.0;
    }
    qsort(times, timed, sizeof(double), cmpDouble);
    *median_ms = times[timed/2];
    return YES;
}

static void perHeadRms(const uint16_t *x, size_t N, double *rms) {
    for (size_t h = 0; h < HEADS; h++) {
        const uint16_t *b = x + h*N*HEAD_DIM;
        double s = 0;
        for (size_t i = 0; i < N*HEAD_DIM; i++) { double v = bf16ToFloat(b[i]); s += v*v; }
        rms[h] = sqrt(s / (double)(N*HEAD_DIM));
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *metalPath = "kernels/attn_nax.metal";
        NSUInteger Ns[16]; int nCount = 0;
        BOOL all = NO, wantRandom = NO;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--all")) { all = YES; wantRandom = YES; }
            else if (!strcmp(argv[i], "--metal") && i+1 < argc) metalPath = argv[++i];
            else if (!strcmp(argv[i], "--out") && i+1 < argc) gResultsPath = [NSString stringWithUTF8String:argv[++i]];
            else if (!strcmp(argv[i], "--kernels") && i+1 < argc) gFilter = [NSString stringWithUTF8String:argv[++i]];
            else if (!strcmp(argv[i], "--real") && i+1 < argc) gRealDir = [NSString stringWithUTF8String:argv[++i]];
            else if (!strcmp(argv[i], "--no-real")) gNoReal = 1;
            else if (!strcmp(argv[i], "--n") && i+1 < argc) {
                wantRandom = YES;
                char *s = strdup(argv[++i]); char *tok = strtok(s, ",");
                while (tok && nCount < 16) { Ns[nCount++] = (NSUInteger)atoll(tok); tok = strtok(NULL, ","); }
            }
        }
        if (all && nCount == 0) { Ns[nCount++] = 4358; Ns[nCount++] = 34900; Ns[nCount++] = 111350; }
        if (!wantRandom && !gRealDir) { wantRandom = YES; Ns[nCount++] = 34900; }
        if (gNoReal) gRealDir = nil;
        if (!gRealDir && !gNoReal) {
            NSFileManager *fm = [NSFileManager defaultManager];
            NSString *d = @"runs/attn-kernel-substrate-a/dumps-m4";
            if ([fm fileExistsAtPath:[d stringByAppendingPathComponent:@"q-s0-b2.bf16"]]) gRealDir = d;
        }
        if (gRealDir) {
            const char *steps = getenv("H3_DIAG_STEPS"); if (!steps || !*steps) steps = "0,10,19";
            const char *blocks = getenv("H3_DIAG_BLOCKS"); if (!blocks || !*blocks) blocks = "2,25,47";
            int sv[8], bv[8], ns = 0, nb = 0;
            { char *t = strdup(steps), *tok = strtok(t, ","); while (tok && ns < 8) { sv[ns++] = atoi(tok); tok = strtok(NULL, ","); } }
            { char *t = strdup(blocks), *tok = strtok(t, ","); while (tok && nb < 8) { bv[nb++] = atoi(tok); tok = strtok(NULL, ","); } }
            for (int a = 0; a < ns; a++) for (int b = 0; b < nb; b++) {
                snprintf(gRealNames[gRealCount][0], 80, "q-s%d-b%d.bf16", sv[a], bv[b]);
                snprintf(gRealNames[gRealCount][1], 80, "k-s%d-b%d.bf16", sv[a], bv[b]);
                snprintf(gRealNames[gRealCount][2], 80, "v-s%d-b%d.bf16", sv[a], bv[b]);
                snprintf(gRealNames[gRealCount][3], 80, "s%d-b%d", sv[a], bv[b]);
                gRealCount++;
            }
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metalPath]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { printf("{\"error\":\"cannot read %s\"}\n", metalPath); return 1; }
        MTLCompileOptions *opt = [[MTLCompileOptions alloc] init];
        opt.mathMode = MTLMathModeSafe;
        opt.preprocessorMacros = @{ @"H3_METAL_HAS_TENSOR": @"1" };
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { printf("{\"error\":\"metal compile: %s\"}\n", err.localizedDescription.UTF8String); return 1; }

        KernelDef defs[] = {
            { "attn_nax_bf16",            NO,  NO },
            { "attn_nax_bf16_par",        NO,  NO },
            { "attn_nax_bf16_nosoftmax",  NO,  NO },
            { "attn_nax_int8qk",          YES, NO },
            { "attn_nax_int8qk_pv",       YES, NO },
            { "attn_nax_int8_perscale",   YES, NO },
            { "attn_nax_qkbits6",         YES, NO },
            { "attn_nax_qkbits4",         YES, NO },
        };
        int nKernels = sizeof(defs)/sizeof(defs[0]);
        id<MTLComputePipelineState> pss[16]; BOOL have[16];
        for (int i = 0; i < nKernels; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:defs[i].name]];
            have[i] = (fn != nil); pss[i] = nil;
            if (have[i]) {
                NSError *pe = nil;
                pss[i] = [dev newComputePipelineStateWithFunction:fn error:&pe];
                if (!pss[i]) { fprintf(stderr, "pipeline %s: %s\n", defs[i].name, pe.localizedDescription.UTF8String); have[i] = NO; }
            }
        }

        /* per-head gains from the real dumps so the random points match the real
         * activations' per-head RMS (TASK §1.2); uniform[-1,1) has RMS 1/sqrt(3). */
        if (gRealDir && gRealCount) {
            size_t n = (size_t)HEADS*34900*HEAD_DIM;
            uint16_t *tmp = malloc(n*2);
            for (int which = 0; which < 3; which++) {
                NSString *nm = which==0?@"q-s0-b2.bf16":(which==1?@"k-s0-b2.bf16":@"v-s0-b2.bf16");
                NSData *d = [NSData dataWithContentsOfFile:[gRealDir stringByAppendingPathComponent:nm]];
                if (!d || d.length != n*2) continue;
                [d getBytes:tmp length:n*2];
                double rms[HEADS]; perHeadRms(tmp, 34900, rms);
                float *gain = which==0?gGainQ:(which==1?gGainK:gGainV);
                for (size_t h = 0; h < HEADS; h++) gain[h] = (float)(rms[h]*sqrt(3.0));
                gHaveGain = 1;
            }
            free(tmp);
        }

        size_t ocap = 4u<<20, olen = 0, opos = 0;
        char *out = malloc(ocap);
        #define OAPP(...) do { int _n = snprintf(out+olen, ocap-olen, __VA_ARGS__); \
            if (_n < 0) _n = 0; olen += (size_t)_n; } while (0)
        /* flush incrementally so a timeout still leaves partial results */
        #define OFLUSH() do { fwrite(out+opos, 1, olen-opos, stdout); fflush(stdout); opos = olen; } while (0)
        OAPP("{\"device\":\"%s\",\"heads\":%lu,\"head_dim\":%lu,\"warmups\":%d,\"timed\":%d,"
             "\"random_inputs\":\"%s\",\"points\":[",
             [dev name].UTF8String, (unsigned long)HEADS, (unsigned long)HEAD_DIM, WARMUP, TIMED,
             gHaveGain ? "rms_matched_to_real_m4_per_head" : "uniform_-1_1");

        int pointIndex = 0;
        for (int kind = 0; kind < 2; kind++) {
            if (kind == 0 && !wantRandom) continue;
            if (kind == 1 && !gRealDir) continue;
            int count = kind == 0 ? nCount : gRealCount;
            for (int pi = 0; pi < count; pi++) {
                NSUInteger N = kind == 0 ? Ns[pi] : 34900;
                size_t elems = HEADS * N * HEAD_DIM, bytes = elems*2, fbytes = elems*4;
                uint16_t *hq = malloc(bytes), *hk = malloc(bytes), *hv = malloc(bytes);
                char ptag[96];
                if (kind == 1) {
                    NSString *d = gRealDir;
                    FILE *fa = fopen([[d stringByAppendingPathComponent:[NSString stringWithUTF8String:gRealNames[pi][0]]] UTF8String], "rb");
                    FILE *fb = fopen([[d stringByAppendingPathComponent:[NSString stringWithUTF8String:gRealNames[pi][1]]] UTF8String], "rb");
                    FILE *fc = fopen([[d stringByAppendingPathComponent:[NSString stringWithUTF8String:gRealNames[pi][2]]] UTF8String], "rb");
                    if (!fa||!fb||!fc || fread(hq,1,bytes,fa)!=bytes || fread(hk,1,bytes,fb)!=bytes || fread(hv,1,bytes,fc)!=bytes) {
                        printf("{\"error\":\"cannot load real point %d\"}\n", pi); return 1; }
                    fclose(fa); fclose(fb); fclose(fc);
                    snprintf(ptag, sizeof(ptag), "\"point\":\"%s\",\"kind\":\"real\",", gRealNames[pi][3]);
                } else {
                    seedRand(42);
                    fillBF16Scaled(hq, elems, HEADS, HEAD_DIM, gHaveGain?gGainQ:NULL);
                    fillBF16Scaled(hk, elems, HEADS, HEAD_DIM, gHaveGain?gGainK:NULL);
                    fillBF16Scaled(hv, elems, HEADS, HEAD_DIM, gHaveGain?gGainV:NULL);
                    snprintf(ptag, sizeof(ptag), "\"kind\":\"random\",");
                }
                float *fq = malloc(fbytes), *fk = malloc(fbytes), *fv = malloc(fbytes);
                for (size_t i = 0; i < elems; i++) { fq[i]=bf16ToFloat(hq[i]); fk[i]=bf16ToFloat(hk[i]); fv[i]=bf16ToFloat(hv[i]); }

                id<MTLBuffer> bq = [dev newBufferWithBytes:hq length:bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bk = [dev newBufferWithBytes:hk length:bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bv = [dev newBufferWithBytes:hv length:bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bo32 = [dev newBufferWithLength:fbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bfq = [dev newBufferWithBytes:fq length:fbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bfk = [dev newBufferWithBytes:fk length:fbytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> bfv = [dev newBufferWithBytes:fv length:fbytes options:MTLResourceStorageModeShared];

                double k0_ms = 0;
                mpsSDPA(queue, N, MPSDataTypeBFloat16, bq,bk,bv,bo, WARMUP,TIMED, &k0_ms);
                float *ref = malloc(fbytes);
                { double r_ms=0; mpsSDPA(queue, N, MPSDataTypeFloat32, bfq,bfk,bfv,bo32, 1,1, &r_ms); memcpy(ref, bo32.contents, fbytes); }

                size_t ch[CPU_ROWS], cr[CPU_ROWS];
                for (int i = 0; i < CPU_ROWS; i++) { ch[i] = nextRand()%HEADS; cr[i] = nextRand()%N; }
                double *cpuref = malloc(sizeof(double)*CPU_ROWS*HEAD_DIM);
                cpuDoubleRows(hq,hk,hv,N,ch,cr,CPU_ROWS,cpuref);

                uint16_t *k0out = (uint16_t *)bo.contents;
                Err e0 = errVsF32Rows(k0out, ref, (size_t)HEADS*N, HEAD_DIM);
                Err e0cpu = errVsCpuRows(k0out, cpuref, ch, cr, CPU_ROWS, N, HEAD_DIM);
                double refVsCpu = 0;
                {
                    double num=0, den=0;
                    for (int i = 0; i < CPU_ROWS; i++)
                        for (size_t d = 0; d < HEAD_DIM; d++) {
                            double a = ref[((size_t)ch[i]*N + cr[i])*HEAD_DIM + d];
                            double b = cpuref[(size_t)i*HEAD_DIM + d];
                            num += (a-b)*(a-b); den += b*b;
                        }
                    refVsCpu = (den>0)? sqrt(num/den) : 0.0;
                }

                /* real points: compare K0 against the engine's own SDPA dump.
                 * Under the oracle flags the engine writes transpose(attention)
                 * shaped [1, N, heads, dim] (h3_gpu.m h3_gpu_sdpa_graph), so the
                 * first N*heads*dim BF16 elements are row-major [N, heads, dim]. */
                long sdpa_mismatch = -1; double sdpa_rel = -1, sdpa_maxabs = -1;
                if (kind == 1) {
                    NSString *sp = [gRealDir stringByAppendingPathComponent:
                        [NSString stringWithFormat:@"sdpa-%s.bf16", gRealNames[pi][3]]];
                    NSData *sd = [NSData dataWithContentsOfFile:sp options:NSDataReadingMappedIfSafe error:nil];
                    if (sd && sd.length >= bytes) {
                        const uint16_t *eng = (const uint16_t *)sd.bytes;
                        sdpa_mismatch = 0;
                        double num=0, den=0; sdpa_maxabs = 0;
                        for (size_t r = 0; r < N; r++)
                            for (size_t h = 0; h < HEADS; h++) {
                                const uint16_t *g = k0out + (h*N + r)*HEAD_DIM;
                                const uint16_t *e = eng + (r*HEADS + h)*HEAD_DIM;
                                for (size_t d = 0; d < HEAD_DIM; d++) {
                                    if (g[d] != e[d]) sdpa_mismatch++;
                                    double a = bf16ToFloat(g[d]), b = bf16ToFloat(e[d]);
                                    num += (a-b)*(a-b); den += b*b;
                                    if (fabs(a-b) > sdpa_maxabs) sdpa_maxabs = fabs(a-b);
                                }
                            }
                        sdpa_rel = (den>0)? sqrt(num/den) : 0.0;
                    }
                }

                OAPP("%s{%s\"N\":%lu,\"k0_ms\":%.4f,\"k0_tf\":%.3f,"
                     "\"k0_err_rel_l2\":%.6g,\"k0_err_max_abs\":%.6g,\"k0_err_min_cos\":%.8g,"
                     "\"k0_rel_l2_vs_cpu_rows\":%.6g,\"ref32_rel_l2_vs_cpu_rows\":%.6g,"
                     "\"sdpa_vs_engine_mismatch\":%ld,\"sdpa_vs_engine_rel_l2\":%.6g,\"sdpa_vs_engine_max_abs\":%.6g,"
                     "\"kernels\":[",
                     pointIndex ? ",\n" : "", ptag, (unsigned long)N, k0_ms,
                     4.0*(double)N*(double)N*HEADS*HEAD_DIM/(k0_ms/1000.0)/1e12,
                     e0.rel_l2, e0.max_abs, e0.min_cos,
                     e0cpu.rel_l2, refVsCpu,
                     sdpa_mismatch, sdpa_rel, sdpa_maxabs);
                pointIndex++;

                NSUInteger nq = (N + 63) / 64;
                id<MTLBuffer> bkmean = [dev newBufferWithLength:HEADS*HEAD_DIM*4 options:MTLResourceStorageModeShared];
                float *kmeanp = (float *)bkmean.contents;
                for (NSUInteger h = 0; h < HEADS; h++) {
                    double *acc = calloc(HEAD_DIM, sizeof(double));
                    const uint16_t *kb = hk + h*N*HEAD_DIM;
                    for (NSUInteger j = 0; j < N; j++)
                        for (NSUInteger c = 0; c < HEAD_DIM; c++) acc[c] += (double)bf16ToFloat(kb[j*HEAD_DIM+c]);
                    for (NSUInteger c = 0; c < HEAD_DIM; c++) kmeanp[h*HEAD_DIM+c] = (float)(acc[c]/(double)N);
                    free(acc);
                }
                id<MTLBuffer> bqkten = [dev newBufferWithLength:2*4 options:MTLResourceStorageModeShared];
                { float qa=0, ka=0;
                  for (size_t i = 0; i < elems; i++) { float x=bf16ToFloat(hq[i]); if (fabsf(x)>qa) qa=fabsf(x);
                                                        x=bf16ToFloat(hk[i]); if (fabsf(x)>ka) ka=fabsf(x); }
                  ((float *)bqkten.contents)[0]=qa; ((float *)bqkten.contents)[1]=ka; }
                id<MTLBuffer> bqscratch = [dev newBufferWithLength:(size_t)HEADS*nq*64*HEAD_DIM options:MTLResourceStorageModePrivate];

                BOOL firstK = YES;
                for (int k = 0; k < nKernels; k++) {
                    if (!have[k]) continue;
                    if (gFilter && ![gFilter containsString:[NSString stringWithUTF8String:defs[k].name]]) continue;
                    double ms = 0;
                    memset(bo.contents, 0, bytes);
                    BOOL ok = runCustom(pss[k], N, bq,bk,bv,bo, defs[k].needs_int8?bkmean:nil,
                                        defs[k].needs_int8?bqscratch:nil, defs[k].needs_int8?bqkten:nil,
                                        queue, defs[k].is_ref, WARMUP, TIMED, &ms);
                    if (!ok) { OAPP("%s{\"name\":\"%s\",\"status\":\"error\"}", firstK?"":",", defs[k].name); firstK=NO; continue; }
                    uint16_t *got = (uint16_t *)bo.contents;
                    Err e = errVsF32Rows(got, ref, (size_t)HEADS*N, HEAD_DIM);
                    Err ecpu = errVsCpuRows(got, cpuref, ch, cr, CPU_ROWS, N, HEAD_DIM);
                    double tf = 4.0*(double)N*(double)N*HEADS*HEAD_DIM/(ms/1000.0)/1e12;
                    OAPP("%s{\"name\":\"%s\",\"status\":\"ok\",\"median_ms\":%.4f,\"tf\":%.3f,\"speedup_vs_k0\":%.4f,"
                         "\"rel_l2\":%.6g,\"max_abs\":%.6g,\"min_cos\":%.8g,"
                         "\"m4_rel_l2\":%.6g,\"m4_max_abs\":%.6g,"
                         "\"rel_l2_vs_cpu_rows\":%.6g,\"m4_rel_l2_vs_cpu_rows\":%.6g,"
                         "\"nan\":%ld,\"inf\":%ld}",
                         firstK?"":",", defs[k].name, ms, tf, k0_ms/ms,
                         e.rel_l2, e.max_abs, e.min_cos,
                         e.rel_l2 - e0.rel_l2, e.max_abs - e0.max_abs,
                         ecpu.rel_l2, ecpu.rel_l2 - e0cpu.rel_l2, e.n_nan, e.n_inf);
                    firstK = NO;
                    OFLUSH();
                }
                OAPP("]}");
                OFLUSH();
                free(hq); free(hk); free(hv); free(fq); free(fk); free(fv); free(ref); free(cpuref);
            }
        }
        OAPP("\n]}\n");
        fwrite(out, 1, olen, stdout);
        if (gResultsPath) { FILE *rf = fopen([gResultsPath UTF8String], "wb"); if (rf) { fwrite(out, 1, olen, rf); fclose(rf); } }
        free(out);
    }
    return 0;
}
