// MPSGraph SDPA throughput sweep — the DiT attention of vendored h3.c, standalone.
//
// Replicates exactly what `h3_gpu_sdpa_graph` builds for the DiT call
// (`h3_gpu_sdpa_bf16_head_major_output` from `h3_dit.c`):
//   BF16, batch = 1, inputs head-major [1, heads, N, head_dim],
//   `scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:scale:` with NO mask,
//   scale = 1/sqrt(head_dim), output head-major (no output transpose).
// heads/head_dim are the engine's `HEADS = 56`, `HEAD_DIM = 128` (`h3_dit.c` enum).
//
//   clang -fobjc-arc -O2 -o sweep sweep.m -framework Foundation -framework Metal \
//         -framework MPS -framework MPSGraph
//   ./sweep                 # 2 warm-ups + 5 timed waits per N, median reported
//
// Random BF16 inputs from a fixed-seed LCG. Timed via the command buffer's own
// via the wall clock around commit -> drained wait (GPUStartTime/GPUEndTime are 0 on this device).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>


#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const NSUInteger HEADS = 56;
static const NSUInteger HEAD_DIM = 128;

static uint64_t gSeed = 42;
static uint32_t nextRand(void) {
    gSeed = gSeed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(gSeed >> 33);
}

// FP32 in [-1, 1) truncated to BF16 (high 16 bits), written as uint16.
static void fillBF16(void *raw, size_t elements) {
    uint16_t *out = (uint16_t *)raw;
    for (size_t i = 0; i < elements; i++) {
        float value = ((float)(nextRand() % 2000001) / 1000000.0f) - 1.0f;
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        out[i] = (uint16_t)(bits >> 16);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSUInteger ns[8];
        int nCount = 0;
        if (argc > 1) {
            for (int i = 1; i < argc && nCount < 8; i++) ns[nCount++] = (NSUInteger)atoll(argv[i]);
        } else {
            ns[nCount++] = 4358;    // stage 1's s2 sequence
            ns[nCount++] = 34900;   // census m4 sequence
            ns[nCount++] = 60000;
            ns[nCount++] = 85000;
            ns[nCount++] = 110500;  // p362 sequence
        }
        float scale = 1.0f / sqrtf((float)HEAD_DIM);

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { printf("no Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        printf("{\"device\":\"%s\",\"heads\":%lu,\"head_dim\":%lu,\"scale\":%.9g,\"bf16_peak_tf\":125.0,\"results\":[\n",
               [[device name] UTF8String], (unsigned long)HEADS, (unsigned long)HEAD_DIM, scale);

        int first = 1;
        for (int index = 0; index < nCount; index++) {
            NSUInteger N = ns[index];
            @autoreleasepool {
                NSArray<NSNumber *> *shape = @[@1, @(HEADS), @(N), @(HEAD_DIM)];
                MPSGraph *graph = [[MPSGraph alloc] init];
                MPSGraphTensor *q = [graph placeholderWithShape:shape dataType:MPSDataTypeBFloat16 name:nil];
                MPSGraphTensor *k = [graph placeholderWithShape:shape dataType:MPSDataTypeBFloat16 name:nil];
                MPSGraphTensor *v = [graph placeholderWithShape:shape dataType:MPSDataTypeBFloat16 name:nil];
                MPSGraphTensor *out = [graph scaledDotProductAttentionWithQueryTensor:q
                                                                           keyTensor:k
                                                                         valueTensor:v
                                                                               scale:scale
                                                                                name:nil];

                NSUInteger elements = HEADS * N * HEAD_DIM;
                NSUInteger bytes = elements * 2;
                id<MTLBuffer> bq = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> bk = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> bv = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                id<MTLBuffer> bo = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                if (!bq || !bk || !bv || !bo) {
                    printf("%s{\"N\":%lu,\"status\":\"allocation_failed\",\"bytes_per_tensor\":%lu}",
                           first ? "" : ",\n", (unsigned long)N, (unsigned long)bytes);
                    first = 0;
                    continue;
                }
                // Stage deterministic BF16 host data through a shared staging copy.
                id<MTLBuffer> stage = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                uint16_t *raw = (uint16_t *)stage.contents;
                id<MTLCommandQueue> q2 = queue;
                id<MTLCommandBuffer> upload = [q2 commandBuffer];
                id<MTLBlitCommandEncoder> blit;
                for (int which = 0; which < 3; which++) {
                    fillBF16(raw, elements);
                    blit = [upload blitCommandEncoder];
                    id<MTLBuffer> dst = which == 0 ? bq : (which == 1 ? bk : bv);
                    [blit copyFromBuffer:stage sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
                    [blit endEncoding];
                }
                [upload commit];
                [upload waitUntilCompleted];

                MPSGraphTensorData *dq = [[MPSGraphTensorData alloc] initWithMTLBuffer:bq shape:shape dataType:MPSDataTypeBFloat16];
                MPSGraphTensorData *dk = [[MPSGraphTensorData alloc] initWithMTLBuffer:bk shape:shape dataType:MPSDataTypeBFloat16];
                MPSGraphTensorData *dv = [[MPSGraphTensorData alloc] initWithMTLBuffer:bv shape:shape dataType:MPSDataTypeBFloat16];
                MPSGraphTensorData *dout = [[MPSGraphTensorData alloc] initWithMTLBuffer:bo shape:shape dataType:MPSDataTypeBFloat16];
                NSDictionary *feeds = @{q: dq, k: dk, v: dv};
                NSDictionary *results = @{out: dout};

                double times[5];
                int ok = 1;
                int used_wall = 0;
                for (int run = 0; run < 7; run++) {          // 2 warm-ups + 5 timed
                    MPSCommandBuffer *command = [MPSCommandBuffer commandBufferWithCommandBuffer:[q2 commandBuffer]];
                    [graph encodeToCommandBuffer:command feeds:feeds targetOperations:nil
                               resultsDictionary:results executionDescriptor:nil];
                    double wall0 = CFAbsoluteTimeGetCurrent();
                    [command commit];
                    [command waitUntilCompleted];
                    double wall1 = CFAbsoluteTimeGetCurrent();
                    if (command.error) { ok = 0; break; }
                    // `MTLCommandBuffer.GPUStartTime/GPUEndTime` are NOT populated on this
                    // device (measured 0.000 ms on every completed buffer, debug run 2026-11-28),
                    // so the timer is the enclosing wall clock around commit -> drained wait.
                    // Nothing else is in flight on this queue, so that span is submission +
                    // GPU execution; it reproduced to +-0.3% over 8 consecutive calls.
                    used_wall = 1;
                    if (run >= 2) times[run - 2] = (wall1 - wall0) * 1000.0;
                }
                if (!ok) {
                    printf("%s{\"N\":%lu,\"status\":\"encode_error\"}", first ? "" : ",\n", (unsigned long)N);
                    first = 0;
                    continue;
                }
                for (int i = 0; i < 5; i++)
                    for (int j = i + 1; j < 5; j++)
                        if (times[j] < times[i]) { double t = times[i]; times[i] = times[j]; times[j] = t; }
                double median = times[2];
                double flops = 4.0 * (double)N * (double)N * (double)HEADS * (double)HEAD_DIM;
                double tf = flops / (median / 1000.0) / 1e12;
                printf("%s{\"N\":%lu,\"status\":\"ok\",\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,"
                       "\"flops\":%.6g,\"tf_per_s\":%.3f,\"frac_of_125tf\":%.4f,"
                       "\"bytes_per_tensor\":%lu,\"timer\":\"%s\",\"samples_ms\":[%.4f,%.4f,%.4f,%.4f,%.4f]}",
                       first ? "" : ",\n", (unsigned long)N, median, times[0], times[4], flops, tf, tf / 125.0,
                       (unsigned long)bytes, used_wall ? "wall" : "gpu", times[0], times[1], times[2], times[3], times[4]);
                first = 0;
                fflush(stdout);
            }
        }
        printf("\n]}\n");
    }
    return 0;
}
