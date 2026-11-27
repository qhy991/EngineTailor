import json,sys,subprocess
STATE='campaigns/minimax-h3-native-m5ultra/campaign_state.json'
E='campaigns/minimax-h3-native-m5ultra/evidence/phase0-baseline.md'
O='campaigns/minimax-h3-native-m5ultra/OBJECTIVE.md'
I='targets/minimax-h3-native-m5ultra-v1/ecosystem/intake.json'
OUT='campaigns/minimax-h3-native-m5ultra/evidence/recipe-classification.md'
R=lambda d,why: ('relevant','PRECONDITION_MATCH',d,why,E)
CUDA="CUDA/sm_xx mechanism (CUDA graphs, cuBLASLt/Triton/FlashInfer/DeepGEMM, FP8 tensor cores); the target is vendored C/Objective-C/Metal h3.c on Apple M5 Ultra with no CUDA path"
LLM="LLM token-loop mechanism (decode/prefill/KV/MTP/speculative/GDN/MoE); the target is a single-shot 20-step video+audio DiT with no token decode loop"
MLX="MLX-runtime mechanism (mx.compile, lazy graph, MLX allocator/commit policy); h3.c drives Metal directly with its own buffers, MPSGraph caches and command buffers, no MLX"
TORCH="PyTorch-specific mechanism (autocast, inference-mode views, zeros_like strides); h3.c has no PyTorch"
ANE="Admission is Layer E only (byte-identical frames + PCM; Layer N calibrated unusable): the ANE computes in FP16 against this BF16 model, so any ANE-executed op changes bytes (direction ane-dit-offload, CONTRACT_FORBIDDEN)"
KERN="A replacement GEMM/attention/conv kernel with a different tiling or reduction order changes bytes; admission is Layer E only (byte-identical), so it is inadmissible until a calibrated Layer T exists (direction layer-t-gate)"
SCHED="OBJECTIVE: schedule knobs (--reuse, --core-reuse, --layers, --token-reduction) compute less of the model and are refused by default; they also cannot pass Layer E"
HOSTOK="Precondition false: h3 denoise and VAE stages are not host-launch-bound (host encode <= 0.05 s per denoise run of 20 submissions; video VAE decoder encode 0.05 s over 8 submissions, phase0-baseline.md), so graph-capture/host-hoist headroom is absent"
c={}
def nm(reason,code,why,ev): return ('not_applicable',code,None,why,ev)
# ---- relevant
rel={
 'text-encoder-layer-prefetch-overlap':('dit-load-weight-prep','Overlap weight streaming of a one-time per-request phase with independent compute: same construction as starting the text-independent DiT core load during the VAE/vision/text encoders'),
 'macos-compressor-first-touch-voids-cross-process-ttft':('dit-load-weight-prep','Fresh-process first touch of multi-GiB mapped weights is this target\'s DiT load; cross-process page-cache/compressor state must be controlled (judge pairs AB/BA in one window)'),
 'shape-scoped-fast-path-ships-stock-fallback':('dit-load-weight-prep','The early-core path is predicate-scoped (default schedule only) and must ship the stock serial loader as the fallback'),
 'device-lease-wrapper-inverts-lock-order':('dit-load-weight-prep','Workers share one Metal lock (runner/judge hold it); wrapping a judge request or runner in another lease inverts the lock order'),
 'disk-cache-derived-read-only-tensors':('dit-int8-offline-prep','Derived read-only tensors persisted to disk are byte-identical by construction; key must name every byte-changing input (checkpoint pin, quantizer source digest, format version)'),
 'affine-q4-dense-preparation-preserves-loader-cast':('dit-int8-offline-prep','Offline-prepared weights must reproduce the loader\'s in-process preparation bit for bit (here: the GPU int8 quantizer\'s scales and rounding)'),
 'ane-program-cache-content-addressed-and-sealed':('dit-int8-offline-prep','A prepared artifact must be content-addressed and sealed (hash-pinned) so a stale or tampered int8 file cannot be served'),
 'resident-dense-layer-gain-needs-model-lifetime-bound':('dit-int8-offline-prep','One-time preparation pays only when amortized: here one video per fresh process pays the full int8 re-quantization every time, so moving it offline is the amortization'),
 'ceiling-estimates-expire-when-the-tip-moves':('dit-int8-offline-prep','After the overlap lands, the exposed load (not the 15.6 s phase) is the offline-prep ceiling; re-price on the new tip'),
 'vae-tile-removal-saves-little-at-image-scale-while-tripling-peak':('video-vae-decode','Negative evidence for VAE decode tile changes (little gain, peak x3); tile schedule must stay byte-identical here anyway'),
 'growing-window-ramp-cost-is-first-touch':('video-vae-decode','First touch of fresh activation allocations shows up as stage time; the video VAE decoder allocates 9.45 GiB fresh per process'),
 'exact-fusion-copies-the-stock-reduction-order':('denoise-exact-kernels','Layer E requires exact fusions: copy the stock reduction order (row reductions in norm/adaln glue)'),
 'exact-row-local-producer-consumer-fusion':('denoise-exact-kernels','Exact row-local producer->consumer fusion (gate/adaln/residual glue) is the admissible fusion class under Layer E'),
 'prefill-elementwise-glue-one-pass-exact':('denoise-exact-kernels','DiT denoise is large-M and GPU-paced like eager prefill; bit-exact one-pass glue kernels are the admissible lever'),
 'dependent-dispatch-boundary-grows-with-grid':('denoise-exact-kernels','Same g17d hardware: the cost of a dependent dispatch boundary grows with grid size, which prices glue fusion in the 8200-dispatch denoise'),
 'dispatch-removal-pays-only-on-the-critical-path':('denoise-exact-kernels','Dispatch removal pays only on the critical path; price glue cuts by GPU time on the dependent chain'),
 'g17d-cross-die-handoff-needs-coherent-device':('denoise-exact-kernels','Same M5 Ultra g17d: any fused/persistent kernel exchanging data across threadgroups needs coherent device memory across dies'),
 'chunked-prefill-bf16-tiling-breaks-bit-exactness':('denoise-exact-kernels','BF16 re-tiling breaks bit-exactness: confirms GEMM/attention retiles are inadmissible under Layer E, only same-order cuts'),
 'cross-backend-norm-rope-cast-parity':('denoise-exact-kernels','Operation-order and cast placement must match the stock norm/rope path for parity'),
 'bitexact-triton-needs-scalar-lowering-sm100':('denoise-exact-kernels','Backend-neutral lesson: bit-exact pointwise fusion needs the same compiler lowering (no FMA contraction / vector reassociation); h3 compiles with MTLMathModeSafe'),
 'attention-effective-tflops-prices-the-kernel-route':('denoise-exact-kernels','Price attention by effective TFLOPS at the real Tq/D before any kernel route change (census method)'),
 'metal-shader-table-drops-dispatches':('denoise-exact-kernels','Census caveat: the MST shader table drops dispatches; cross-check counts against h3 --profile dispatch counts'),
 'memory-only-bandwidth-anchor-reads-low-after-pstate-droop':('denoise-exact-kernels','Census caveat: bandwidth anchors read low after P-state droop; anchor in-window'),
 'metal-profiler-enablement-needs-recorded-device-evidence':('denoise-exact-kernels','Census caveat: record device evidence that the Metal profiler was actually enabled'),
 'resolve-the-call-site-before-the-kernel-whitelist':('denoise-exact-kernels','h3 has many --use-slower-*/NAX-mode variants; resolve which kernel the default call site fires before pricing it'),
 'measure-component-ceiling-before-optimizing':('denoise-exact-kernels','Bound each component ceiling (census) before kernel work; also applied to the fixed-cost levers in phase0-baseline.md'),
 'metal-shader-registration-history':('process-startup-compile','Startup shader registration/compile history: the per-stage h3_gpu_create compile is the process-startup lever'),
 'semantic-review-catches-what-numeric-gate-passes':('layer-t-gate','A numeric Layer T must be backed by a semantic/visual review of the frames (the judge already saves first/middle/last PNGs)'),
 'native-control-family-alarm-is-not-hardware-diagnosis':('layer-t-gate','Layer T calibration needs control families that diagnose the numerics change, not hardware alarms'),
 'teacher-forced-tokens-do-not-freeze-stage-conditioning':('layer-t-gate','A teacher-forced per-step gate must also freeze the floating conditioning inputs, or the controls measure upstream drift'),
 'sdpa-relerr-acceptance-bar-vla':('layer-t-gate','Continuous-output relerr bar for an SDPA substitution: the template for a per-step DiT Layer T bar'),
 'autoregressive-rollout-compounds-fusion-drift':('layer-t-gate','Iterative feedback compounds tiny numerics drift into a different sample: exactly why free-running Layer N failed here; a teacher-forced per-step gate is the remedy'),
 'feedback-rollout-gate-length-must-match-production':('layer-t-gate','A per-step gate must cover the production rollout length (all 20 steps), not a shortened one'),
}
for k,(d,why) in rel.items(): c[k]=('relevant','PRECONDITION_MATCH',d,why,E)
# ---- not applicable, specific
spec={
 'adarms-modulation-table-precompute':('PRECONDITION_FALSE','Upstream already precomputes the per-step modulation/schedule tables once per load (h3_dit_schedule_precompute, h3_dit.c:~1665)',E),
 'iterative-denoise-graph-replay':('PRECONDITION_FALSE',HOSTOK,E),
 'host-constant-hoist-unblocks-denoise-capture':('PRECONDITION_FALSE',HOSTOK,E),
 'prestage-across-the-guard-drain':('PRECONDITION_FALSE',HOSTOK,E),
 'per-call-orchestration-cache-fixed-contract':('PRECONDITION_FALSE',HOSTOK,E),
 'captured-body-hoist-armed-slot-value-keyed':('PRECONDITION_FALSE',HOSTOK,E),
 'fixed-contract-vla-megagraph-ladder':('PRECONDITION_FALSE',HOSTOK,E),
 'flux-vae-host-cudagraph-sm100':('PRECONDITION_FALSE',HOSTOK,E),
 'flux-vae-mid-attention-sm100':('CONTRACT_FORBIDDEN',KERN,O),
 'flux-vae-convolution-geometry-sm100':('CONTRACT_FORBIDDEN',KERN,O),
 'nax-attention-jit-with-in-kernel-bias':('CONTRACT_FORBIDDEN',KERN,O),
 'simdgroup-flash-retile-is-mma-bound':('CONTRACT_FORBIDDEN',KERN,O),
 'metal-mpp-cooperative-operand-contract':('CONTRACT_FORBIDDEN',KERN,O),
 'step-reuse-skips-transformer-forwards-with-near-linear-latency-gain':('CONTRACT_FORBIDDEN',SCHED,O),
 'step-reuse-ratio-needs-per-tier-semantic-review':('CONTRACT_FORBIDDEN',SCHED,O),
 'token-truncation-speeds-attention-but-fails-long-infographic-semantic-review':('CONTRACT_FORBIDDEN',SCHED,O),
 'cpu-gpu-prefill-column-split-needs-join-below-saving':('CONTRACT_FORBIDDEN','A CPU FP32 arm computes different arithmetic than the GPU BF16/int8 path; Layer E only',O),
 'd3-fp16-projection-copy-lifetime':('PRECONDITION_FALSE','h3 already drops the BF16 source copy after int8 preparation by default (keep_bf16_* false, h3_dit.c:~700-760)',E),
 'prefill-fp8-onecopy-decode-reuse-drop-bf16':('PRECONDITION_FALSE','h3 already keeps one int8 copy and frees the BF16 source by default; also FP8/CUDA',E),
 'mps-sdpa-shape-cache-retention':('PRECONDITION_FALSE','One fixed shape per fresh process; no changing-KV shape churn for the MPS SDPA cache to retain',E),
 'ane-program-paced-load-avoids-swapout':('PRECONDITION_FALSE','No swap pressure: peak footprint 19-20 GB of 96 GB, swap growth 0.14 GB per full trial (phase0-baseline.md); and ANE-program specific',E),
 'parity-seam-table-memoization':('PRECONDITION_FALSE','h3 precomputes RoPE tables once per load (prepare_rope); no per-token seam to memoize',E),
 'weight-only-w8-scoped-by-m-metal':('TARGET_MISMATCH','M=1 decode weight-only W8 on MLX; h3 already runs its own int8 DiT path, and any new quantization changes bytes (Layer E)',O),
 'qmm-bm64-doubles-weight-tile-reuse':('TARGET_MISMATCH','Affine-Q4 MLX qmm tile; h3 has no Q4 weights, and a GEMM retile changes bytes (Layer E)',O),
 'closure-inventory-reachability-probe':('TARGET_MISMATCH','Python/JIT dependency-closure inventory; the h3 engine is one vendored C binary built by the pinned lane build.py',E),
}
for k,(code,why,ev) in spec.items(): c[k]=('not_applicable',code,None,why,ev)
ane_ids=['ane-mlp-silu-intermediate-saturates-at-fixed-scale','int8-ane-conv-saturation-is-per-layer','m4-blocking-ane-predict-yields-no-gpu-concurrency','ane-resident-mlp-gain-needs-unified-memory-headroom','ane-program-can-execute-wrongly-under-identical-bytes','error-ranked-neuron-split-across-ane-and-gpu','fused-gpu-ane-handoff-and-merge','ane-offload-marginal-trade-and-engine-contention','ane-gpu-unit-pricing-shape-regime-flips','ane-offload-needs-independent-gpu-work']
for k in ane_ids: c[k]=('not_applicable','CONTRACT_FORBIDDEN',None,ANE,O)
s=json.load(open(STATE))
tsv={l.split('\t')[0]:l.rstrip('\n').split('\t') for l in open('/tmp/mgr-h3/recipes.tsv')}
for rid in s['memory_inventory']:
    if rid in c: continue
    hw=tsv[rid][5]; op=tsv[rid][2]; tech=tsv[rid][3]
    if 'mlx' in rid or 'MLX' in tsv[rid][6]:
        c[rid]=('not_applicable','TARGET_MISMATCH',None,MLX,I)
    elif rid in ('zeros-like-preserve-format-keeps-stride-permutation','inference-mode-view-metadata-not-storage-authority','graph-replayed-autocast-weight-casts','torch-compile-fusion-reopens-graph-replay-stop'):
        c[rid]=('not_applicable','TARGET_MISMATCH',None,TORCH,I)
    elif hw.startswith(('sm_','jetson','2x')):
        why = LLM if any(x in op for x in ('decode','kv','moe','gdn')) or any(x in tsv[rid][6].lower() for x in ('decode','prefill','token','kv cache','gqa')) else CUDA
        if why==LLM: why=LLM+'; also '+CUDA.split(';')[0]
        c[rid]=('not_applicable','TARGET_MISMATCH',None,why,I)
    else:
        c[rid]=('not_applicable','TARGET_MISMATCH',None,LLM,I)
missing=[r for r in s['memory_inventory'] if r not in c]; extra=[r for r in c if r not in s['memory_inventory']]
assert not missing and not extra,(missing,extra)
if sys.argv[1]=='md':
    import collections
    cnt=collections.Counter((v[0],v[1]) for v in c.values())
    with open(OUT,'w') as f:
        f.write('# Recipe classification — minimax-h3-native-m5ultra (manager, 2026-11-27)\n\n')
        f.write(f"Snapshot `{s.get('memory_snapshot_sha256')}`, {len(c)} recipes. Target: vendored h3.c (C/ObjC/Metal) on M5 Ultra; single-shot 20-step video+audio DiT; **Layer E only** (byte-identical).\n\n")
        f.write('Counts: '+', '.join(f'{a}/{b} {n}' for (a,b),n in sorted(cnt.items()))+'\n\n')
        f.write('| recipe | status | reason code | direction | reason |\n|---|---|---|---|---|\n')
        for rid in sorted(c):
            st,code,d,why,ev=c[rid]
            f.write(f'| `{rid}` | {st} | {code} | {d or ""} | {why.replace("|","/")} |\n')
    print(cnt)
else:
    ok=0
    for rid in sorted(c):
        st,code,d,why,ev=c[rid]
        cmd=['python','-m','orchestrate.campaign.cli','classify-memory','--name','minimax-h3-native-m5ultra','--id',rid,'--status',st,'--reason-code',code,'--reason',why[:900],'--evidence-path',ev,'--evidence-path',OUT]
        if d: cmd+=['--direction-id',d]
        r=subprocess.run(cmd,capture_output=True,text=True)
        if r.returncode: print('FAIL',rid,r.stderr[-300:]); 
        else: ok+=1
    print('ok',ok)
