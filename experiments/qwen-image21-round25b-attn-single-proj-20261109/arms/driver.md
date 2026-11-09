=== a1 vcols=0 swap=983.94MB swapouts=22497502. 18:20:20 ===
Qwen-Image: ANE MLP split admitted by the memory gate: available=6616MB (min 4096) swap_used=928MB (reported, not gated)
qimage-timing: ane-install=20.291 source=cache programs=32 v_programs=0 hits=32 rebuilt=0 build+compile=0.000s resolve=0.009s load=19.470s warm=0.812s warm_cpu=0.187s cache=/Users/haiyan-mini/.cache/apxinf/ane
qimage-timing: ane_block wait=61.199s convert=0.573s predict=25.586s attn_wait=0.000s attn_predict=0.000s calls=960 copies=0 per_call=91.00ms
Generated in 93.78s
swapouts_delta=65180.
=== b1 vcols=2048 swap=1200.25MB swapouts=22562682. 18:23:03 ===
Qwen-Image: ANE MLP split admitted by the memory gate: available=5522MB (min 4096) swap_used=1200MB (reported, not gated)
Qwen-Image: ANE attention to_v share (#242): 2048 of 4096 contraction columns, a second program and a second predict per block, and not the shipped default
qimage-timing: ane-install=6.634 source=compile programs=32 v_programs=32 hits=32 rebuilt=0 build+compile=0.920s resolve=0.933s load=4.813s warm=0.888s warm_cpu=0.214s cache=/Users/haiyan-mini/.cache/apxinf/ane
qimage-timing: ane_block wait=39.689s convert=0.664s predict=27.679s attn_wait=11.055s attn_predict=5.370s calls=960 copies=0 per_call=70.87ms
Generated in 95.00s
swapouts_delta=92612.
=== base1 vcols=0 swap=1271.56MB swapouts=22655294. 18:25:33 ===
Qwen-Image: ANE MLP split admitted by the memory gate: available=5061MB (min 4096) swap_used=1264MB (reported, not gated)
qimage-timing: ane_block wait=59.897s convert=0.580s predict=25.808s calls=960 copies=0 per_call=89.88ms
Generated in 92.66s
swapouts_delta=33788.
=== b2 vcols=2048 swap=1255.38MB swapouts=22689082. 18:27:58 ===
Qwen-Image: ANE MLP split admitted by the memory gate: available=5660MB (min 4096) swap_used=1255MB (reported, not gated)
Qwen-Image: ANE attention to_v share (#242): 2048 of 4096 contraction columns, a second program and a second predict per block, and not the shipped default
qimage-timing: ane-install=1.943 source=cache programs=32 v_programs=32 hits=64 rebuilt=0 build+compile=0.000s resolve=0.021s load=1.052s warm=0.870s warm_cpu=0.193s cache=/Users/haiyan-mini/.cache/apxinf/ane
qimage-timing: ane_block wait=39.303s convert=0.640s predict=26.547s attn_wait=12.308s attn_predict=4.982s calls=960 copies=0 per_call=69.26ms
Generated in 93.48s
swapouts_delta=70728.
=== a2 vcols=0 swap=1288.00MB swapouts=22759817. 18:30:22 ===
Qwen-Image: ANE MLP split admitted by the memory gate: available=5491MB (min 4096) swap_used=1288MB (reported, not gated)
qimage-timing: ane-install=1.415 source=cache programs=32 v_programs=0 hits=32 rebuilt=0 build+compile=0.000s resolve=0.009s load=0.628s warm=0.778s warm_cpu=0.145s cache=/Users/haiyan-mini/.cache/apxinf/ane
qimage-timing: ane_block wait=60.694s convert=0.577s predict=25.680s attn_wait=0.000s attn_predict=0.000s calls=960 copies=0 per_call=90.57ms
Generated in 92.49s
swapouts_delta=27164.
=== base2 vcols=0 swap=1368.31MB swapouts=22786981. 18:32:44 ===
Qwen-Image: ANE MLP split admitted by the memory gate: available=5989MB (min 4096) swap_used=1368MB (reported, not gated)
qimage-timing: ane_block wait=60.054s convert=0.595s predict=25.796s calls=960 copies=0 per_call=90.05ms
Generated in 91.89s
swapouts_delta=24036.
=== parity ===
byte_identical=False
mean|d|=1.5678 max_d=154 pct>=32=0.1825% PSNR=36.76dB
parity_gate=FAIL
byte_identical=False
mean|d|=1.5678 max_d=154 pct>=32=0.1825% PSNR=36.76dB
parity_gate=FAIL
=== rollback byte-identity (candidate share-off vs base) ===
a1 == base1 byte-identical
a2 == base2 byte-identical
base1 == base2 (engine deterministic)
=== timing summary ===
a1     Generated in 93.78s
       qimage-timing: ane_block wait=61.199s convert=0.573s predict=25.586s attn_wait=0.000s attn_predict=0.000s calls=960 copies=0 per_call=91.00ms
b1     Generated in 95.00s
       qimage-timing: ane_block wait=39.689s convert=0.664s predict=27.679s attn_wait=11.055s attn_predict=5.370s calls=960 copies=0 per_call=70.87ms
base1  Generated in 92.66s
       qimage-timing: ane_block wait=59.897s convert=0.580s predict=25.808s calls=960 copies=0 per_call=89.88ms
b2     Generated in 93.48s
       qimage-timing: ane_block wait=39.303s convert=0.640s predict=26.547s attn_wait=12.308s attn_predict=4.982s calls=960 copies=0 per_call=69.26ms
a2     Generated in 92.49s
       qimage-timing: ane_block wait=60.694s convert=0.577s predict=25.680s attn_wait=0.000s attn_predict=0.000s calls=960 copies=0 per_call=90.57ms
base2  Generated in 91.89s
       qimage-timing: ane_block wait=60.054s convert=0.595s predict=25.796s calls=960 copies=0 per_call=90.05ms
ALLDONE
