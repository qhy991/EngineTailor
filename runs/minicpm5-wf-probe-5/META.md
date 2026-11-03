# probe-5 — evidence index

| file | what it is |
|---|---|
| `evidence/staged-42prog.json` | the real engine: 42 per-layer int8 programs + MLX engine in one process, residency then K=2 wavefront timing and KV/logits compare |
| `evidence/control-1prog.json` | probe-2's methodology at int8 — ONE program reused for all 42 layers. Isolates precision from program rotation. Not a runnable engine. The Chinese cell is drifted and discarded (RESULT.md §2) |
| `evidence/staged-floor-misdesign.json` | the first attempt, aborted after one program on a free-page floor that stage A had already breached. Kept because the misdesign is a finding |
| `evidence/scripts/wf_int8_staged.py` | the staged run: stage A engine, stage B 42 programs with harm-signal aborts, stage C wavefront |
| `evidence/scripts/wf_int8_control1.py` | derived from the above by loading one program and indexing `progs[0]` |
| `evidence/scripts/wf_compile_all.py` | the fp16 compile driver probe-3 used; the int8 driver is this with a `linear_symmetric`/`per_channel` pass selected by weight shape, and a per-layer size assertion against 37,802,092 B |
| `evidence/scripts/run-staged.sh`, `run-ctl1.sh` | launchers, both Metal locks via `orchestrate.lock_run` |

Wavefront schedule, `pinned_call`, `ane_feed`/`ane_join` and `compare()` are
probe-2's (`runs/minicpm5-wf-probe-2/evidence/scripts/probe2_wavefront.py`),
reused rather than rewritten. The only change for the real engine is the
program source: 42 distinct int8 `.mlmodelc` indexed by layer.
