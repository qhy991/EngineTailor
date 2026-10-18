# Owner closure — 2026-10-14

The bounded operator task has a confirmed result. The owner stopped the native
Ralph host after multiple successive sessions repeated the completed result
without further submissions. Execution status is `stopped`, not an invented
native `completed` receipt. The idle judge service was also stopped. No clock,
request counter, source cutoff or acceptance rule was reset.

Selected candidate: `82e36cb66bc905220ea274f11d1bdc8ebbb7fc43c19045ba67f1c8ba1a5b3040`.
The owner checked actual submitted sources, raw results, ledger entries and the
fixed evaluator/weights/clock manifest. Records 2 and 3 independently pass all
12 exact-BF16 dynamic cases and all seven timing pairs for both shapes.

| Shape | First paired speedup | Confirmation paired speedup | Confirmation latency reduction |
| --- | --- | --- | --- |
| M=1 | 1.095094x | 1.068399x | 6.4020% |
| M=2 | 1.100949x | 1.088053x | 8.0927% |

The accepted mechanism is compilation of the FP32 SiLU / BF16 cast / elementwise
multiplication subgraph. The three GEMM calls are unchanged. Record 1 is noisy
unchanged-source A/A calibration, not a gain. Three of twelve requests were used;
there were no admitted correctness failures or timeouts. Preparation's deliberate
cached-output negative control failed as intended and was not a search request.

Two externally linked skill entry files drifted after launch: engine-design and
profiling. The worker recorded the mismatch rather than editing its judges. The
owner replaced ONLY those local symlinks with the original, hash-matching files
already published in the experiment archive. External shared skill directories,
the pinned skill manifest, candidate and evaluator remain unchanged. CPU preflight
passes again. This repair was performed after stopping the worker; it is an owner
dependency repair, not a retrospective alteration of numerical evidence.

This closes the bounded task with a confirmed operator gain, not exhaustive
optimization coverage. Projection packing and custom MSL remain untested in this
experiment. Model-wide integration, real-utterance/audio checks, cold-start cost
and candidate peak-memory measurements are incomplete. No full-model TTS gain,
speech-quality qualification or scientific saturation is claimed.
