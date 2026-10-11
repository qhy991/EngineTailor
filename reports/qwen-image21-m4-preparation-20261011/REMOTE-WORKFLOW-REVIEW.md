# Remote workflow update and local compatibility

Fetched `origin/main` at `3a82caa9`, including PR #31. This checkout has a
separate local research history. Applied the workflow commit
`2706958d85b44fbd22430cd3d6e5a24f746a145b`; this is not a full history merge
or permission to overwrite the local experiment records.

Exploration tasks now use `task_intent: exploration` and `archive_only`.
Their local measurements are screened and archived without an independent
acceptance rerun. They cannot integrate source even if the worker reports WIN.
Promising source needs a separate evaluation task and independent confirmation.
Archive retries count a STOP once, only after durable archiving. Spawn and
contract validation use the pinned dispatch source.

Two conflict resolutions preserve local controls: semantic environment and
worker-budget preflight still run before allocation, and registered trusted
gates continue to execute from the protected controller while ordinary gates
must exist at the pinned runtime source. Existing performance-calibration
bindings remain intact. Tests cover both source locations.

The existing original-window binder now also accepts a receipt-bound fresh
projection campaign. It retains committed owner authority, no-extension,
no-reseed, archive/history and final-reserve checks. This lets the new target's
preparation consume the clock that began after its feasibility review.

Validation: 118 workflow/budget tests and 22 subtests passed; 62 contract and
acceptance-runner tests and 19 subtests passed; 151 continuation tests passed.
These are control-plane tests, not model qualification or image speedups.

For this image workload, complete image latency is primary and each requested
resolution is reported separately. The owner selected 512x512 and 1024x576.
The latter still needs actual feasibility evidence before model task admission.
No LLM token-agreement metric or denoising-only timer substitutes for the image
workload's quality/fidelity, memory and end-to-end timing requirements.
