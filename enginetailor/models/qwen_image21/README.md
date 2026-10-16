# Qwen-Image-2.1 image verification

These are trusted preparation and acceptance tools. There is no qualified
EngineTailor runtime in this directory yet. `engine.py` belongs to a bounded
campaign candidate, not to the oracle.

The candidate `engine.py` installs the v8 block frontier C011 on all 32
transformer blocks (`create_model`, the collector's entry). Its evidence is
research only: block-level admissions, and one complete 512×512 image at
187.6 s against native 201.1-205.4 s. It holds a packed gate/proj copy per
block (1.81 GB), which raises the 512×512 denoise peak from 4.67 GB to
6.93 GB. `gate.py` has not qualified it.

The initial target pins JoyFusionAI/Qwen-Image-2.1-MLX-4bit at
`c78c0880dfa969d42a406e6abfadc2375bfa118d`, mflux at
`f0bf9cf0506a2ae15115af1c72e3dc0093e41597`, one M4 and mixed affine-q4/BF16
precision. It covers 512×512 and 1024×576 text-to-image at forty linear steps,
guidance 1, fixed low-RAM policy and one image per fresh process.

Quality uses four complete images: EN three-cup composition and ZH bilingual
poster at each size. Record original task-quality defects separately from
optimization regressions. The first numerical policy only admits unchanged
observed tensors and pixels. It does not establish tolerances for changed
arithmetic; those require a separately reviewed protocol.

Performance uses complete fresh-process image latency. Imports, weight access,
prompt encoding, compilation, all denoising, VAE and saving are included.
Report both resolutions separately. Three AB/BA pairs per resolution feed the
prospective joint directional test and per-size nonregression checks. No
minimum positive effect size substitutes for stable independent confirmation.

The controller must freeze source-bound originals and approve real observer,
teacher and corrupt-output checks before dispatch. `gate.py` accepts only
compiled, pinned contracts. Stock-only `calibrate` has no candidate runtime;
`gain` compares a candidate against its immutable dispatch base, and `qualify`
compares the selected exact tip against the original stock reference.

Candidate construction selects an upstream-compatible model in the single
reviewed `engine.py` closure. The trusted collector runs the unchanged upstream
generation schedule. Workers cannot edit the installed reference package,
collector, judge, input suite or frozen outputs. Broader source closures and
schedule interfaces need separate review before admission.

See `campaigns/qwen-image21-m4-12h-20261011-s01/` for this experiment's actual
clock, proof status and evidence. CPU tests do not establish model qualification.
