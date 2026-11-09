# Measured arms

One receipt per arm, as the harness wrote it, with this developer's home
directory rewritten to `~` and the rendered PPM left behind. The repository
does not track `*.log` under `experiments/`, so each arm's per-step compute
times are curated into `step-times.md` instead. Every number in the parent
write-up is computed from these files.

Each leg below is the recorded total divided by the 960 block calls in a
30-step 512x512 render, in milliseconds.

| arm | heads | `wait` | `attn_wait` | `predict` | `attn_predict` | `convert` | sum | denoise | e2e |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sched-control-a` | 0 | 61.44 | 0.00 | 28.19 | 0.00 | 0.67 | 90.29 | 86.71 | 93.67 |
| `phase-c-h4` | 4 | 45.48 | 12.37 | 28.45 | 13.60 | 0.66 | 100.56 | 98.67 | 108.74 |
| `phase-c-h8-cached` | 8 | 42.51 | 10.13 | 31.37 | 24.48 | 0.62 | 109.11 | 105.89 | 125.17 |
| `phase-c-h16` | 16 | 149.07 | 12.01 | 125.10 | 149.58 | 0.43 | 436.18 | 412.38 | 443.20 |
| `phase-c-rollback-int8` | 0 | 61.26 | 0.00 | 27.96 | 0.00 | 0.65 | 89.87 | 86.29 | 92.79 |

- `sched-control-a`: h=0 control, the shipped MLP-only split
- `phase-c-h4`: Phase C, 4 of 32 attention heads on the Neural Engine
- `phase-c-h8-cached`: Phase C, 8 heads
- `phase-c-h16`: Phase C, 16 heads (the arm that hit the memory wall)
- `phase-c-rollback-int8`: the Phase C build with the switch at its default 0, whose render is byte-identical to the control's
