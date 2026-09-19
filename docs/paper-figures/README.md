# Paper figures used in the project README

These PNG files are unmodified copies of the author's EngineTailor paper
assets, imported on 2026-09-19. The corresponding PDF filenames are referenced
by `paper/dai2026/main.tex` in the source research repository. The paper source
is not bundled with this public repository.

| Public asset | Original asset | SHA-256 |
|---|---|---|
| `optimization-workflow.png` | `paper/dai2026/figures/fig2_multitask_serial_admission.png` | `5fffb62012988af219515034b21cd57715084e68b7c87f3bfdb8d54078490858` |
| `optimization-trajectories.png` | `paper/dai2026/figures/fig_omoe_optimization_trajectory.png` | `25a6c35716044e1edce6ca795436d2bae7cef85d200ea98d9f77d7685333ad4b` |

- **Workflow:** parallel bounded tasks and serial protected acceptance, with
  recorded outcomes and experience retrieval. This is the paper's conceptual
  workflow. The live task/campaign contracts govern current admission and
  closure; a STOP does not automatically close a direction.
- **Trajectories:** the current source asset contains eight panels. Each panel
  uses its own fixed reference and metric; heights are not a cross-target
  ranking, and connected states are not additive mechanism attribution. Gray
  environment repairs and red gate-blocked/stopped branches are preserved.
  Only the Qwen/B200 campaign supports the paper's autonomy claim; other panels
  must not be read as extending that claim. The source main.tex caption still
  describes an earlier three-panel version; README wording follows the actual
  eight-panel image without changing the paper or its data.

These are historical paper figures, not measurements of the recent refactor.
See [result tables](../USER-GUIDE.md#experimental-results) and
[run provenance](../../runs/README.md) for reproduction context.
