# Target profiles

Previously separate research branches have an [offline migration catalog](../migrations/research-branches-20261004/README.md).
It provides source-bound candidate packets and validation obligations; these
are not qualified deployment targets or ready-made optimization configurations.

For model execution entrypoints, use the [model source map](../enginetailor/models/README.md).
This directory holds environment profiles and target-specific intake/provider
artifacts; it is not a second runtime implementation tree. Stable target IDs
belong to the existing campaign/target contracts. Their source ownership and
planned specialization are defined in [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

Hardware-specific knobs for **substrate** (`enginetailor`) and **external anchors**
(SGLang in `enginetailor-anchors`). The package version of SGLang is shared
(`environments/requirements-anchors.txt`); only CUDA / torch **indices** differ per box.

| file | when |
|---|---|
| `common.env` | shared defaults (`ENGINETAILOR_SGLANG_VERSION`, env name) |
| `b300.env` | B300 / GB300, sm_103, CUDA 13 (`cu130`) — measured |
| `b200.env` | B200 / GB200, sm_100, CUDA 13 (`cu130`) — modern driver 610+ stacks |
| `b200-cu129.env` | B200 legacy CUDA 12 (`cu129`) host stacks |

Select with:

```bash
# substrate (enginetailor)
scripts/install_substrate.sh                 # nvidia-smi → b200|b300
scripts/install_substrate.sh --target b200 \
  --prefix $HOME

# anchors (SGLang)
scripts/install_anchors.sh                   # same auto-detect
scripts/install_anchors.sh --target b200
scripts/install_anchors.sh --target b200-cu129   # CUDA 12 only
ENGINETAILOR_TARGET=b300 scripts/install_anchors.sh
```

`--prefix` selects the machine home/data root. Caches go under
`$PREFIX/.tmp` + `$PREFIX/.cache/...` when writable, otherwise
`$PREFIX/enginetailor-data/{tmp,cache/...}` (needed when a shared mount left
`.cache` owned by another uid). Conda envs still live in the active
conda root (on this fleet: `$HOME/miniconda3/envs/`).

Do not bake a single GPU name into `requirements*.txt`. Add a new
`targets/<name>.env` when a new box shows up.
