# Owner action: freeze the 362-frame anchor `p4-water-362` (D3)

Revision 1, step 4: the capture and testdata are owner-only, so the manager prepares the change and the owner runs
it. The judge's `anchor` tier refuses until the cell is in the capture ("owner freeze pending"). Nothing else in stage
2 waits on it **except** the stage-start and stage-end anchor pairs.

## 1. The cases entry

Append one object to the `milestone_cells` list in `enginetailor/models/minimax_h3/testdata/h3-cases.json`, after
`m4-water-107`.
- The cell is s4-water at production length. `prompt` is byte-identical to `s4-water` / `m4-water-107`, so copy it
  from either; the manager checked that the two are equal.
- `first_frame` is the already-frozen `anchor-s3-last.png`. No new anchor or recipe is needed.

```json
{
 "id": "p4-water-362",
 "mode": "fl2va",
 "width": 1344,
 "height": 768,
 "frames": 362,
 "first_frame": "anchor-s3-last.png",
 "prompt": "<copy of m4-water-107's prompt, byte-identical>"
}
```

## 2. Run the incremental freeze

Requires the judge queue to be idle. The run takes the GPU lock itself.

```bash
cd /Users/infini-studio/Research/EngineTailor-internal
python3 -m enginetailor.models.minimax_h3.freeze \
  --build ~/Research/minimax-h3-judge/baseline/build/build.json \
  --out ~/Research/minimax-h3-freeze-p4-$(date +%Y%m%d) \
  --add-cells p4-water-362
```

**Inputs and checks.**
- The build is the judge's pinned stock baseline: binary `8040a0c6…`, source digest `6fe9b940…`. That is the binary
  the capture was frozen with, and `--add-cells` refuses any other.
- It refuses if `anchor-s3-last.png` differs from its capture pin.
- It refuses if `p4-water-362` is already in the capture or the reference store.

**What it does.**
- Runs the cell **twice** in fresh processes and requires frames and PCM to be byte-identical.
- Adds the cell to `h3-baseline-capture.json`, copies its frames and PCM into the reference store, and updates
  `cases_sha256`.
- Leaves every existing entry and store directory untouched.

**Cost.** About 2.5 GPU h: 2 × ≈ 76 min (a model estimate; 70–82 min).
- **Stop** if the first run exceeds 90 min or the footprint ceiling. The manager then re-prices the anchor lines
  before any anchor pair is spent.
- The first run's `real_s` is the first real price of a 362-frame run.

## 3. Verify and commit

```bash
python3 -m enginetailor.models.minimax_h3.smoke    # SMOKE PASS, capture=frozen
git add enginetailor/models/minimax_h3/testdata/h3-cases.json enginetailor/models/minimax_h3/testdata/h3-baseline-capture.json
git commit -m "minimax-h3: freeze p4-water-362 (owner, D3)"
```

## 4. Tell the manager

Both testdata files are judge-pinned evaluators.
- The judge judges with the **control checkout's** (main's) capture, so the new cell is usable as soon as main has it.
- Candidates only have to match the lane's copy, which they inherit, so the lane needs no testdata commit.

The manager then:
- re-pins `judge.json` (the `pins` for the two files) and `gate_judge.JUDGE_CONFIG_SHA256` on main;
- re-runs the CPU checks;
- restarts the service.

The `anchor` tier then runs the stage-start pair.
