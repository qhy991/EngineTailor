# EngineTailor campaigns

No previous campaign is resumed by the namespace migration. Register a fixed
target and an evidence-backed OPEN cell before dispatching. Previous campaign
state is preserved under the [archive policy](docs/ARCHIVE.md).

| Cell | Model | Hardware | Workload | Status | Evidence |
|---|---|---|---|---|---|
| m4-bf16-p512-o128 | Qwen3-0.6B c1899de | Apple M4 / 16 GiB | chat-p512-o128-b1 BF16 | OPEN | runs/mac-qwen3-opt-bootstrap/RESULT.md; fixed target optimization requested by owner |

2026-10-02 owner decision pending: propose **CLOSED-SATURATION** for
`m4-bf16-p512-o128` under EXPERIMENT§3.3/A4. After one integrated≥5% source
win, six successive bounded source cycles admitted no≥5% source improvement;
all eight registered directions and101 recipes are evidence-disposed. Exact
accepted f9bc609 independently qualified and archived in
`runs/m4-final-qualification/`: five positive original-public/final-fusion
paired blocks, median6.126347%,220/222 agreement and16 identical complete
semantic records. See `campaigns/qwen3-m4-bf16-opt/SATURATION-AUDIT.md` and
`FINAL-SCOREBOARD.md`. This proposes measured frontier closure; it does not
claim an absolute roofline or external-engine parity. Cell remains OPEN until
the owner confirms the status change.
