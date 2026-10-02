# EngineTailor measurement board

No target performance claim is attached to the namespace migration. Previous
boards and raw measurements are preserved under the [archive policy](ARCHIVE.md).

On the qualified target host, measure using the pinned task and environment:

```bash
bash scripts/bench_progress.sh --enginetailor-only --note <task-slug>
```

Use the required exclusive GPU lease on managed hosts. New records go to
`docs/progress.jsonl`; the board generator renders them here. A Mac/CPU substrate
check is structural validation and cannot populate a CUDA performance board.
