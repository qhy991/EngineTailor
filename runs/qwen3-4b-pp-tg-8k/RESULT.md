# RESULT — PP / TG@depth ≤8k (omoe vs SGLang)

- Date: 2026-07-16T04:18:07Z
- GPU: NVIDIA B200
- git: `50d64b1`
- Command: `python -m omoe.bench_pp_tg --engine both --depths 3000,5000,8000 --n-gen 128 --repeats 3 --warmup 2 --json`
- Artifacts: `/mnt/OS-oKqEXySb<repo>/tmp/omoe_new_benches_20260716`

| stack | mode | depth | value | tok/s |
|---|---|---:|---:|---:|
| omoe | PP | 3000 | 27.36 ms | 109634.8 |
| omoe | PP | 5000 | 48.82 ms | 102422.5 |
| omoe | PP | 8000 | 82.28 ms | 97226.6 |
| omoe | TG | 3000 | 2.791 ms/step | 358.3 |
| omoe | TG | 5000 | 2.869 ms/step | 348.6 |
| omoe | TG | 8000 | 2.960 ms/step | 337.8 |
| sglang | PP | 3000 | 22.55 ms | 133066.2 |
| sglang | PP | 5000 | 36.85 ms | 135692.3 |
| sglang | PP | 8000 | 63.45 ms | 126088.9 |
| sglang | TG | 3000 | 3.488 ms/step | 286.7 |
| sglang | TG | 5000 | 3.512 ms/step | 284.7 |
| sglang | TG | 8000 | 3.790 ms/step | 263.9 |

## Notes
- PP = prefill wall; TG = decode after KV warm (n_gen=128).
- omoe wins TG at all depths; SGLang wins PP at 3k/5k/8k.
