# RESULT — War and Peace serving metrics

- Date: 2026-07-16T04:18:07Z
- GPU: NVIDIA B200
- git: `50d64b1`
- Prompt: `summarize the story of War and Peace into 1000 words article`
- Mode: graph decode

## ignore-eos (fixed 1600 out)
- prompt_tokens / n_out: 25 / 1600
- TTFT ms (median / min / max): 3.256 / 3.248 / 3.341
- TPOT ms (median / min / max): 2.803 / 2.800 / 2.818
- Generation TPS (median / min / max): 356.8 / 354.8 / 357.2
- e2e s / e2e tok/s: 4.485 / 356.7

## natural EOS stop (max_new=1600)
- prompt_tokens / n_out: 25 / 1600
- TTFT ms: 3.237
- TPOT ms: 2.795
- Generation TPS: 357.8
- e2e s / e2e tok/s: 4.472 / 357.8

## Notes
- Natural-EOS run also hit n_out=1600 (model stayed in think/summary without early EOS under greedy).
- Artifacts: `/mnt/OS-oKqEXySb<repo>/tmp/omoe_new_benches_20260716`
