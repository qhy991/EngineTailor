# run: clef-length-domain-suite-20261111
- branch:      agent/clef-w1-extend-bf858e3dc6c7
- ticket:      bf858e3dc6c7fd4493d7b7af66007f1a
- issue:       #309（length × domain 网格 suite：拆开 T 效应与 domain 效应的混杂）
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7
- evidence:    devlocal/clef-length-domain-suite/（suite + scripts + JSON 回执按 .gitignore 留在本盘；只提交 RESULT.md + META.md）
- device:      **零设备**。本轮全部在 CPU 上跑，只用 tokenizer，不加载权重、不碰 Metal、不取锁。
               共享测量设备在本轮全程由 apxinf 的 Qwen-Image 质量线长期持有
               （`lsof /tmp/enginetailor-metal.lock` → PID 77214 / haiyan-mini），本轮未排队、未抢占。
- host:        Apple M4, 16 GiB; clef-m4-ane-env (MLX 0.32.3, transformers tokenizer only);
               snapshot clef-flash-4bit-b5adbe2
- 纪律:        不改注册 suite、不改判据、不改 oracle。注册 timing-suite.json 与 target 的 13 个
               evaluation 语料文件在本轮结束时逐字节校验未变（check_grid.py 第 1 组检查）。
- artifacts:   devlocal/clef-length-domain-suite/grid-suite.json
                 sha256 33e9b0bf2465f95b97312f56d9f948f562e7070fc6918db03b656259f3e7e355
               devlocal/clef-length-domain-suite/grid-suite.requests.jsonl
                 sha256 ddfd31c736dfa70ced14b894d41877154b5ade63142f5d9f882eea0d55fe7bb6
               devlocal/clef-length-domain-suite/grid-suite.labels.json
                 sha256 f30994b6a031551e8d5354f6f1e0660ff8ce2829f5d6fd5f07c92ddb87925bfb
               devlocal/clef-length-domain-suite/existing-token-census.json（542 例全仓 token 普查）
               devlocal/clef-length-domain-suite/abba4-reanalysis-band.json（#305 abba4 的按段重读）
- scripts:     census_existing.py / probe_costs.py / material.py / pools.py / build_grid.py /
               check_grid.py / analyze_strata.py / estimate_runtime.py / abba_driver_grid.py
               （arm_child.py 与 common.py 是 8352 线的逐字节副本，未改一行）
- hygiene:     tests/test_clef_flash.py → 81 tests OK（clef-m4-ane-env，unittest）；
               enginetailor.smoke → 本 env 无 torch，109 个无关模块 import FAIL（既有环境限制，
               非本轮引入）；clef_flash 全部 20 个模块 import OK。
- next:        设备一空（`lsof /tmp/enginetailor-metal.lock` 为空）即按 RESULT.md §6 的 runbook
               跑按 stratum 的 ABBA，4 段各一轮，`--baseline` 用完整 SHA
               03f17029c88a64dc1f85364d776617732002a817，每轮新 `--out`。
