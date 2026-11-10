# run: clef-ane-layer-timing-probe-20261110
- branch:      agent/clef-probe-rerun-413ff0f8edf8
- ticket:      413ff0f8edf80dfdd4eca2ff22dcf11f
- issue:       #297 (rerun of interrupted #295, round 38); reconciliation target PR #298
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-probe-rerun-413ff0f8edf8
- evidence:    runs/clef-ane-layer-timing-probe-20261110/ (scripts + JSON/npz receipts stay on this disk per .gitignore; RESULT.md + META.md are committed)
- host:        Apple M4, 16 GiB; clef-m4-ane-env (MLX 0.32.3, coremltools 9.0); snapshot clef-flash-4bit-b5adbe2
- protocol:    double lock (/tmp/enginetailor-metal.lock + /tmp/enginetor-metal.lock), serial measurements, fresh process per T, paced program load 0.2 s, swapout void threshold 1024 pages per timed pass (10 disturbed passes voided and retaken; all booked passes clean), red line swap > 8 GB (peak 2.7 GB)
- receipts:    evidence/forward-T{512,1024,2048,4096}.json (32 layers x 6 passes each),
               evidence/expand.json (L0: shipped/ext8416/ext9600 census+ABBA),
               evidence/expand-L15.json (L15: ext9440/ext9600 cliff map),
               evidence/expand-L0-8192.json (L0: ext9440 cliff map),
               evidence/capture-T*.npz (in-situ layer-0 activations),
               evidence/suite-token-distribution.json (400 suite rows, encode_record)
- new ANE programs compiled (content-addressed in ~/.cache/enginetailor/clef-ane): ext8416-L0, ext9600-L0, ext9440-L0, ext9440-L15 (cache-hit), ext9600-L15; each placement-checked, G1-censused on real activations (isfinite first, corr>=0.99, warm_cpu audit) before timing
