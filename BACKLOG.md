# EngineTailor measured backlog

Add a direction only with measured recoverable share, a fixed target, an
explicit eligibility decision and a bounded acceptance rule. Missing
measurement is not a dispatch justification. Previous backlog decisions are
preserved under the [archive policy](docs/ARCHIVE.md).

| Direction | Target | Recoverable share | Status | Evidence |
|---|---|---|---|---|
| m4-host-dispatch | qwen3-06b-m4-bf16-p512-o128 | 65.69% diagnostic host/control zero-cost ceiling; achievable gain unknown | ELIGIBLE | runs/mac-qwen3-opt-bootstrap/RESULT.md; bounded candidate trials require paired positive gain + unchanged gate + semantic preservation |
| m4-full-step-stable-confirmation | qwen3-06b-m4-bf16-p512-o128 | Archived immutable-weight whole-step0.913431309% median paired gain,5/5 positive, old1% contract STOP; actual packaging0.112979ms diagnostic is not additive recovery. | ELIGIBLE | OWNER-STABLE-GAIN.md explicit reopen; runs/m4-full-decode-step-compile/RESULT.md and continuation step-manager-audit.json; new exact-source worker5 pairs plus separate manager5 pairs, every gain>0/median>0, unchanged quality/resource guards, no failed confirmation redraw |
| m4-decoder-block-state | qwen3-06b-m4-bf16-p512-o128 | Fresh complete stateful decoder-block screen: 9/9 byte-exact outputs/full KV, 9/9 positive isolated walls, median 2.229699%; native build 0.033500..0.042750 vs compiled 0.010416..0.012125 ms/block. E2E recoverable share unproven; local effects are not additive. | ELIGIBLE | campaigns/qwen3-m4-bf16-continuation/bootstrap/RESULT.md; state-discovery.json; bounded source-distinct block requires unchanged all-positive >=1% alternating paired gate and frozen-answer review |
| m4-full-decode-step-compile | qwen3-06b-m4-bf16-p512-o128 | Current accepted block integration16955ccf/source7dc07b6a reassessed: complete embedding/28-block/norm/head outputs/full KV exact at3 states, one reused trace. Isolated gains3.441560/0.764495/6.772650%; construction lower2/3 states. E2E recovery unproven; retained capture/clone/noise effects forbid extrapolation. | ELIGIBLE | campaigns/qwen3-m4-bf16-continuation/bootstrap/STEP-RESULT.md, step-tip-discovery.json and block-manager-audit.json; unchanged all-positive >=1% prospective paired E2E; source-distinct full-step live ownership trial, not another seed admission draw |
