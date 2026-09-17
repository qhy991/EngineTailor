# SUPERSEDED — do not dispatch

Auto-drafted by profile_ops from attn.core's ideal-floor headroom.

Use instead: [`qwen3-4b-b200-prefill-ttft.md`](qwen3-4b-b200-prefill-ttft.md)
(prefill GPU-busy is dominated by rmsnorm/qk_norm/rope launches, not attn.core).
