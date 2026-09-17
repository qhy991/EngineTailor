# Ecosystem review — llama31-b200-mk-islands (2026-08-06)

Scope: decomposing the monolithic 8B decode megakernel into islands + graph glue.
Reviewed candidates and rationale:

- triton: admitted for trial — persistent 148-CTA Down/o_proj matvec islands (3.8->6 TB/s target).
- cutlass: admitted for trial — alternative implementation for the same matvec islands on SM100.
- cublas/cublasLt: admitted for trial — lm_head GEMV carve-out baseline (vocab-scale reduction
  misfits the 148-SM static megakernel partition).
- torch-cuda-graphs: admitted — the glue layer; boundaries priced at ~1.3us each, budgeted in
  every carve-out's boundary account.
- flashinfer / cudnn-frontend attention: deferred — short-context attention share is ~2% of
  decode wall (prior: qwen3-4b decode-attention swap REJECTED); revisit only with long-context
  evidence and graph-capture legality proof (KV length under replay).
- hazyresearch megakernels (local checkouts): rejected as source — read-only design reference
  only (instruction/page architecture, boundary choices).
- diffusers/vae stacks: out of scope for this campaign.
