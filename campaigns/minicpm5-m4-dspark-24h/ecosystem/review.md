# DSpark selective source admission review

Reviewed 2026-10-06 by Codex `/root/dspark_intake`. CPU-only source preparation; no model run or dependency installation. Target tuple is identical to the prior qualified campaign: MiniCPM5-2B f97400052a43d642bbc6e9975e2397e3ae6a6b52, M4/16GiB, BF16, B1, agent-v1-b1-ctx4096-o256, greedy/nonthinking. Preserve the five accepted target mechanisms and MLX0.31.2/MLX-LM0.31.3.

Actual web searches covered official model/conversion/runtime, native MLX DSpark, Metal compiler/kernel/cache, speculative scheduling and DeepSpec/llama.cpp. Coverage is partial; single-M4 communication is inapplicable and no new quantization is proposed. Broad discovery is new. Focused discovery is protocol-focused source inspection before this campaign's stock profile, not a claim of a fresh profile. Add separately identified focused evidence if new profile measurements change trials.

## Pinned sources and admission

- `mlx-dspark-native`: ARahim3/mlx-dspark d6042f38f0aa7dd3e03a2a406111d725056d45a3, MIT. Admit selective native draft math and explicit verification/rollback only.
- `official-minicpm5-dspark`: HF openbmb/MiniCPM5-2B-DSpark 114a20fdbf53220712c7fbdd7dccddbf1dedebb4, Apache-2.0. Admit exact official BF16 draft after full-file hash verification.
- `mlx`: ml-explore/mlx 68cf2fddd8de5edd8ab3d926391772b2e2cedad8, MIT. Reuse existing qualified primitives.
- `mlx-lm`: ml-explore/mlx-lm ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd, MIT. Reuse existing qualified target/cache interfaces.
- `deepspec-reference`: deepseek-ai/DeepSpec 005e03b81cec38b7da6399833d609ee89a2587f2, MIT. Algorithm/reference reuse only, no training stack.
- `llama-cpp-dspark`: ggml-org/llama.cpp 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f, MIT. Deferred runtime substitution; independent algorithm reference only.
- `sglang-dspark`: sgl-project/sglang b524de2de6890b5d343f17d7c6f5b1cc6b5e35c4, Apache-2.0. Reject M4 runtime trial, given historical CUDA/NPU-only preflight. New pin is provenance, not a claim the old preflight ran this newer commit. No repeated MPS trial.

## Official checkpoint and tensor mapping

Pinned HF API gives model.safetensors size647558522 and SHA256 `ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97`. A range request read only first65536 bytes; parsed JSON header is6512 bytes. Independent header arithmetic confirms62 tensors, all BF16, exactly323776001 parameters. Full tensor bytes were not downloaded or hashed here.

Config: five layers, hidden2048, intermediate6144, heads16/KVheads2, head_dim128, rope_theta5000000, RMS eps1e-6, SiLU, block7, mask75982, taps[1,10,20,30,39], target_layers42, vocab130560, Markov rank256. Qwen3DSparkModel is the draft backbone; target remains Llama.

Exact-name mapping has fc.weight[2048,10240], hidden_norm[2048], five layers with input/post-attention RMS norms, q/k head norms[128], q/o[2048,2048], k/v[256,2048], gate/up[6144,2048], down[2048,6144]; norm[2048]; markov_w1 and markov_w2 both[130560,256]; confidence projection[1,2304] plus bias[1]. No embedding, lm_head, d2t or t2d tensors: bind target embedding/head. Equal draft_vocab_size and vocab_size means full vocab. Validate all keys/shapes/dtypes strictly; do not execute remote auto_map code.

Layer semantics agree independently: DeepSpec common.py:52 uses HF hidden_states[layer_id+1]; MLX target.py captures zero-based post-layer outputs; llama.cpp conversion/qwen.py:798 adds one to the tap IDs because its runtime extracts layer inputs. Thus GGUF[2,11,21,31,40] equals MLX post-layer[1,10,20,30,39].

## Actual algorithm and adaptation conditions

MLX model.py concatenates five target residual taps, computes hidden_norm(fc(...)), and caches per-draft-layer projected committed context K/V. It embeds [anchor,mask*6], runs five q/k-normalized GQA layers with RoPE and bidirectional block attention, applies the shared target head and sequential rank256 previous-token Markov correction. Block KV remains scratch. DeepSpec masks context strictly before the anchor and allows all same-block positions.

MLX generate.py:1364 runs the real backbone; the target verifies [pending]+draft; contiguous argmax-matching prefix is accepted followed by target replacement/bonus. At1475 it trims rejected target KV and appends only pending+accepted hidden rows to draft context. Dense target.py:575 implements trim. llama.cpp common/speculative.cpp:1075/:1326 corroborates anchor-as-pos0 with seven proposals. This is a real trained drafter, not a normal small causal draft or historical ngram proposal.

1. Package requires MLX>=0.32.0, MLX-LM>=0.31.3, MLX-VLM>=0.6.12. Generic model.py imports MLX-VLM RoPE even for simple RoPE. Do not install wholesale into qualified MLX0.31.2. Selectively reuse with existing native RoPE and attribution; any dependency change needs isolated pinning and requalification.
2. load_drafter defaults quantize=True/bits4. Explicitly keep BF16 and strict loading, use a hash-verified pinned local snapshot. Its default unpinned remote resolver is not acceptable.
3. dspark_generate defaults lookup_drafts=True and cap2; cap controller can park speculation. Initial genuine path must disable lookup/parking, run block7, fail explicitly on missing draft dependencies, and record actual draft calls/proposed/accepted counts/tokens per verify/fallback/peak memory.
4. Reviewed upstream output-cap bug: only outer loop checks max_new_tokens; real draft cap and emitted committed block are not clamped to remaining budget. Append loop stops only EOS. Final block can overshoot. Fix ET output emission and cache positions while retaining trained seven-slot bidirectional backbone.
5. EOS/cache risk: caches update through accepted block before output truncates at EOS. Fresh-request disposal may hide suffix rows past emitted EOS. Define and independently check terminal cache position and new-request isolation; test all-reject/partial/full, block7, EOS-middle, output-tail.
6. Multirow tapped target verification must retain selected transforms and protected oracle. Freeze this campaign's no-draft original16 answers before source edits; keep real-trajectory per-language teacher-forced>=98%, corrupt-output control, and complete semantic answer review bound to exact source/output hashes. Free-running token identity is diagnostic, not the numerical gate.
7. Selectable correct support does not establish speed/default enablement. Require independent stable positive paired normal-EOS E2E gain for ON/OFF with same precision/version/template/cold KV; full16x5 EOS256 plus fixed64 diagnostics, peak memory, independent final verification and exact-commit public qualification remain required. Upstream M4 Pro advertising and historical llama F16 results are not this target's measurements.

This intake grants bounded selective trials only. No permission for wholesale package/server reuse, lookup, arbitrary conversions, quantization, hidden fallback, target oracle edits or default enablement. Preserve MIT license/NOTICE for copied code and Apache-2.0 model provenance. Saved source files are supplementary evidence, not live runtime imports.
