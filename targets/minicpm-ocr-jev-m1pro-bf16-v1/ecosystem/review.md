# MiniCPM-OCR-Jev M1 Pro broad intake review

2026-10-29: read the official MiniCPM-OCR-Jev model card and its vLLM, SGLang and Docker
guides; inspected the installed mlx-vlm 0.7.11 `minicpm_ocr_jev` and `qwen3_5` sources;
reread EngineTailor's d3-lite and Clef Qwen3.5 kernels and their recorded M1 Pro results.
Coverage is partial, not exhaustive.

Admit installed MLX and mlx-vlm for bounded BF16 graph, kernel, compile and scheduling trials
on the vision tower and the text backbone. Admit EngineTailor's d3-lite and Clef Qwen3.5 kernels as one reuse
candidate: they cover the same Qwen3.5 GDN, conv and RoPE operators but were sized for other
widths and weight formats, so each port must be re-gated at Jev's shapes.

Defer Core ML / ANE: Jev images vary in size per request, the M1 Pro ANE resident limit is
near 2.4 GB, and FP16 numerics need their own calibration against the FP32 oracle first.
Quantization is out of scope for this BF16 target. Admission is permission to try, never
evidence of a gain.
