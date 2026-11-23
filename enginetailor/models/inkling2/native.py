# SPDX-License-Identifier: Apache-2.0
"""In-tree Inkling-2-Mini execution: load, prompt and greedy generation (no oMLX).

The forward pass is the vendored oMLX 0.8.2 text engine under ``vendor/``. This module
owns everything around it that the oMLX server used to own:

* loading: ``config.json`` + safetensors -> ``vendor.model_impl.Model``, with the same
  quantization handling as ``mlx_lm.utils.load_model`` (called through its public helpers,
  nothing registered into ``mlx_lm``), and the ModelOpt NVFP4 declaration of the original
  release dropped exactly as oMLX's ``normalize_inkling2_modelopt_quant`` does;
* prompting: the checkpoint's own ``chat_template.jinja`` with a generation prompt;
* thinking budget 0: the close pattern ``<|end_message|><|message_model|><|content_text|>``
  is forced as the first generated tokens, as oMLX's ``ThinkingBudgetProcessor`` does;
* greedy decoding with ``ignore_eos`` semantics (the frozen workload never stops on EOS).

MTP (the DSpark draft) is Stage B and is not used here: this is the MTP-off engine.

Runs under an interpreter that has ``mlx`` and ``mlx_lm`` (today the oMLX-bundled
cpython-3.11 with ``framework-mlx-base`` on ``sys.path``; see ``python_env()``).
"""

from __future__ import annotations

import glob
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

THINK_CLOSE = ("<|end_message|>", "<|message_model|>", "<|content_text|>")
APP_PYTHON = Path("/Applications/oMLX.app/Contents/Resources/Python")


def python_env() -> dict:
    """The interpreter that provides mlx/mlx_lm for this lane (no omlx package on the path)."""
    return {
        "PYTHONHOME": str(APP_PYTHON / "cpython-3.11"),
        "python": str(APP_PYTHON / "cpython-3.11" / "bin" / "python3"),
        "site_packages": str(APP_PYTHON / "framework-mlx-base" / "lib" / "python3.11" / "site-packages"),
    }


def _normalize_config(config: dict) -> dict:
    from .vendor import INKLING2_MODEL_TYPES

    if config.get("model_type") in INKLING2_MODEL_TYPES and not isinstance(config.get("quantization"), dict):
        qc = config.get("quantization_config")
        if isinstance(qc, dict) and qc.get("quant_method") == "modelopt":
            # The release declares its native NVFP4/MXFP8 experts as ModelOpt NVFP4; the
            # Inkling-2 loader builds the expert carriers itself (vendor.loader).
            del config["quantization_config"]
    return config


def load(model_dir: str | Path):
    """Build the vendored model from a checkpoint directory; returns ``(model, tokenizer, config)``."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import utils as lu

    from .vendor.model_impl import Model, ModelArgs

    path = Path(model_dir)
    config = _normalize_config(lu.load_config(path))
    weights: dict = {}
    for wf in sorted(glob.glob(str(path / "model*.safetensors"))):
        weights.update(mx.load(wf))
    if not weights:
        raise FileNotFoundError(f"no model*.safetensors in {path}")
    model = Model(ModelArgs.from_dict(config))
    weights = model.sanitize(weights)

    quantization = config.get("quantization")
    if quantization is not None:
        def class_predicate(p, m):
            if p in quantization:
                return quantization[p]
            if not hasattr(m, "to_quantized") or f"{p}.scales" not in weights:
                return False
            params = lu.infer_quant_config(p, m, weights)
            if f"{p}.global_scale" in weights and lu._takes_global_scale(m):
                params["global_scale"] = True
            return params

        nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"],
                    mode=quantization.get("mode", "affine"), class_predicate=class_predicate)
    model.eval()
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    tokenizer = lu.load_tokenizer(path)
    return model, tokenizer, config


def prompt_ids(tokenizer, messages: Sequence[dict]) -> list[int]:
    """Chat-templated prompt ids, the in-tree equivalent of the server's ``/v1/tokenize``."""
    ids = tokenizer.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return [int(t) for t in ids]


def forced_prefix(tokenizer) -> list[int]:
    out = []
    for piece in THINK_CLOSE:
        tid = tokenizer.convert_tokens_to_ids(piece)
        if not isinstance(tid, int) or tid < 0:
            raise ValueError(f"tokenizer has no id for {piece!r}")
        out.append(tid)
    return out


@dataclass
class Generation:
    prompt_tokens: int
    tokens: list[int]
    text: str
    ttft_s: float
    decode_s: float
    peak_memory_gb: float
    forced: int = 0
    step_ms: list[float] = field(default_factory=list)

    @property
    def tpot_ms(self) -> float:
        n = len(self.tokens) - 1
        return 1000.0 * self.decode_s / n if n > 0 else float("nan")


def generate(model, tokenizer, ids: Sequence[int], max_tokens: int, *, prefill_step: int = 2048,
             thinking_budget_zero: bool = True) -> Generation:
    """Greedy generation, ``max_tokens`` tokens, EOS ignored; fresh cache per call."""
    import mlx.core as mx

    cache = model.make_cache()
    prompt = mx.array([list(ids)])
    mx.reset_peak_memory()
    start = time.perf_counter()
    for i in range(0, prompt.shape[1] - 1, prefill_step):
        chunk = prompt[:, i: min(i + prefill_step, prompt.shape[1] - 1)]
        model(chunk, cache=cache)
        mx.eval([c.state for c in cache])
    logits = model(prompt[:, -1:], cache=cache)
    forced = forced_prefix(tokenizer) if thinking_budget_zero else []
    out: list[int] = []
    step_ms: list[float] = []
    first_at = None
    while len(out) < max_tokens:
        t0 = time.perf_counter()
        if len(out) < len(forced):
            token = forced[len(out)]
        else:
            token = int(mx.argmax(logits[0, -1]).item())
        out.append(token)
        if first_at is None:
            first_at = time.perf_counter()
        if len(out) == max_tokens:
            break
        logits = model(mx.array([[token]]), cache=cache)
        mx.eval(logits)
        step_ms.append(1000.0 * (time.perf_counter() - t0))
    end = time.perf_counter()
    return Generation(prompt_tokens=prompt.shape[1], tokens=out,
                      text=tokenizer.decode(out[len(forced):]),
                      ttft_s=(first_at or end) - start, decode_s=end - (first_at or end),
                      peak_memory_gb=mx.get_peak_memory() / 2**30, forced=len(forced), step_ms=step_ms)


def suite_messages() -> Iterable[tuple[dict, list[dict]]]:
    """The frozen gate suite as chat messages (same envelope as ``gate.build_messages``)."""
    from . import contracts

    for prompt in contracts.build_prompts():
        yield prompt, [{"role": "system", "content": contracts.SYSTEM_MESSAGE},
                       {"role": "user", "content": contracts.USER_INSTRUCTION + str(prompt["text"])}]


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="In-tree Inkling-2 generation (MTP off)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--only", nargs="*", help="prompt ids (default: whole frozen suite)")
    ap.add_argument("--tokenize-only", action="store_true", help="check prompt token counts; no model load")
    a = ap.parse_args(argv)
    results = []
    if a.tokenize_only:
        from mlx_lm import utils as lu

        tokenizer = lu.load_tokenizer(Path(a.model_dir))
        for prompt, messages in suite_messages():
            ids = prompt_ids(tokenizer, messages)
            results.append({"id": prompt["id"], "declared": int(prompt["tokens"]), "native": len(ids),
                            "match": len(ids) == int(prompt["tokens"]), "tail": tokenizer.decode(ids[-6:])})
    else:
        model, tokenizer, _ = load(a.model_dir)
        for prompt, messages in suite_messages():
            if a.only and prompt["id"] not in a.only:
                continue
            ids = prompt_ids(tokenizer, messages)
            g = generate(model, tokenizer, ids, a.max_tokens)
            results.append({"id": prompt["id"], "declared": int(prompt["tokens"]), "prompt_tokens": g.prompt_tokens,
                            "tokens": g.tokens, "text": g.text, "ttft_s": round(g.ttft_s, 3),
                            "tpot_ms": round(g.tpot_ms, 3), "peak_memory_gb": round(g.peak_memory_gb, 2)})
            print(json.dumps({k: v for k, v in results[-1].items() if k not in ("tokens", "text")}), flush=True)
    Path(a.out).write_text(json.dumps({"engine": "enginetailor-native (vendored oMLX 0.8.2 text engine, MTP off)",
                                       "model_dir": a.model_dir, "results": results}, ensure_ascii=False, indent=1))
    print(json.dumps([{k: r[k] for k in ("id", "declared", "native", "match", "tail") if k in r} for r in results],
                     ensure_ascii=False) if a.tokenize_only else f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
