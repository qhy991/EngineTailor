"""Trusted official Qwen3-ASR Transformers path for the pinned legacy checkpoint.

The model and processor come from qwen-asr 0.0.6 (Transformers 4.57.6).
Preparation is CPU-only. Model construction requires an explicit device;
there is no automatic CPU/MPS fallback and no output repetition repair.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.metadata
import inspect
from pathlib import Path


EOS_TOKEN_IDS = [151643, 151645]
LANGUAGES = {"zh": "Chinese", "en": "English"}


@lru_cache(maxsize=2)
def _processor(snapshot: str):
    import qwen_asr  # Registers the official checkpoint config and processor.
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(snapshot, fix_mistral_regex=True,
                                         local_files_only=True, trust_remote_code=False)


def prepare_inputs(snapshot, audio_path, language):
    """Prepare one real local clip with Qwen's unmodified normalization/processor."""
    from qwen_asr.inference.utils import normalize_audio_input
    if language not in LANGUAGES:
        raise ValueError("the fixed ASR suite supports zh and en")
    path = Path(audio_path).expanduser().resolve(strict=True)
    processor = _processor(str(Path(snapshot).expanduser().resolve(strict=True)))
    waveform = normalize_audio_input(str(path))
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt += f"language {LANGUAGES[language]}<asr_text>"
    tensors = processor(text=[prompt], audio=[waveform], return_tensors="pt", padding=True)
    return {"prompt_token_ids": tensors["input_ids"][0].tolist(),
            "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "audio_path": str(path), "language": language, "prompt_text": prompt,
            "normalized_waveform_sha256": hashlib.sha256(waveform.tobytes()).hexdigest(),
            "normalized_samples": int(waveform.size), "waveform": waveform,
            "input_features": tensors["input_features"].numpy(),
            "feature_attention_mask": tensors["feature_attention_mask"].numpy(),
            "tensors": tensors}


class Reference:
    """One official model on an explicitly selected device and precision."""

    def __init__(self, snapshot, *, device="mps", dtype="bfloat16"):
        import torch
        from qwen_asr import Qwen3ASRModel
        if device not in {"cpu", "mps"} or dtype not in {"bfloat16", "float32"}:
            raise ValueError("reference requires explicit cpu/mps and bfloat16/float32")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was selected but is unavailable")
        self.snapshot = Path(snapshot).expanduser().resolve(strict=True)
        self.wrapper = Qwen3ASRModel.from_pretrained(
            str(self.snapshot), dtype=getattr(torch, dtype), device_map=device,
            attn_implementation="eager", local_files_only=True,
            max_inference_batch_size=1, max_new_tokens=256,
        )
        self.model = self.wrapper.model.eval()
        self.processor = self.wrapper.processor
        self.device = device
        self.dtype = dtype

    def prepare_audio(self, audio_path, language):
        return prepare_inputs(self.snapshot, audio_path, language)

    def _model_inputs(self, inputs):
        return inputs["tensors"].to(self.model.device).to(self.model.dtype)

    def generate(self, inputs, max_new_tokens=256):
        """Use official greedy generation and retain its complete trajectory."""
        import torch
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256:
            raise ValueError("max_new_tokens must be an integer in [1, 256]")
        with torch.inference_mode():
            model_inputs = self._model_inputs(inputs)
            result = self.model.generate(
                **model_inputs, max_new_tokens=max_new_tokens, do_sample=False,
                eos_token_id=EOS_TOKEN_IDS, pad_token_id=151643,
                output_logits=True,
            )
            prompt_length = model_inputs["input_ids"].shape[1]
            tokens = result.sequences[0, prompt_length:].tolist()
            predictions = [int(logits[0].argmax().item()) for logits in result.logits]
        if len(tokens) != len(predictions):
            raise RuntimeError("official generation did not return one prediction per output token")
        if tokens != predictions:
            raise RuntimeError("generation processors changed the raw greedy top-1 trajectory")
        raw = self.processor.tokenizer.decode(tokens, skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
        text = self.processor.tokenizer.decode(tokens, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False).strip()
        return {"token_ids": tokens, "teacher_token_ids": predictions,
                "raw_text": raw, "text": text,
                "finish_reason": "eos" if tokens and tokens[-1] in EOS_TOKEN_IDS else "length"}

    def teacher_forced(self, inputs, trajectory):
        """Predict each step while consuming the supplied original trajectory."""
        import torch
        if not trajectory or any(type(t) is not int or t < 0 for t in trajectory):
            raise ValueError("teacher forcing requires a nonempty integer token trajectory")
        predictions = []
        with torch.inference_mode():
            prepared = self._model_inputs(inputs)
            thinker = self.model.thinker
            prompt_length = prepared["input_ids"].shape[1]
            output = thinker(**prepared, use_cache=True,
                             cache_position=torch.arange(prompt_length, device=self.model.device))
            for index, teacher_token in enumerate(trajectory):
                predictions.append(int(output.logits[0, -1].argmax().item()))
                if index + 1 == len(trajectory):
                    break
                position = prompt_length + index
                output = thinker(
                    input_ids=torch.tensor([[teacher_token]], device=self.model.device),
                    attention_mask=torch.ones((1, position + 1), dtype=torch.long,
                                              device=self.model.device),
                    past_key_values=output.past_key_values, use_cache=True,
                    cache_position=torch.tensor([position], device=self.model.device),
                )
        return predictions

    def provenance(self):
        import torch
        from qwen_asr import Qwen3ASRModel
        from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration
        sources = {}
        for cls in (Qwen3ASRModel, Qwen3ASRForConditionalGeneration, type(self.processor)):
            source = Path(inspect.getfile(cls))
            sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        return {"backend": "official-qwen-asr-transformers", "device": self.device,
                "dtype": self.dtype, "attention_implementation": "eager",
                "torch": torch.__version__, "qwen_asr": importlib.metadata.version("qwen-asr"),
                "transformers": importlib.metadata.version("transformers"),
                "official_source_sha256": sources,
                "reference_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def close(self):
        import gc
        import torch
        self.wrapper = self.model = None
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()


def capture(snapshot, suite_path, output, *, device="mps", dtype="bfloat16"):
    """Freeze one source-bound original corpus once; never overwrite a prior run."""
    import json
    import platform
    import time
    from .collector import clean_commit, preflight
    from .contract import (GENERATION, ROOT, audio_path, canonical_hash, read_suite,
                           sha256_file, snapshot_identity, validate_corpus_data)
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("refusing to overwrite the original ASR corpus: " + str(output))
    source_commit = clean_commit(ROOT)
    suite = read_suite(suite_path)
    suite_hash = sha256_file(suite_path)
    checkpoint = snapshot_identity(snapshot)
    hardware = {**preflight(), "platform": platform.platform(), "machine": platform.machine()}
    started = time.time()
    reference = Reference(snapshot, device=device, dtype=dtype)
    corpus = {"schema_version": 1, "source_commit": source_commit,
              "suite_sha256": suite_hash, "snapshot": checkpoint,
              "generation": GENERATION, "eos_token_ids": EOS_TOKEN_IDS,
              "hardware": hardware, "reference_provenance": reference.provenance(),
              "started_unix": started, "cases": []}
    inputs = {"cases": []}
    try:
        for case in suite["cases"]:
            prepared = reference.prepare_audio(audio_path(case), case["language"])
            fixed = {**case, "prompt_token_ids": prepared["prompt_token_ids"]}
            if prepared["audio_sha256"] != case["audio_sha256"]:
                raise ValueError("audio changed during preparation: " + case["id"])
            answer = reference.generate(prepared, max_new_tokens=GENERATION["max_new_tokens"])
            if not answer["text"] or answer["finish_reason"] != "eos":
                raise ValueError("original speech transcription is empty or truncated: " + case["id"])
            payload = {key: answer[key] for key in ("token_ids", "text", "raw_text", "finish_reason")}
            row = {**fixed, **answer, "output_sha256": canonical_hash(payload),
                   "normalized_waveform_sha256": prepared["normalized_waveform_sha256"],
                   "normalized_samples": prepared["normalized_samples"]}
            corpus["cases"].append(row)
            inputs["cases"].append(fixed)
            print(json.dumps({"reference_case": row}, ensure_ascii=False), flush=True)
    finally:
        reference.close()
    if clean_commit(ROOT) != source_commit or sha256_file(suite_path) != suite_hash:
        raise ValueError("source or suite changed during original corpus capture")
    if snapshot_identity(snapshot) != checkpoint:
        raise ValueError("checkpoint changed during original corpus capture")
    # Re-read every immutable audio after execution, before issuing the corpus.
    for case in suite["cases"]:
        audio_path(case)
    validate_corpus_data(corpus, suite, suite_sha256=suite_hash, inputs=inputs,
                         snapshot_manifest_sha256=checkpoint["manifest_sha256"])
    corpus["elapsed_s"] = time.time() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(corpus, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("ASR REFERENCE FROZEN " + str(output) + " sha256=" + sha256_file(output), flush=True)
    return corpus


def main():
    import argparse
    from .contract import REFERENCE_PATH, SUITE_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    capture(args.snapshot, args.suite, args.output, device=args.device, dtype=args.dtype)


if __name__ == "__main__":
    main()
