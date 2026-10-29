"""Independent Transformers FP32 CPU reference. This module never imports mlx_vlm."""
from .contract import MAX_TOKENS, build_prompt, input_identity, load_image, snapshot_identity, validate_request, validate_result


class Reference:
    def __init__(self, snapshot):
        from importlib.metadata import version
        import torch
        from transformers import AutoProcessor, Qwen3_5ForSequenceClassification
        root, self.identity = snapshot_identity(snapshot)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True)
        self.model = Qwen3_5ForSequenceClassification.from_pretrained(
            root, dtype=torch.float32, num_labels=2, local_files_only=True).to("cpu").eval()
        self.identity.update(precision="fp32", backend="transformers-cpu",
                             versions={name: version(name) for name in ("torch", "transformers")})

    def predict(self, record):
        validate_request(record)
        before = input_identity(record)
        images = [load_image(record[k]) for k in ("orig_image", "render_image")]
        inputs = self.processor(images=images, text=build_prompt(record["ocr_text"]),
                                return_tensors="pt", add_special_tokens=False)
        ids = inputs["input_ids"].tolist()
        if len(ids) != 1 or not 0 < len(ids[0]) <= MAX_TOKENS:
            raise ValueError(f"Jev supports at most {MAX_TOKENS} input tokens; no truncation")
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits.float()
            probabilities = self.torch.softmax(logits, dim=-1)
        row = {"probabilities": probabilities[0].tolist(), "logits": logits[0].tolist(),
               "input_ids": ids[0], "n_tokens": len(ids[0]), "input_sha256": before}
        if before != input_identity(record):
            raise ValueError("request image bytes changed during reference execution")
        return validate_result(row)
