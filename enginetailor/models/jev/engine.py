"""Original MLX Jev path, with request ownership and a pre-forward token limit."""
from importlib.metadata import version

from .contract import MAX_TOKENS, build_prompt, input_identity, snapshot_identity, validate_request, validate_result


class Engine:
    def __init__(self, snapshot):
        root, self.identity = snapshot_identity(snapshot)
        versions = {name: version(name) for name in ("mlx", "mlx-vlm")}
        if versions != {"mlx": "0.32.4", "mlx-vlm": "0.7.11"}:
            raise ValueError(f"Jev requires its pinned MLX environment, got {versions}")
        import mlx.core as mx
        from mlx_vlm import load
        from mlx_vlm.models.minicpm_ocr_jev import scoring
        if scoring.build_prompt("probe") != build_prompt("probe"):
            raise ValueError("installed Jev scoring prompt differs from the reference")
        self.mx, self.scoring = mx, scoring
        self.model, self.processor = load(str(root))
        if tuple(self.model.score.weight.shape) != (2, 2048):
            raise ValueError("loaded Jev classifier lost its two-class head")
        mx.eval(self.model.parameters())
        self.identity.update(precision="bf16", backend="mlx", versions=versions)

    def predict(self, record):
        from mlx_vlm.utils import prepare_inputs
        validate_request(record)
        before = input_identity(record)
        images = [self.scoring.load_image(record[k]) for k in ("orig_image", "render_image")]
        inputs = prepare_inputs(self.processor, images=images, prompts=self.scoring.build_prompt(record["ocr_text"]),
                                add_special_tokens=False)
        ids = inputs["input_ids"].tolist()
        if len(ids) != 1 or not 0 < len(ids[0]) <= MAX_TOKENS:
            raise ValueError(f"Jev supports serial requests of at most {MAX_TOKENS} tokens; no truncation")
        logits = self.model(**inputs).logits.astype(self.mx.float32)
        probabilities = self.mx.softmax(logits, axis=-1)
        self.mx.eval(logits, probabilities)
        self.mx.synchronize()
        row = {"probabilities": probabilities[0].tolist(), "logits": logits[0].tolist(),
               "n_tokens": len(ids[0]), "input_ids": ids[0], "input_sha256": before}
        if before != input_identity(record):
            raise ValueError("request image bytes changed during prediction")
        return validate_result(row)
