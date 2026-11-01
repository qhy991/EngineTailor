"""Original MLX Jev path, with request ownership and a pre-forward token limit.

FP16 compute candidate (task jev-fp16-compute): with JEV_FP16_COMPUTE != "0"
(default on) the whole forward runs FP16 end to end — weights, embeddings and
activations — while norms and softmax accumulation stay exactly as the stock
path keeps them (RMSNorm/LayerNorm/norm-gated weights and GDN A_log in FP32),
and logits and the two-class head are computed in FP32. The stock BF16 path is
fully restored by JEV_FP16_COMPUTE=0.

GPU/ANE wavefront candidate (task jev-ane-wavefront): with JEV_ANE_WAVEFRONT
!= "0" (default on) and coremltools importable, rows longer than 1600 tokens
run the text stack as a K=2 diagonal GPU/ANE wavefront (enginetailor/models/
jev/ane.py); short rows and the no-coremltools interpreter take the stock path
(the import guard logs once). The stock path is fully restored by
JEV_ANE_WAVEFRONT=0.
"""
import os

from importlib.metadata import version

from .contract import MAX_TOKENS, build_prompt, input_identity, snapshot_identity, validate_request, validate_result

FP16_ENV = "JEV_FP16_COMPUTE"

# Paths whose parameters keep the stock path's FP32 precision under the FP16
# forward: norm weights per the stock norm-precision preservation; GDN A_log
# (drives exp(-exp(A_log)...) decay; the stock cast predicate excludes it); and
# the two-class score head, so logits materialize in FP32 as the task requires.
FP32_KEEP_SUFFIXES = (
    ".input_layernorm.weight", ".post_attention_layernorm.weight",
    "model.norm.weight", ".q_norm.weight", ".k_norm.weight",
    ".A_log", "score.weight",
)


def fp16_enabled():
    return os.environ.get(FP16_ENV, "1") != "0"


def cast_model_fp16(model):
    """Cast every floating parameter to FP16 except the FP32-keep paths.

    The FP32 score weight makes the head GEMM promote its FP16 hidden state to
    FP32, so logits (and the softmax in `predict`) are computed in FP32.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    updated = {}
    for path, value in tree_flatten(model.parameters()):
        if not mx.issubdtype(value.dtype, mx.floating):
            updated[path] = value
        elif path.endswith(FP32_KEEP_SUFFIXES):
            updated[path] = value.astype(mx.float32)
        else:
            updated[path] = value.astype(mx.float16)
    model.update(tree_unflatten(list(updated.items())))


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
        from . import kernels
        self.vision_candidate = None
        compute_dtype = None
        if fp16_enabled():
            cast_model_fp16(self.model)
            mx.eval(self.model.parameters())
            compute_dtype = mx.float16
        if kernels.enabled():
            self.vision_candidate = kernels.CompiledVisionTower(
                self.model.vision_tower, compute_dtype=compute_dtype).install()
        # GPU/ANE wavefront: patches the text stack's model call when enabled
        # and coremltools is importable; falls back to the stock path (logged
        # once) otherwise. The one-time ~22 s program load is lazy, landing in
        # the first long request (bench/gate warmup), never in timed samples.
        from . import ane
        self.ane_wavefront = None
        if ane.enabled():
            self.ane_wavefront = ane.try_install(str(root), mx)
        # identity["precision"] stays "bf16": the registered gate binds a
        # candidate arm to the BF16 checkpoint class (gate.validate_receipt
        # requires it). The compute path is recorded separately.
        self.identity.update(precision="bf16", backend="mlx", versions=versions,
                             compute="fp16" if fp16_enabled() else "bf16",
                             ane_wavefront=self.ane_wavefront is not None)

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
