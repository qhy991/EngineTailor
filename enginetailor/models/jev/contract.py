"""Jev's two-image request, local checkpoint and external workload contract."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

MODEL = "openbmb/MiniCPM-OCR-Jev"
REVISION = "56960237f0569eed11983fccfdc411c97d5db906"
DATASET = "openbmb/JevOCRBench"
DATASET_REVISION = "a26c4b32dcd3a95490842ca637b80edd2b71d975"
MAX_TOKENS = 3072
MODEL_FILES = ("config.json", "model.safetensors", "preprocessor_config.json", "processor_config.json",
               "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
USER_TAIL = (
    "第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n"
    "请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n"
    "这是一个二分类任务：一致标为 1，不一致标为 0。"
)


def build_prompt(ocr_text):
    """Match mlx-vlm 0.7.11's supplied Jev scoring prompt without importing MLX."""
    return (f"<|im_start|>user\n{VISION_PLACEHOLDER}OCR文本：\n{ocr_text}\n"
            f"{VISION_PLACEHOLDER}{USER_TAIL}<|im_end|>\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_request(record):
    if not isinstance(record, dict) or set(record) != {"orig_image", "render_image", "ocr_text"}:
        raise ValueError("a Jev request requires exactly orig_image, render_image and ocr_text")
    if not isinstance(record["ocr_text"], str):
        raise ValueError("ocr_text must be a string")
    for key in ("orig_image", "render_image"):
        value = record[key]
        if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_file():
            raise ValueError(f"{key} must name an existing absolute local image file")
    return record


def input_identity(record):
    validate_request(record)
    payload = {"prompt": build_prompt(record["ocr_text"]),
               "images": [sha256(record[k]) for k in ("orig_image", "render_image")]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_image(image):
    """Preserve the upstream RGB conversion and aspect-ratio padding, without rendering text."""
    from PIL import Image
    with Image.open(image) as source:
        image = source.convert("RGB")
    width, height = image.size
    if max(width, height) / min(width, height) > 199:
        size = (max(width, math.ceil(height / 199)), max(height, math.ceil(width / 199)))
        canvas = Image.new("RGB", size, "white")
        canvas.paste(image, ((size[0] - width) // 2, (size[1] - height) // 2))
        image = canvas
    return image


def snapshot_identity(snapshot):
    root = Path(snapshot).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("snapshot must be a local directory")
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", {})
    if (config.get("model_type") != "qwen3_5" or text.get("hidden_size") != 2048
            or text.get("num_hidden_layers") != 24 or config.get("problem_type") != "single_label_classification"):
        raise ValueError("checkpoint is not the declared MiniCPM-OCR-Jev architecture")
    with (root / "model.safetensors").open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    if header.get("score.weight", {}).get("shape") != [2, 2048]:
        raise ValueError("checkpoint must contain its trained two-class score.weight")
    return root, {"model": MODEL, "revision": REVISION,
                  "files": {name: sha256(root / name) for name in MODEL_FILES}}


def workload(path, split):
    path = Path(path).expanduser().resolve(strict=True)
    data = json.loads(path.read_text())
    if (data.get("schema") != "enginetailor.jev.workload.v1" or data.get("dataset") != DATASET
            or data.get("revision") != DATASET_REVISION or data.get("token_cap") != MAX_TOKENS):
        raise ValueError("workload identity or token cap differs from the declared Jev corpus")
    cases = []
    seen = set()
    for item in data[split]:
        cid = str(item["item_id"])
        if cid in seen:
            raise ValueError("duplicate workload item_id")
        seen.add(cid)
        record = {"ocr_text": item["ocr_text"]}
        for source, target, digest in (("image_path", "orig_image", "image_sha256"),
                                       ("render_image_path", "render_image", "render_sha256")):
            image = (path.parent / item[source]).resolve(strict=True)
            if path.parent not in image.parents or sha256(image) != item[digest]:
                raise ValueError(f"workload image escaped its root or changed: {cid}")
            record[target] = str(image)
        if type(item["tokens"]) is not int or not 0 < item["tokens"] <= MAX_TOKENS:
            raise ValueError(f"workload token count is outside the declared range: {cid}")
        validate_request(record)
        cases.append({"id": cid, "record": record, "tokens": item["tokens"],
                      "input_sha256": input_identity(record)})
    if not cases:
        raise ValueError("workload split is empty")
    return cases, {"dataset": DATASET, "revision": DATASET_REVISION, "workload_sha256": sha256(path),
                   "split": split, "token_cap": MAX_TOKENS}


def validate_result(row):
    values = row.get("probabilities")
    logits = row.get("logits")
    if (not isinstance(values, list) or len(values) != 2 or not isinstance(logits, list) or len(logits) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values + logits)
            or any(v < 0 or v > 1 for v in values) or abs(sum(values) - 1) > 1e-6):
        raise ValueError("Jev output must contain two finite logits and two normalized probabilities")
    maximum = max(logits)
    exps = [math.exp(v - maximum) for v in logits]
    if max(abs(p - e / sum(exps)) for p, e in zip(values, exps)) > 1e-6:
        raise ValueError("probabilities do not match the reported logits")
    ids = row.get("input_ids")
    if (not isinstance(ids, list) or not 0 < len(ids) <= MAX_TOKENS
            or any(type(i) is not int or i < 0 for i in ids) or row.get("n_tokens") != len(ids)):
        raise ValueError("output must retain the complete valid input token IDs")
    return row
