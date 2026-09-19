"""Legacy Qwen/Llama checkpoint entrypoints.

The shared reader lives in omoe.checkpoint. Keep these names while existing
judges and callers use the historical family-local import path. Target-specific
weight packing and checkpoint identity checks stay outside the raw reader.
"""
from omoe.checkpoint import find_model_dir
from omoe.checkpoint import load_safetensors_checkpoint as load_qwen3

__all__ = ["find_model_dir", "load_qwen3"]
