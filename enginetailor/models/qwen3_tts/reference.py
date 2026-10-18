"""Official inference and trusted trajectory observation/replay.

Observers retain detached device tensors and copy them after synchronization.
They do not change logits, generation arguments, RNG state or codec inputs.
Teacher replay forces BOTH generators to the frozen reference sequence; raw
forward logits are observed before any sampling processor modifies scores.
Replay is a correctness run, never the performance measurement.
"""
from __future__ import annotations

from contextlib import contextmanager
import time
import resource
import sys


REFERENCE_SAMPLING_COMPATIBILITY = "mps-empty-talk-history-clone-v1"


@contextmanager
def empty_history_repetition_compatibility(tts):
    """Restore the empty-update identity only for this pinned MPS Talker.

    The official nonempty processor remains unchanged. This is an explicit
    reference version change; old output corpora remain historical evidence.
    """
    import torch
    from functools import wraps
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

    talker = tts.model.talker
    original_factory = talker._get_logits_processor
    missing = object()
    previous_attribute = vars(talker).get("_get_logits_processor", missing)

    class EmptyHistoryRepetitionPenalty:
        def __init__(self, original):
            self.original = original

        def __call__(self, input_ids, scores):
            original = self.original
            if (
                scores.device.type == "mps"
                and input_ids.device == scores.device
                and scores.dtype == torch.float32
                and input_ids.dtype == torch.int64
                and tuple(scores.shape) == (1, 3072)
                and tuple(input_ids.shape) == (1, 0)
                and original.penalty == 1.05
                and original.prompt_ignore_length is None
                and original.logits_indices is None
                and original.cu_seq_lens_q is None
            ):
                return scores.clone()
            return original(input_ids, scores)

    @wraps(original_factory)
    def compatible_factory(*args, **kwargs):
        processors = original_factory(*args, **kwargs)
        return type(processors)(
            EmptyHistoryRepetitionPenalty(processor)
            if type(processor) is RepetitionPenaltyLogitsProcessor else processor
            for processor in processors
        )

    talker._get_logits_processor = compatible_factory
    try:
        yield
    finally:
        if previous_attribute is missing:
            delattr(talker, "_get_logits_processor")
        else:
            talker._get_logits_processor = previous_attribute


def generate(tts, case, settings):
    return tts.generate_custom_voice(
        text=case["text"], language=case["language"], speaker=case["speaker"],
        instruct=case["instruct"], **settings)


def decode(tts, codec_inputs):
    return tts.model.speech_tokenizer.decode(codec_inputs)


def to_cpu(value):
    if hasattr(value, "detach"):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_cpu(item) for item in value]
    return value


@contextmanager
def observe(tts, *, trajectory=None, capture_logits=False):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    talker = tts.model.talker
    predictor = talker.code_predictor
    codec = tts.model.speech_tokenizer
    captured = {"predictor_sequences": [], "talker_logits": [],
                "predictor_logits": [], "phase_seconds": {}}
    originals = [(tts.model, "generate", tts.model.generate),
                 (talker, "generate", talker.generate),
                 (predictor, "generate", predictor.generate),
                 (codec, "decode", codec.decode)]
    handles = []
    replay_index = 0

    class ForceTrajectory(LogitsProcessor):
        def __init__(self, tokens):
            self.tokens = tokens.to("mps")
            self.index = 0

        def __call__(self, input_ids, scores):
            if self.index >= self.tokens.shape[-1]:
                raise RuntimeError("generation exceeded the frozen teacher trajectory")
            result = torch.full_like(scores, -float("inf"))
            result.scatter_(1, self.tokens[:, self.index:self.index + 1], 0)
            self.index += 1
            return result

    def with_force(kwargs, tokens):
        kwargs = dict(kwargs)
        processors = list(kwargs.get("logits_processor", []))
        processors.append(ForceTrajectory(tokens))
        kwargs["logits_processor"] = LogitsProcessorList(processors)
        return kwargs

    def wrapped_talker(*args, **kwargs):
        captured["effective_talker_arguments"] = {
            key: value for key, value in kwargs.items()
            if key not in {"inputs_embeds", "attention_mask", "trailing_text_hidden", "tts_pad_embed"}}
        if trajectory is not None:
            kwargs = with_force(kwargs, trajectory["talker_sequence"])
        result = originals[1][2](*args, **kwargs)
        captured["talker_sequence"] = result.sequences.detach()
        return result

    def wrapped_predictor(*args, **kwargs):
        nonlocal replay_index
        captured.setdefault("effective_predictor_arguments", []).append({
            key: value for key, value in kwargs.items() if key != "inputs_embeds"})
        if trajectory is not None:
            if replay_index >= len(trajectory["predictor_sequences"]):
                raise RuntimeError("unexpected extra predictor invocation")
            kwargs = with_force(kwargs, trajectory["predictor_sequences"][replay_index])
            replay_index += 1
        result = originals[2][2](*args, **kwargs)
        captured["predictor_sequences"].append(result.sequences.detach())
        return result

    def timed(operation, label):
        def call(*args, **kwargs):
            torch.mps.synchronize()
            started = time.perf_counter()
            if label == "codec":
                captured["codec_inputs"] = args[0] if args else kwargs["encoded"]
            result = operation(*args, **kwargs)
            torch.mps.synchronize()
            captured["phase_seconds"][label] = time.perf_counter() - started
            return result
        return call

    if capture_logits:
        def hook(label):
            def call(module, args, result):
                # Clone only the prediction row. Detach alone shares storage
                # with outputs that Transformers may update later.
                captured[label].append(result.logits[:, -1, :].detach().clone())
            return call
        handles = [talker.register_forward_hook(hook("talker_logits")),
                   predictor.register_forward_hook(hook("predictor_logits"))]
    try:
        tts.model.generate = timed(originals[0][2], "talker_and_code_predictor")
        talker.generate = wrapped_talker
        predictor.generate = wrapped_predictor
        codec.decode = timed(originals[3][2], "codec")
        yield captured
        if trajectory is not None and replay_index != len(trajectory["predictor_sequences"]):
            raise RuntimeError("teacher replay did not consume all predictor trajectories")
    finally:
        for module, name, operation in originals:
            setattr(module, name, operation)
        for handle in handles:
            handle.remove()


def infer(tts, case, settings, *, path="reference", trajectory=None, capture_logits=False):
    import torch
    from . import candidate
    torch.manual_seed(case["seed"])
    torch.mps.synchronize()
    started = time.perf_counter()
    with empty_history_repetition_compatibility(tts), observe(
            tts, trajectory=trajectory, capture_logits=capture_logits) as captured:
        wavs, sample_rate = (generate if path == "reference" else candidate.generate)(tts, case, settings)
    torch.mps.synchronize()
    captured["end_to_end_seconds"] = time.perf_counter() - started
    captured["driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    captured["current_allocated_bytes"] = torch.mps.current_allocated_memory()
    # MPS exposes current/driver allocation, not a reliable high-water mark.
    captured["peak_memory_bytes"] = None
    captured["peak_memory_status"] = "unavailable: MPS allocation APIs are current counters"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    captured["process_lifetime_peak_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
    captured["process_peak_scope"] = "process lifetime RSS including startup; not GPU allocator peak or request-only peak"
    return wavs, sample_rate, to_cpu(captured)
