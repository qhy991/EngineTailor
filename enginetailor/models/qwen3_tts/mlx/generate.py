"""Explicit B1 non-streaming CustomVoice schedule, with evaluated phase timing."""
import time


def prepare(model, case):
    import mlx.core as mx
    if case["speaker"].lower() not in model.supported_speakers:
        raise ValueError("Unsupported CustomVoice speaker")
    if case["language"].lower() not in model.supported_languages:
        raise ValueError("Unsupported CustomVoice language")
    # Reuse the pinned speaker/language/instruction prefix. Replace only the
    # upstream streaming text suffix with the official non_streaming_mode layout.
    embeds, _, pad = model._prepare_generation_inputs(
        text=case["text"], language=case["language"], speaker=case["speaker"],
        instruct=case.get("instruct", ""))
    ids = mx.array(model.tokenizer.encode(
        f"<|im_start|>assistant\n{case['text']}<|im_end|>\n<|im_start|>assistant\n"))[None]
    text = model.talker.text_projection(model.talker.get_text_embeddings()(ids[:, 3:-5]))
    eos = model.talker.text_projection(model.talker.get_text_embeddings()(
        mx.array([[model.config.tts_eos_token_id]])))
    codec_pad = model.talker.get_input_embeddings()(mx.array([[model.config.talker_config.codec_pad_id]]))
    codec_bos = model.talker.get_input_embeddings()(mx.array([[model.config.talker_config.codec_bos_id]]))
    return mx.concatenate([embeds[:, :-1], mx.concatenate([text, eos], axis=1) + codec_pad,
                           pad + codec_bos], axis=1), pad


def generate(model, case, settings, profile=False, teacher=None, capture_logits=False,
             predictor=None, talker_runner=None, frame_runner=None):
    import mlx.core as mx
    import numpy as np
    from ..contract import GENERATION
    if settings != GENERATION:
        raise ValueError("Only the fixed BF16 B1 non-streaming sampling protocol is supported")
    mx.random.seed(case["seed"])
    mx.synchronize()
    started = time.perf_counter()
    embeds, pad = prepare(model, case)
    mx.eval(embeds, pad)
    mx.synchronize()
    prepared = time.perf_counter()
    cache = model.talker.make_cache()
    if frame_runner is not None:
        frame_runner.reset_request()
    code_cache = model.talker.code_predictor.make_cache()
    cfg = model.config.talker_config
    if cfg.num_code_groups != 16 or cfg.codec_eos_token_id != 2150:
        raise ValueError("Unexpected codec geometry")
    suppress = [i for i in range(cfg.vocab_size - 1024, cfg.vocab_size) if i != cfg.codec_eos_token_id]
    history, codes, talker_logits, predictor_logits = [], [], [], []
    phases = {"talker": 0.0, "predictor": 0.0, "sample_and_schedule": 0.0, "full_frame": 0.0}
    reason = "length"
    limit = len(teacher) if teacher is not None else settings["max_new_tokens"]
    for step in range(limit):
        tick = time.perf_counter()
        if frame_runner is not None and frame_runner.ready(embeds, cache):
            forced = mx.array(teacher[step]) if teacher is not None else mx.zeros((16,), dtype=mx.int32)
            all_codes, embeds, logits, pred_rows, is_eos = frame_runner(embeds, pad, cache, step, forced)
            mx.eval(all_codes, embeds, logits, pred_rows, is_eos)
            first = all_codes[0, 0].item()
            history.append(first)
            if capture_logits:
                talker_logits.append(logits)
            if profile:
                mx.synchronize()
                phases["full_frame"] += time.perf_counter() - tick
            if first == cfg.codec_eos_token_id:
                reason = "teacher_eos" if teacher is not None else "eos"
                break
            if teacher is None and step == limit - 1:
                break
            if capture_logits:
                predictor_logits.extend([pred_rows[:, i, :] for i in range(15)])
            codes.append(all_codes)
            if step % 25 == 0:
                print(f"compiled_frame frame={step + 1} elapsed={time.perf_counter() - started:.3f}s", flush=True)
            continue
        logits, hidden = (talker_runner or model.talker)(embeds, cache=cache)
        if capture_logits:
            talker_logits.append(logits[:, -1, :].astype(mx.float32))
        if profile or teacher is not None:
            mx.eval(logits, hidden)
            mx.synchronize()
        if profile:
            phases["talker"] += time.perf_counter() - tick
        sample_start = time.perf_counter()
        token = (mx.array([[int(teacher[step][0])]]) if teacher is not None else
                 model._sample_token(logits.astype(mx.float32), temperature=settings["temperature"],
                     top_k=settings["top_k"], top_p=settings["top_p"],
                     repetition_penalty=settings["repetition_penalty"],
                     repetition_context_size=limit + 1, generated_tokens=history,
                     suppress_tokens=suppress + ([cfg.codec_eos_token_id] if step < 2 else [])))
        mx.eval(token)
        first = token.item()
        history.append(first)
        if frame_runner is not None:
            frame_runner.observe_native(token)
        if first == cfg.codec_eos_token_id:
            reason = "teacher_eos" if teacher is not None else "eos"
            break
        if teacher is None and step == limit - 1:
            # Official residual-code generation occurs on the subsequent Talker
            # forward. A length-capped final first-code token has no full frame.
            break
        phases["sample_and_schedule"] += time.perf_counter() - sample_start
        tick = time.perf_counter()
        if predictor is not None:
            forced = mx.array(teacher[step]) if teacher is not None else mx.zeros((16,), dtype=mx.int32)
            all_codes, codec_embed, pred_rows = predictor(hidden[:, -1:, :], token, forced)
            if capture_logits:
                predictor_logits.extend([pred_rows[:, i, :] for i in range(15)])
            embeds = pad + codec_embed
            mx.eval(embeds, all_codes, pred_rows)
            if profile:
                mx.synchronize()
                phases["predictor"] += time.perf_counter() - tick
            codes.append(all_codes)
            if step % 25 == 0:
                print(f"compiled_predictor frame={step + 1} elapsed={time.perf_counter() - started:.3f}s", flush=True)
            continue
        model._reset_code_cache(code_cache)
        code_tokens = [token]
        for group in range(15):
            inputs = (mx.concatenate([hidden[:, -1:, :], model.talker.get_input_embeddings()(token)], axis=1)
                      if group == 0 else model.talker.code_predictor.codec_embedding[group - 1](code_tokens[-1]))
            logits, code_cache, _ = model.talker.code_predictor(inputs, cache=code_cache, generation_step=group)
            if capture_logits:
                predictor_logits.append(logits[:, -1, :].astype(mx.float32))
            if teacher is not None:
                # Forced tokens otherwise make these lazy logits dead work.
                mx.eval(logits)
            next_code = (mx.array([[int(teacher[step][group + 1])]]) if teacher is not None else
                         model._sample_token(logits.astype(mx.float32),
                             temperature=settings["subtalker_temperature"],
                             top_k=settings["subtalker_top_k"], top_p=settings["subtalker_top_p"]))
            code_tokens.append(next_code)
        all_codes = mx.concatenate(code_tokens, axis=1)
        codec_embeds = [model.talker.get_input_embeddings()(code_tokens[0])]
        codec_embeds.extend(model.talker.code_predictor.codec_embedding[i](code)
                            for i, code in enumerate(code_tokens[1:]))
        embeds = pad + mx.concatenate(codec_embeds, axis=1).sum(axis=1, keepdims=True)
        mx.eval(embeds, all_codes)
        if profile:
            mx.synchronize()
            phases["predictor"] += time.perf_counter() - tick
        codes.append(all_codes)
        if step % 25 == 0:
            print(f"frame={step + 1} elapsed={time.perf_counter() - started:.3f}s", flush=True)
    mx.synchronize()
    generated = time.perf_counter()
    if not codes:
        raise RuntimeError("Generation produced no codec frames")
    codes = mx.stack(codes, axis=1)
    # No padding exists in B1. Code zero is valid, so retain exactly F*1920
    # samples instead of upstream's code>0 valid-length heuristic.
    audio = model.speech_tokenizer.decoder.chunked_decode(mx.transpose(codes, (0, 2, 1))).squeeze()
    mx.eval(audio, codes, talker_logits, predictor_logits)
    mx.synchronize()
    audio_host = np.array(audio.astype(mx.float32))
    ended = time.perf_counter()
    return {"audio": audio, "audio_host": audio_host, "codes": codes, "talker_logits": talker_logits,
            "predictor_logits": predictor_logits, "tokens": history,
            "metadata": {"finish_reason": reason, "codec_frames": len(codes[0]),
                "samples": audio.size, "sample_rate": model.sample_rate,
                "duration_seconds": audio.size / model.sample_rate,
                "total_seconds": ended - started,
                "rtf": (ended - started) / (audio.size / model.sample_rate),
                "phase_seconds": {"conditioning": prepared - started,
                    "autoregression": generated - prepared, "codec": ended - generated,
                    **(phases if profile else {})},
                "profile_adds_synchronization": profile, "peak_mlx_bytes": mx.get_peak_memory(),
                "peak_memory_scope": "cumulative process MLX allocation peak, including startup and preceding requests",
                "compile_counters": ({"scope": talker_runner.scope, "traces": dict(talker_runner.trace_counts),
                    "compiled_calls": talker_runner.compiled_calls, "native_calls": talker_runner.native_calls}
                    if talker_runner is not None else {"scope": "whole_hot_frame", "traces": frame_runner.trace_count,
                    "talker_traces": dict(frame_runner.talker.trace_counts), "compiled_calls": frame_runner.compiled_calls,
                    "terminal_extra_predictor_work": "EOS and capped-final predictor work is computed, timed and discarded"} if frame_runner is not None else None),
                "compile_counter_scope": "cumulative engine lifetime, including warmup and preceding requests",
                "teacher_forced": teacher is not None, "quality_admission": "unqualified"}}
