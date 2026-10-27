"""Pure Clef request prediction; request authority belongs to the caller."""
from __future__ import annotations

from dataclasses import asdict
from .contract import MAX_INPUT, MODEL, validate_record, validate_probabilities


def predict(model, record):
    import mlx.core as mx
    from .reference import systemone_answer

    validate_record(record)
    enc, logits = model.logits(record, max_length=MAX_INPUT, truncate=False)
    probabilities = {q.question_id: dict(zip(q.option_ids, mx.softmax(lg.astype(mx.float32)).tolist()))
                     for q, lg in zip(enc.questions, logits)}
    validate_probabilities(record, probabilities)
    return {"status": "ok", "encoded": asdict(enc), "logits": [lg.tolist() for lg in logits],
            "probabilities": probabilities,
            "systemone": {"model": record.get("model", MODEL),
                          "answers": {qid: systemone_answer(record["questions"][qid], values) for qid, values in probabilities.items()},
                          "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0}}}

