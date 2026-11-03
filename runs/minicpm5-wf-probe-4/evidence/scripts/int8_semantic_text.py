#!/usr/bin/env python3
"""Free-running answers under int8 MLP weights, as text, for semantic review.

Three measurements deep now, each one a tighter proxy than the last, and the
user has corrected me twice for reporting the proxy as the answer:

  rel_rmse vs FP64 oracle   one layer's MLP output. A fast filter. Said FAIL.
  gate top-1 agreement      teacher-forced token identity. int8_down PASS,
                            int8_all FAIL. Still counts tokens, not meaning.
  this                      free-running generation, decoded to text, read.

Only the third can say whether the answer is still correct. A reworded answer
with the same facts is a pass that top-1 agreement scores as a failure; a
fluent answer that changed a number is a failure top-1 might score as a pass,
because it only compares against the frozen trajectory position by position.

Generation follows the frozen convention exactly (semantic_compare.greedy_answer:
greedy, max_new_tokens from GENERATION, stop at EOS), so these answers are
comparable to the frozen originals in the oracle corpus. This script produces
the text and the diffs. It does not grade them -- the reading is a separate
step and belongs to a reviewer, not to the script that produced the outputs.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ET_ROOT", ".")).resolve()
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from int8_semantic_gate import apply_int8  # same quantizer, one definition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    ap.add_argument("--arm", required=True,
                    choices=("baseline", "int8_all", "int8_down", "int8_gateup"))
    ap.add_argument("--out", default="/tmp/wf-sem")
    args = ap.parse_args()

    import mlx.core as mx
    from orchestrate import semantic_compare as sc
    from enginetailor.models.minicpm.contract import (REFERENCE_PATH, SUITE_PATH,
                                                      load_tokenizer, read_suite,
                                                      fixed_inputs, validate_corpus)
    from enginetailor.models.minicpm.engine import Engine

    which = {"baseline": (),
             "int8_all": ("gate_proj", "up_proj", "down_proj"),
             "int8_down": ("down_proj",),
             "int8_gateup": ("gate_proj", "up_proj")}[args.arm]

    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, args.snapshot)
    suite = read_suite(SUITE_PATH)
    tok = load_tokenizer(args.snapshot)
    inputs = fixed_inputs(suite, args.snapshot, tokenizer=tok)
    eos = set(inputs["eos_token_ids"])
    frozen = {c["id"]: c for c in corpus["cases"]}

    engine = Engine(args.snapshot, variant="candidate")
    rows = []
    try:
        if which:
            touched = apply_int8(mx, engine.model, which)
            if len(touched) != 42 * len(which):
                raise SystemExit(f"rewrote {len(touched)}, expected {42*len(which)}")
            if max(t["weight_rel_rmse"] for t in touched) < 1e-4:
                raise SystemExit("quantization is a no-op")
        for case in corpus["cases"]:
            t0 = time.perf_counter()
            session = engine.new_session()
            got = sc.greedy_answer(session, case["prompt_token_ids"], eos)
            engine.synchronize()
            del session
            want = frozen[case["id"]]["token_ids"]
            # Common prefix in tokens is the cheap locator for where the two
            # trajectories part; the text is what gets read.
            n = 0
            while n < min(len(got), len(want)) and got[n] == want[n]:
                n += 1
            rows.append({
                "id": case["id"], "language": case["language"],
                "identical": got == want,
                "common_prefix_tokens": n,
                "generated_tokens": len(got), "frozen_tokens": len(want),
                "finish_reason": "eos" if got[-1] in eos else "length",
                "frozen_finish_reason": frozen[case["id"]].get("finish_reason"),
                "text": tok.decode(got),
                "frozen_text": tok.decode(want),
                "divergence_from": tok.decode(got[n:]) if not got == want else "",
                "frozen_from": tok.decode(want[n:]) if not got == want else "",
                "s": round(time.perf_counter() - t0, 1),
            })
            print(json.dumps({"id": case["id"], "identical": rows[-1]["identical"],
                              "prefix": n, "len": len(got), "frozen_len": len(want),
                              "finish": rows[-1]["finish_reason"]}), flush=True)
    finally:
        engine.close()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rep = {"arm": args.arm, "projections": list(which),
           "identical": sum(r["identical"] for r in rows), "cases": len(rows),
           "finish_reason_changed": sum(r["finish_reason"] != r["frozen_finish_reason"]
                                        for r in rows if r["frozen_finish_reason"]),
           "rows": rows}
    (out / f"text-{args.arm}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print("TEXT_JSON " + json.dumps({k: v for k, v in rep.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
