"""Both layers of the owner-amended MiniCPM5 agent gate, and what each can see.

The amendment splits one verdict into two with independent vetoes, so the tests
that matter are the ones pinning which layer catches which failure. The arm
numbers are probe-4's measurements and the text is probe-7's; neither is
invented for a test.
"""
import copy
import math
import unittest

from enginetailor.models.minicpm.contract import canonical_hash, validate_corpus_data
from enginetailor.models.minicpm.gate import (BASELINE_AGREEMENT, STABILITY_SLACK,
                                              score)
from enginetailor.models.minicpm.gate_semantic_agent import unreadable

# Per-case output lengths of the frozen corpus, from
# targets/minicpm5-2b-m4-bf16-agent-v1/reference/oracle.json. 171 Chinese
# tokens and 262 English over 16 cases.
CORPUS = [("tool-zh-search", "zh", 25), ("tool-en-read", "en", 21),
          ("tool-zh-json", "zh", 19), ("tool-en-route", "en", 26),
          ("code-zh-fix", "zh", 26), ("code-en-fix", "en", 44),
          ("code-zh-review", "zh", 20), ("code-en-test", "en", 45),
          ("retrieve-en-exception", "en", 42), ("retrieve-zh-exception", "zh", 33),
          ("retrieve-en-summary", "en", 41), ("retrieve-zh-table", "zh", 7),
          ("history-zh-plan", "zh", 36), ("history-zh-correction", "zh", 5),
          ("history-en-plan", "en", 38), ("history-en-correction", "en", 5)]


def arm(zh_matched, en_matched):
    """probe-4's three arms as teacher-forced predictions on this corpus'
    population shape: 171 Chinese tokens over 8 cases, 262 English over 8."""
    cases, predictions = [], {}
    for lang, total, matched in (("zh", 171, zh_matched), ("en", 262, en_matched)):
        cases.append({"id": lang, "language": lang, "token_ids": [1] * total})
        predictions[lang] = [1] * matched + [2] * (total - matched)
    return cases, predictions


class StabilityLayerTests(unittest.TestCase):
    def corpus(self):
        """The real corpus shape, with baseline's measured mismatches: 3
        Chinese tokens in `code-zh-review`, 0 English."""
        cases = [{"id": cid, "language": lang, "token_ids": [1] * n}
                 for cid, lang, n in CORPUS]
        predictions = {c["id"]: [1] * len(c["token_ids"]) for c in cases}
        predictions["code-zh-review"] = [2] * 3 + [1] * 17
        return cases, predictions

    def test_floor_tracks_the_measured_baseline_not_a_round_number(self):
        floor = lambda pop, total: math.ceil(
            (BASELINE_AGREEMENT[pop] - STABILITY_SLACK) * total)
        # The absolute 98% floor put Chinese at 168 of 171 against a baseline
        # that scores exactly 168: margin zero, so only a trajectory-identical
        # candidate could pass. Anchoring restores a margin.
        self.assertEqual(math.ceil(0.98 * 171), 168)
        self.assertLess(floor("zh", 171), 168)
        # English baseline is perfect, so anchoring makes that population
        # stricter, not looser. The amendment is not a blanket relaxation.
        self.assertGreater(floor("en", 262), math.ceil(0.98 * 262))

    def test_measured_arms_land_where_probe_4_measured_them(self):
        for zh, en, expected in ((168, 262, True), (170, 261, True), (166, 261, True)):
            cases, predictions = arm(zh, en)
            self.assertIs(score(cases, predictions)["passed"], expected)

    def test_int8_all_clears_stability_so_semantics_is_the_only_veto(self):
        """The load-bearing fact about this amendment.

        probe-4's `int8_all` fails the old absolute floor 427/433 and clears
        the anchored one. probe-7 then measured its real ANE output as
        non-language on both long cells. So the stability layer does NOT stop
        this candidate and was never going to for the right reason -- under
        teacher forcing every step is handed the correct token back. Admission
        control for it lives entirely in the correctness layer.
        """
        cases, predictions = arm(166, 261)
        result = score(cases, predictions)
        self.assertTrue(result["passed"])
        self.assertEqual(result["layer"], "stability")

    def test_destroying_any_single_corpus_case_fails_the_floors(self):
        """Why no per-case floor was added, computed on the real token counts.

        A per-case rule guards against one case collapsing while the aggregate
        absorbs it. Over this corpus no case can: destroying any one of the 16
        breaches a floor. Worth stating precisely, because the overall floor
        alone would NOT do it -- the two 5-token cases leave 425 of 433, above
        the 424 overall floor -- and the per-language floor is what catches
        them. That is the reason both populations are scored separately.

        If the corpus grows a case short enough to hide from the language
        floors, this test is what breaks, and then a per-case floor earns its
        place.
        """
        cases, baseline = self.corpus()
        self.assertEqual(sum(len(c["token_ids"]) for c in cases), 433)
        self.assertTrue(score(cases, baseline)["passed"])
        caught_by_language_only = []
        for cid, _, n in CORPUS:
            wrecked = dict(baseline)
            wrecked[cid] = [2] * n
            result = score(cases, wrecked)
            self.assertFalse(result["passed"],
                             f"destroying {cid} ({n} tokens) must fail a floor")
            if result["matched"] >= math.ceil(
                    (BASELINE_AGREEMENT["overall"] - STABILITY_SLACK) * 433):
                caught_by_language_only.append(cid)
        self.assertEqual(sorted(caught_by_language_only),
                         ["history-en-correction", "history-zh-correction"])

    def test_the_old_absolute_floor_admitted_a_destroyed_case(self):
        """Where this amendment is strictly stronger, not looser.

        `history-en-correction` is 5 English tokens. Destroying it leaves
        257/262 English -- exactly `ceil(0.98 x 262)`, so the old round number
        admitted a case with nothing left of it. English baseline is perfect,
        so anchoring raises that floor to 259 and rejects it.
        """
        self.assertEqual(math.ceil(0.98 * 262), 262 - 5)
        cases, baseline = self.corpus()
        wrecked = dict(baseline)
        wrecked["history-en-correction"] = [2] * 5
        result = score(cases, wrecked)
        self.assertEqual(result["languages"]["en"]["matched"], 257)
        self.assertFalse(result["passed"])

    def test_a_reworded_case_still_passes(self):
        """The failure the old absolute floor produced, and the reason for the
        amendment: one case rephrased within its meaning must not fail."""
        cases, predictions = self.corpus()
        # Two further Chinese tokens moved, on top of baseline's own three:
        # fatal under the old zero-margin Chinese floor of 168.
        predictions["retrieve-zh-exception"] = [2] * 2 + [1] * 31
        result = score(cases, predictions)
        self.assertEqual(result["languages"]["zh"]["matched"], 166)
        # The old absolute floor of 168 rejected this; the anchored 166 admits it.
        self.assertGreater(math.ceil(0.98 * 171), 166)
        self.assertTrue(result["passed"])

    def test_corrupt_control_and_malformed_predictions_still_rejected(self):
        cases, _ = arm(168, 262)
        self.assertFalse(score(cases, {"zh": [9] * 171, "en": [9] * 262})["passed"])
        with self.assertRaises(ValueError):
            score(cases, {"zh": [1] * 171})
        with self.assertRaises(ValueError):
            score(cases, {"zh": [1] * 170, "en": [1] * 262})


class CorrectnessLayerTests(unittest.TestCase):
    """Verbatim answers from runs/minicpm5-wf-probe-7/evidence/semantics.json."""

    GOOD_EN = ('{\n  "exception_id": "R19A",\n  "owner": "Mira",\n'
               '  "retention": "30 days",\n'
               '  "unblock_condition": "checksum validation passes"\n}<|im_end|>')
    GOOD_ZH = ("唯一的阻塞项由 owner Mira 负责，在恢复快照并通过校验和验证后可继续。"
               "目前由于该异常未解除，无法进行文档分区的重建。<|im_end|>")
    GOOD_TABLE = '["B=检查缓存，负责人陈","C=修复路径，负责人周"]<|im_end|>'
    COLLAPSED_ZH = ('ractable minimum.find玺否� Heller unlруг‑EC�per'
                    '着自己找-punn Societyathersdisonone\nonly support- -4asaounds'
                    'oundsizeě +� Object_desc.about�-dry\'t.make '
                    'log_dataounds.Pore泽‮PTAME‮.index')
    COLLAPSED_EN = '30)040p"asspress(vP"", ( only</s>'

    def test_correct_answers_are_not_rejected(self):
        for text in (self.GOOD_EN, self.GOOD_ZH, self.GOOD_TABLE):
            self.assertEqual(unreadable(text), [])

    def test_mojibake_collapse_is_rejected_with_its_reasons(self):
        reasons = unreadable(self.COLLAPSED_ZH)
        self.assertTrue(any("replacement" in r for r in reasons))
        self.assertTrue(any("bidi" in r for r in reasons))

    def test_the_english_collapse_is_not_mechanically_detectable(self):
        """Stated as a test so it cannot quietly stop being true.

        probe-7's English collapse is fluent-looking garbage with clean
        character classes, so `unreadable` passes it. The reviewer catches it
        under the protocol's own policy, which requires a per-case verdict with
        quoted excerpts. A character-class check is not a semantic judge and
        this pins the boundary rather than papering over it.
        """
        self.assertEqual(unreadable(self.COLLAPSED_EN), [])

    def test_letter_share_would_have_rejected_good_answers_first(self):
        """Why the share heuristic was removed instead of tuned.

        Measured on probe-7's receipts: the English collapse scores higher on
        letters-or-digits than the correct JSON answer it replaced, and a
        correct Chinese table answer scores lower than both. Any floor that
        rejects the collapse rejects at least one correct answer first.
        """
        share = lambda t: sum(c.isalnum() for c in t.strip()) / len(t.strip())
        self.assertGreater(share(self.COLLAPSED_EN), share(self.GOOD_EN))
        self.assertLess(share(self.GOOD_TABLE), share(self.COLLAPSED_EN))


class FrozenCorpusTests(unittest.TestCase):
    def setUp(self):
        case = {"id": "one", "language": "zh", "category": "coding", "prompt_token_ids": [9]}
        answer = {"token_ids": [7, 1], "text": "原始回答", "finish_reason": "eos"}
        self.inputs = {"generation": {"max_new_tokens": 256}, "eos_token_ids": [1], "cases": [case]}
        self.corpus = {"schema_version": 1, "suite_sha256": "suite", "snapshot": {"manifest_sha256": "weights"},
                       **self.inputs, "cases": [{**case, **answer, "output_sha256": canonical_hash(answer)}]}

    def validate(self, corpus):
        return validate_corpus_data(corpus, {}, suite_sha256="suite", inputs=self.inputs,
                                    snapshot_manifest_sha256="weights")

    def test_valid_frozen_corpus(self):
        self.validate(self.corpus)

    def test_corrupt_output_and_missing_case_rejected(self):
        corrupt = copy.deepcopy(self.corpus)
        corrupt["cases"][0]["text"] = "changed"
        with self.assertRaises(ValueError):
            self.validate(corrupt)
        missing = copy.deepcopy(self.corpus)
        missing["cases"] = []
        with self.assertRaises(ValueError):
            self.validate(missing)

    def test_changed_prompt_or_checkpoint_rejected(self):
        for field in ("prompt_token_ids", "category"):
            corrupt = copy.deepcopy(self.corpus)
            corrupt["cases"][0][field] = "wrong"
            with self.assertRaises(ValueError):
                self.validate(corrupt)
        self.corpus["snapshot"]["manifest_sha256"] = "different"
        with self.assertRaises(ValueError):
            self.validate(self.corpus)


if __name__ == "__main__":
    unittest.main()
