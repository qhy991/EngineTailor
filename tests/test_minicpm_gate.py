import copy
import unittest

from enginetailor.models.minicpm.contract import canonical_hash, validate_corpus_data
from enginetailor.models.minicpm.gate import score


class TeacherGateTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{"id": "zh", "language": "zh", "token_ids": [3] * 100},
                      {"id": "en", "language": "en", "token_ids": [4] * 900}]

    def test_language_failure_cannot_hide_in_aggregate(self):
        predictions = {"zh": [5] * 3 + [3] * 97, "en": [4] * 900}
        result = score(self.cases, predictions)
        self.assertGreater(result["agreement"], .98)
        self.assertFalse(result["passed"])

    def test_missing_case_and_shortened_trajectory_rejected(self):
        with self.assertRaises(ValueError):
            score(self.cases, {"zh": [3] * 100})
        with self.assertRaises(ValueError):
            score(self.cases, {"zh": [3] * 99, "en": [4] * 900})

    def test_boundary_and_corrupt_control(self):
        self.assertTrue(score(self.cases, {"zh": [5] * 2 + [3] * 98, "en": [4] * 900})["passed"])
        self.assertFalse(score(self.cases, {"zh": [5] * 100, "en": [5] * 900})["passed"])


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
