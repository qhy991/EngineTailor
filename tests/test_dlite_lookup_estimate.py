import unittest

from probe.dlite_lookup_estimate import propose, replay


class LookupReplay(unittest.TestCase):
    def test_answer_copied_from_prompt_accepts_full_blocks(self):
        span = list(range(100, 116))
        r = replay([1, 2, 3] + span, span, k=7, nmin=1, nmax=4)
        self.assertEqual(r["tokens"], 16)
        self.assertLessEqual(r["rounds"], 4)

    def test_answer_with_no_overlap_emits_one_token_per_round(self):
        r = replay([1, 2, 3, 4], [50, 51, 52, 53, 54], k=7, nmin=2, nmax=4)
        self.assertEqual((r["tokens"], r["rounds"], r["rows"]), (5, 5, 5))

    def test_last_round_does_not_count_past_the_answer(self):
        r = replay([9, 10, 11, 12, 9, 10], [11, 12], k=7, nmin=1, nmax=4)
        self.assertEqual((r["tokens"], r["rounds"]), (2, 1))

    def test_proposal_never_reads_the_unseen_answer(self):
        self.assertEqual(propose([5, 6, 7], k=7, nmin=1, nmax=4), [])


if __name__ == "__main__":
    unittest.main()
