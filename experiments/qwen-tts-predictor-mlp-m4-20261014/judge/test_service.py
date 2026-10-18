import unittest
from service import budget, validate_source


class ProtocolTests(unittest.TestCase):
    clock = {'hard_end_utc': '2030-01-01T04:00:00Z', 'source_search_cutoff_utc': '2030-01-01T03:00:00Z'}
    def test_deadline(self):
        with self.assertRaises(ValueError): budget(self.clock, [], 'a', 2e9)
    def test_request_cap(self):
        with self.assertRaises(ValueError): budget(self.clock, [{'sha256':'a'}]*12, 'a', 0)
    def test_confirmation_reserve(self):
        with self.assertRaises(ValueError): budget(self.clock, [{'sha256':'a'}]*10, 'b', 0)
        self.assertEqual(budget(self.clock, [{'sha256':'a'}]*10, 'a', 0), 900)
    def test_source_cutoff(self):
        from datetime import datetime
        now = datetime.fromisoformat('2030-01-01T03:30:00+00:00').timestamp()
        with self.assertRaises(ValueError): budget(self.clock, [{'sha256':'a'}], 'b', now)
        self.assertEqual(budget(self.clock, [{'sha256':'a'}], 'a', now), 900)
    def test_remaining_window(self):
        from datetime import datetime
        now = datetime.fromisoformat('2030-01-01T03:59:55+00:00').timestamp()
        self.assertEqual(budget(self.clock, [{'sha256':'a'}], 'a', now), 5)
    def test_source_policy(self):
        for code in ['import os', 'open("x")', 'import mlx.core as mx; mx.load("x")', 'x.__class__', 'mx.eval = f']:
            with self.subTest(code=code), self.assertRaises(ValueError): validate_source(code)
        validate_source('import mlx.core as mx\ndef run(x): return mx.exp(x)')


if __name__ == '__main__': unittest.main()
