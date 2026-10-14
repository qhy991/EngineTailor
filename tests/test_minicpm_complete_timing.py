"""CPU stopping/timing checks; these do not qualify MiniCPM hardware."""
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

path = Path(__file__).resolve().parents[1] / 'campaigns/minicpm5-m4-agent-18h/measure_complete_answers.py'
spec = importlib.util.spec_from_file_location('minicpm_complete_timing', path)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class CompleteTimingTests(unittest.TestCase):
    def collect(self, sequence, limit=256):
        calls = []
        values = iter(sequence)
        class Session:
            def prefill_top1(self, prompt):
                calls.append(('prefill', tuple(prompt)))
                return next(values)
            def decode_top1(self, token):
                calls.append(('decode', token))
                return next(values)
        class Engine:
            def synchronize(self):
                calls.append(('sync',))
            def new_session(self):
                calls.append(('fresh',))
                return Session()
        class Tokenizer:
            def decode(self, tokens, *, skip_special_tokens):
                self.keep = not skip_special_tokens
                return '<function/> <|im_end|>'
        tokenizer = Tokenizer()
        clock = iter([10., 11., 14., 15.])
        row = helper.generate_case(Engine(), tokenizer,
            {'id': 'real-input', 'prompt_token_ids': [1, 2]}, {9}, limit,
            clock=lambda: next(clock))
        self.assertTrue(tokenizer.keep)
        self.assertEqual(calls[0], ('sync',))
        self.assertEqual(calls[-1], ('sync',))
        self.assertEqual(calls.count(('fresh',)), 1)
        self.assertEqual(row['ttft_ms'], 1000.)
        self.assertEqual(row['generation_wall_ms'], 4000.)
        self.assertEqual(row['complete_answer_wall_ms'], 5000.)
        return row, calls

    def test_eos_does_not_decode_after_stop(self):
        row, calls = self.collect([8, 9, 7])
        self.assertEqual(row['token_ids'], [8, 9])
        self.assertEqual(row['finish_reason'], 'eos')
        self.assertEqual(row['decode_ms_per_token'], 3000.)
        self.assertEqual([c for c in calls if c[0] == 'decode'], [('decode', 8)])

    def test_immediate_eos_has_no_decode_rate(self):
        row, calls = self.collect([9, 7])
        self.assertEqual(row['token_ids'], [9])
        self.assertIsNone(row['decode_ms_per_token'])
        self.assertFalse(any(c[0] == 'decode' for c in calls))

    def test_length_stop_does_not_take_an_extra_token(self):
        row, calls = self.collect([7, 8, 6, 9], limit=3)
        self.assertEqual(row['token_ids'], [7, 8, 6])
        self.assertEqual(row['finish_reason'], 'length')
        self.assertEqual(len([c for c in calls if c[0] == 'decode']), 2)

    def test_moving_source_is_rejected(self):
        with mock.patch.object(helper.subprocess, 'check_output',
                               side_effect=['other-commit\n', '']):
            with self.assertRaisesRegex(ValueError, 'clean committed'):
                helper.require_clean(Path('/source'), 'expected-commit')

    def test_dirty_source_is_rejected(self):
        with mock.patch.object(helper.subprocess, 'check_output',
                               side_effect=['expected-commit\n', ' M engine.py\n']):
            with self.assertRaisesRegex(ValueError, 'clean committed'):
                helper.require_clean(Path('/source'), 'expected-commit')


if __name__ == '__main__':
    unittest.main()
