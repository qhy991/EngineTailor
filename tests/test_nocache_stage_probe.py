"""CPU-only tests for the page-aligned F_NOCACHE reader used by issue #589's probe.

The shim exists because macOS F_NOCACHE bypasses the unified buffer cache only
when the read starts page-aligned (an unaligned 512 MiB read at offset 98 cached
the whole file in the probe's calibration).  MLX's safetensors loader preads each
tensor at its own data offset, so the probe wraps it.  These tests check the two
properties the load test relies on: exact bytes for unaligned requests, and every
underlying pread starting page-aligned.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from probe.nocache_stage_probe import AlignedReader, PAGE


class AlignedReaderTest(unittest.TestCase):
    def setUp(self):
        self.size = PAGE * 2 + 97
        self.data = bytes((i * 37 + 11) % 256 for i in range(self.size))
        handle, self.path = tempfile.mkstemp()
        os.write(handle, self.data)
        os.close(handle)

    def tearDown(self):
        os.unlink(self.path)

    def test_unaligned_reads_match_the_file(self):
        reader = AlignedReader(self.path)
        try:
            for offset, length in ((13, 1000), (PAGE - 5, PAGE + 17), (PAGE * 2 - 10, 50),
                                   (0, self.size)):
                reader.seek(offset)
                buf = bytearray(length)
                self.assertEqual(reader.readinto(buf), length)
                self.assertEqual(bytes(buf), self.data[offset:offset + length])
                self.assertEqual(reader.tell(), offset + length)
        finally:
            reader.close()

    def test_every_pread_starts_page_aligned(self):
        offsets = []

        def fake_preadv(fd, buffers, offset):
            offsets.append(offset)
            buf = buffers[0]
            n = min(len(buf), len(self.data) - offset)
            buf[:n] = self.data[offset:offset + n]
            return n

        reader = AlignedReader(self.path, chunk=PAGE)
        try:
            with mock.patch.object(os, "preadv", side_effect=fake_preadv):
                reader.seek(13)
                buf = bytearray(1234)
                self.assertEqual(reader.readinto(buf), 1234)
                reader.seek(PAGE * 2 - 10)
                buf = bytearray(50)
                self.assertEqual(reader.readinto(buf), 50)
        finally:
            reader.close()
        self.assertTrue(offsets)
        self.assertTrue(all(offset % PAGE == 0 for offset in offsets), offsets)

    def test_close_marks_the_reader_closed(self):
        reader = AlignedReader(self.path)
        self.assertFalse(reader.closed)
        reader.close()
        self.assertTrue(reader.closed)


if __name__ == "__main__":
    unittest.main()


class _FakeMX:
    """Minimal stand-in for mlx.core to test the call-layer patch without MLX."""

    def __init__(self):
        self.load = self.stock
        self.seen = []

    def stock(self, path, *args, **kwargs):
        self.seen.append(path)
        return path


class PatchMXLoadTest(unittest.TestCase):
    def setUp(self):
        handle, self.path = tempfile.mkstemp()
        os.write(handle, b"aligned-reader-bytes")
        os.close(handle)

    def tearDown(self):
        os.unlink(self.path)

    def test_path_argument_is_read_through_the_aligned_reader(self):
        from probe.nocache_reader import patch_mx_load

        mx = _FakeMX()
        original = mx.load
        with patch_mx_load(mx) as shim:
            mx.load(self.path)
            self.assertEqual(shim.calls, 1)
            self.assertIsInstance(mx.seen[-1], AlignedReader)
            self.assertTrue(mx.seen[-1].closed)  # closed once the load returned
        self.assertIs(mx.load, original)

    def test_file_like_argument_is_not_rewrapped(self):
        from probe.nocache_reader import patch_mx_load

        mx = _FakeMX()
        payload = object()
        with patch_mx_load(mx):
            mx.load(payload)
        self.assertIs(mx.seen[-1], payload)
        self.assertEqual(len(mx.seen), 1)

    def test_disabled_patch_leaves_load_untouched(self):
        from probe.nocache_reader import patch_mx_load

        mx = _FakeMX()
        original = mx.load
        with patch_mx_load(mx, enabled=False) as shim:
            mx.load(self.path)
        self.assertIs(mx.load, original)
        self.assertEqual(shim.calls, 0)

    def test_original_load_is_restored_after_an_exception(self):
        from probe.nocache_reader import patch_mx_load

        mx = _FakeMX()
        original = mx.load
        with self.assertRaises(RuntimeError):
            with patch_mx_load(mx):
                raise RuntimeError("inside block")
        self.assertIs(mx.load, original)


class StagedWeightsByteEqualityTest(unittest.TestCase):
    """The shim must reproduce all six pinned files exactly (#591 segment 1).

    The staged weights are 8.68 GiB and absent from CI, so this test is opt-in:
    set `ENGINETAILOR_STAGED_WEIGHTS` to the staged directory after copying the
    two pinned shards and four small files.
    """

    def test_all_six_staged_files_match_contract_hashes(self):
        from pathlib import Path

        from probe.nocache_reader import sha256_aligned
        from probe.nocache_stage_probe import SIX, expected_hashes

        value = os.environ.get("ENGINETAILOR_STAGED_WEIGHTS")
        if not value:
            self.skipTest("set ENGINETAILOR_STAGED_WEIGHTS to run the 8.68 GiB byte check")
        stage = Path(value).expanduser()
        if not stage.is_dir():
            self.skipTest(f"staged weights not present at {stage}")
        expected = expected_hashes()
        self.assertEqual(set(SIX), set(expected))
        for name in SIX:
            path = stage / name
            if not path.is_file():
                self.skipTest(f"{name} missing from {stage}")
            with self.subTest(name=name):
                self.assertEqual(sha256_aligned(path), expected[name])
