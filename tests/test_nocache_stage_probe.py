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
