# Copyright 2026 OVERLKD Studio.
# SPDX-License-Identifier: Apache-2.0

import io
import struct
import unittest
from tracecheck import compare


def word(value):
    return struct.pack("<I", value)


def row(a=0., b=1., c=2.):
    return struct.pack("<3f", a, b, c)


R = word(1) + row(1.) + word(2) + row()
W = word(2) + word(1) + word(2) + row()


def check(candidate, ref=R):
    return compare(io.BytesIO(ref), io.BytesIO(candidate), 3, 2)


class TestTrace(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(check(W), dict(ok=True, tokens=2, rows=1, values=3, coverage="window_ends"))
        full = word(1) + R[:16] + word(1) + R[16:]
        self.assertEqual(check(full)["coverage"], "every_position")
        changed = word(1) + row(2.) + R[16:]
        self.assertTrue(check(W, changed)["ok"])
        self.assertEqual(check(full, changed)["first_difference"], 1)

    def test_mismatch(self):
        self.assertEqual(check(W[:4] + word(0) + W[8:])["field"], "token")
        for v in [row(-0.), row(0., 1.00001)]:
            self.assertEqual(check(W[:12] + v)["field"], "window_end_logits")

    def test_shape(self):
        for bad in (W[:-1], W + b"x", word(0), word(3), W[:4] + word(3) + W[8:]):
            with self.assertRaises(ValueError):
                check(bad)
        for ref in (R[:-1], R + b"x", word(4) + R[4:]):
            with self.assertRaises(ValueError):
                check(W, ref)

    def test_invalid_floats(self):
        for value in (float("inf"), float("nan"), -float("inf")):
            with self.assertRaises(ValueError):
                check(W[:12] + row(value))
            with self.assertRaises(ValueError):
                check(W, word(1) + row(value) + R[16:])


if __name__ == "__main__":
    unittest.main()
