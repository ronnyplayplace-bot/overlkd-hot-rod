"""HOT ROD TraceCheck. Compare serial and speculative decoding on local binary exports."""

# Copyright 2026 OVERLKD Studio.
# SPDX-License-Identifier: Apache-2.0
import argparse
import array
import json
import math
import struct
import sys
from contextlib import ExitStack


def exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("truncated record")
    return data


def vector(stream, vocab):
    raw = exact(stream, 4 * vocab)
    values = array.array("f", raw)
    if values.itemsize != 4:
        raise ValueError("32-bit floats required")
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite logit")
    return raw


def compare(serial, candidate, vocab, count):
    """Check all token IDs and exactly the target rows the candidate exports."""
    if not 1 <= vocab <= 2**20 or not 1 <= count <= 2**31 - 1:
        raise ValueError("invalid shape")
    done = windows = 0
    while done < count:
        width, = struct.unpack("<I", exact(candidate, 4))
        if not 1 <= width <= min(256, count - done):
            raise ValueError("invalid accepted width")
        for _ in range(width):
            got = exact(candidate, 4)
            want = exact(serial, 4)
            if int.from_bytes(got, "little") >= vocab or int.from_bytes(want, "little") >= vocab:
                raise ValueError("invalid token")
            done += 1
            if got != want:
                return dict(ok=False, first_difference=done, field="token")
            target = vector(serial, vocab)
        if vector(candidate, vocab) != target:
            return dict(ok=False, first_difference=done, field="window_end_logits")
        windows += 1
    if serial.read(1) or candidate.read(1):
        raise ValueError("trailing data")
    return dict(ok=True, tokens=done, rows=windows, values=windows * vocab,
                coverage="every_position" if windows == done else "window_ends")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", help="reference stream")
    parser.add_argument("candidate", help="candidate stream")
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--count", type=int, required=True, help="generated tokens excluding prompt")
    args = parser.parse_args()
    try:
        with ExitStack() as stack:
            refs, test = [stack.enter_context(open(name, "rb")) for name in (args.serial, args.candidate)]
            result = compare(refs, test, args.vocab, args.count)
    except OSError:
        result = dict(ok=False, error="could not read input")
    except ValueError as exc:
        result = dict(ok=False, error=str(exc))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 2 if "error" in result else 1


if __name__ == "__main__":
    sys.exit(main())
