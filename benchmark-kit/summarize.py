"""Check and summarize the HOT ROD short-code benchmark CSV."""

# Copyright 2026 OVERLKD Studio.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


ARMS = ("fixed-3", "fixed-4", "adaptive")
ORDER = ("fixed-3", "fixed-4", "adaptive", "adaptive", "fixed-4", "fixed-3")
COLUMNS = (
    "arm",
    "measurement_order",
    "generated_tokens",
    "verification_steps",
    "width4_steps",
    "serial_logit_rows",
    "decode_tps",
)


def read_runs(path):
    groups = {arm: [] for arm in ARMS}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if tuple(rows.fieldnames or ()) != COLUMNS:
            raise ValueError("unexpected CSV columns")
        for order, row in enumerate(rows, start=1):
            if None in row or None in row.values():
                raise ValueError(f"row {order}: incorrect column count")
            arm = row["arm"]
            tokens = int(row["generated_tokens"])
            steps = int(row["verification_steps"])
            width4 = int(row["width4_steps"])
            logit_rows = int(row["serial_logit_rows"])
            rate = Decimal(row["decode_tps"])
            if order > len(ORDER) or arm != ORDER[order - 1] or int(row["measurement_order"]) != order:
                raise ValueError(f"row {order}: unexpected measurement order or arm")
            if tokens != 128 or logit_rows != tokens or not 1 <= steps <= tokens:
                raise ValueError(f"row {order}: invalid counts")
            if not 0 <= width4 <= steps or (arm == "fixed-3" and width4 != 0):
                raise ValueError(f"row {order}: invalid width-four step count")
            if not rate.is_finite() or rate <= 0:
                raise ValueError(f"row {order}: decode rate must be finite and positive")
            groups[arm].append((tokens, rate))
    if any(len(runs) != 2 for runs in groups.values()):
        raise ValueError("expected two complete measurements per arm")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        results = read_runs(args.csv)
    except (OSError, ValueError, InvalidOperation) as error:
        parser.error(str(error))

    pooled = {}
    for arm, runs in results.items():
        tokens = sum(tokens for tokens, _rate in runs)
        seconds = sum(Decimal(tokens) / rate for tokens, rate in runs)
        pooled[arm] = tokens / seconds
        rates = " / ".join(f"{rate:.2f}" for _tokens, rate in runs)
        print(f"{arm:>8}  {rates} tokens/s  (pooled {pooled[arm]:.2f})")
    gain = (pooled["adaptive"] / pooled["fixed-3"] - 1) * 100
    print(f"Adaptive gain vs fixed-3: {gain:.2f}%")


if __name__ == "__main__":
    main()
