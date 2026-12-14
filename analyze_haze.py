"""Recompute SOTS-Outdoor quadrants and RGB bias contributions from paired scores."""
import csv
import argparse
from collections import Counter
from statistics import mean
from pathlib import Path
from math import isclose, isfinite


def summarize(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct image IDs and at least one row")
    counts = Counter()
    errors = []
    for r in rows:
        def diff(field):
            value = float(r["B_" + field]) - float(r["A_" + field])
            if not isfinite(value):
                raise ValueError(r["sample_id"])
            return value
        signs = "".join("+" if v > 0 else "-" if v < 0 else "0"
                        for v in (diff("psnr"), diff("ssim")))
        counts[signs] += 1
        total = diff("mse")
        # dc = mean of the three squared per-channel mean residuals.
        dc = diff("dc")
        spatial = diff("spatial")
        if not isclose(total, dc + spatial, abs_tol=1e-9):
            raise ValueError("MSE decomposition mismatch: " + r["sample_id"])
        errors.append((total, dc, spatial))
    total, dc, spatial = map(mean, zip(*errors))
    share = f"{dc / total:.1%}" if abs(total) > 1e-12 else "undefined"
    print(path.name, len(rows), dict(sorted(counts.items())))
    print(f"B-A: MSE {total:+.8f}, DC {dc:+.8f}, spatial {spatial:+.8f}, DC/net {share}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    for path in parser.parse_args().csv:
        summarize(path)
