"""Summarise the suite's results.jsonl: per case and arm, the pooled mean
against the analog reference, and the figure of merit against collision-only
windows.

    python report.py [results.jsonl]
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path


def pooled(runs):
    """Inverse-variance pooled mean and its standard error, over runs that
    scored."""
    scored = [r for r in runs if r["mean"] > 0 and r["relative_error"] > 0]
    if not scored:
        return 0.0, float("inf")
    w = [1.0 / (r["mean"] * r["relative_error"]) ** 2 for r in scored]
    return sum(wi * r["mean"] for wi, r in zip(w, scored)) / sum(w), 1.0 / math.sqrt(sum(w))


def main() -> None:
    default = Path(os.environ.get("VR_SUITE_OUT", Path(__file__).resolve().parent / "out")) / "results.jsonl"
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["case"], r["arm"]].append(r)
    cases = sorted({c for c, _ in by})
    print("| case | arm | seeds | mean vs reference | bias / sigma | FOM vs collision-only | runs failing checks |")
    print("|---|---|---|---|---|---|---|")
    for case in cases:
        ref_runs = by.get((case, "analog"), [])
        if not ref_runs:
            ref_case = "n_solid_v10" if case.startswith("n_solid") else None
            ref_runs = by.get((ref_case, "analog"), []) if ref_case else []
        ref, ref_err = pooled(ref_runs) if ref_runs else (None, None)
        base = by.get((case, "ww"), [])
        base_fom = sum(r["fom"] for r in base) / len(base) if base else None
        for (c, arm), runs in sorted(by.items()):
            if c != case or arm == "analog":
                continue
            m, e = pooled(runs)
            fom = sum(r["fom"] for r in runs) / len(runs)
            failing = sum(1 for r in runs if "tally_undersampled" in (r.get("findings") or []))
            if ref:
                sigma = math.hypot(e, ref_err)
                vs = f"{m / ref - 1:+.1%}"
                z = f"{(m - ref) / sigma:+.1f}"
            else:
                vs, z = "n/a", "n/a"
            gain = f"{fom / base_fom:.2f}" if base_fom else "n/a"
            print(f"| {case} | {arm} | {len(runs)} | {vs} | {z} | {gain} | {failing}/{len(runs)} |")


if __name__ == "__main__":
    main()
