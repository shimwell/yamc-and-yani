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
    """The mean over runs of equal effort, and its standard error: the larger
    of the one from their scatter and the one their own errors give.

    Not inverse-variance weighting: a run that under-samples a heavy tail
    reads low and reports a small variance with it, so weighting by the
    variance would pull the pooled mean down with it. And not the scatter
    alone: runs that all miss the same rare large scores scatter less than
    their own errors say, and a few seeds can look falsely precise.
    """
    means = [r["mean"] for r in runs]
    n = len(means)
    if n == 0:
        return 0.0, float("inf")
    m = sum(means) / n
    reported = math.sqrt(sum((r["mean"] * r["relative_error"]) ** 2 for r in runs)) / n
    if n == 1:
        return m, reported
    scatter = math.sqrt(sum((x - m) ** 2 for x in means) / (n - 1) / n)
    return m, max(scatter, reported)


def main() -> None:
    default = Path(os.environ.get("VR_SUITE_OUT", Path(__file__).resolve().parent / "out")) / "results.jsonl"
    paths = [Path(p) for p in sys.argv[1:]] or [default]
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    # Analog references: the long runs of refs.sh (run.py, seeds above 100).
    refs = defaultdict(list)
    for r in rows:
        if r["arm"] == "analog" and r["seed"] > 100:
            refs[r["case"]].append(r)
    # Timed comparisons: the interleaved, per-CPU-second runs when there are any.
    timed = [r for r in rows if r.get("method") == "interleaved-cpu"] or [
        r for r in rows if not (r["arm"] == "analog" and r["seed"] > 100)
    ]
    by = defaultdict(list)
    for r in timed:
        by[r["case"], r["arm"]].append(r)
    cases = sorted({c for c, _ in by})
    print("| case | arm | seeds | mean vs reference | bias / sigma | FOM vs collision-only | FOM vs analog | runs flagged undersampled |")
    print("|---|---|---|---|---|---|---|---|")
    for case in cases:
        ref_runs = refs.get(case) or (refs.get("n_solid_v10") if case.startswith("n_solid") else None)
        ref, ref_err = pooled(ref_runs) if ref_runs else (None, None)
        def mean_fom(arm):
            runs = by.get((case, arm), [])
            return sum(r["fom"] for r in runs) / len(runs) if runs else None
        base, analog = mean_fom("ww"), mean_fom("analog")
        for (c, arm), runs in sorted(by.items()):
            if c != case:
                continue
            m, e = pooled(runs)
            fom = sum(r["fom"] for r in runs) / len(runs)
            flagged = sum(1 for r in runs if "tally_undersampled" in (r.get("findings") or []))
            if ref:
                vs, z = f"{m / ref - 1:+.1%}", f"{(m - ref) / math.hypot(e, ref_err):+.1f}"
            else:
                vs, z = "n/a", "n/a"
            gain = f"{fom / base:.2f}" if base else "n/a"
            vs_analog = f"{fom / analog:.2f}" if analog else "n/a"
            print(f"| {case} | {arm} | {len(runs)} | {vs} | {z} | {gain} | {vs_analog} | {flagged}/{len(runs)} |")


if __name__ == "__main__":
    main()
