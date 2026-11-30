"""Analysis of the m4 runs (more seeds for `both` - `none` at the code's weights, zero-label), written before the runs.
Exploratory. Cells are scored and contrasts bootstrapped exactly as in followup/analyze_followup.py (confirmatory
hierarchical bootstrap, 2,000 resamples). Also checks the three repeated follow-up networks. Needs the row-level
predictions (runs/), so it needs a rerun; reanalyze_later_stages.py recomputes the contrasts from outputs/cells.csv.gz.

Usage: python analyze_seeds.py [seeds_v1]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RED = os.path.dirname(HERE)
TAG = sys.argv[1] if len(sys.argv) > 1 else "seeds_v1"
ROOT = os.path.join(HERE, TAG)
OUT = os.path.join(ROOT, "outputs")
FOLLOW = os.path.join(RED, "followup", "followup_v1")
sys.path.insert(0, os.path.join(RED, "followup"))
argv, sys.argv = sys.argv, sys.argv[:1]  # analyze_followup reads an optional tag from argv; use its default
import analyze_followup as af
sys.argv = argv
an, a2, dn = af.an, af.a2, af.dn


def collect():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    first = np.load(os.path.join(ROOT, "runs", recs[0]["id"], "pred.npz"))
    parts = {t: a2.parts_of(first, t) for t in af.TARGETS}
    rows, repro = [], []
    for r in recs:
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        if r.get("repro"):
            old = np.load(os.path.join(FOLLOW, "runs", r["id"], "pred.npz"))
            keys = [k for k in preds.files if k.endswith("__clip") and k in old.files]
            repro.append(dict(id=r["id"], arrays=len(keys), max_diff=max(af.max_diff(preds[k], old[k]) for k in keys)))
            continue
        base = dict(source=r["source"], draw=r["draw"], seed=r["seed"])
        for t in af.TARGETS:
            for c, i, cy, y in parts[t]:
                rows.append(dict(base, target=t, cell=c, variant=r["variant"], **a2.cell_metrics(preds[f"{t}__clip"][i], y, cy)))
    return pd.DataFrame(rows), recs, repro


def contrasts(cells, groups, tag):
    out = []
    for targets, cols, own in ((af.SEEN, ("rmse_from100", "rmse"), True), (af.TJU, ("rmse_from100", "rmse"), False),
                               (("SDU",), ("rmse",), False), (("MICH",), ("rmse",), False)):
        for col in cols:
            r = af.contrast(cells, groups, f"both - none, zero-label, code's weights ({tag})", "both", "none", targets, col, own=own)
            out.append(r)
            for s in dn.SOURCES:
                rs = af.contrast(cells[cells.source == s], groups, f"both - none, {s} source ({tag})", "both", "none", targets, col, own=own)
                out.append(rs)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    cells, recs, repro = collect()
    groups, _ = af.names_groups()
    cells.to_csv(os.path.join(OUT, "cells.csv.gz"), index=False)
    old = pd.read_csv(os.path.join(FOLLOW, "outputs", "cells.csv.gz"))
    old = old[old.variant.isin(["both", "none"])][cells.columns]
    rows = contrasts(cells, groups, "new seeds") + contrasts(pd.concat([cells, old], ignore_index=True), groups, "new and earlier seeds")
    con = pd.DataFrame(rows)
    con.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    summary = dict(runs=len(recs), cpu_secs=round(sum(r["secs"] for r in recs)), repro=repro)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(json.dumps(summary, indent=1))
    cols = ["label", "targets", "metric", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST", "cells", "runs"]
    print(con[[c for c in cols if c in con]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
