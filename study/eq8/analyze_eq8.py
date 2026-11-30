"""Analysis of the Eq. 8 runs, written before they ran. Exploratory: 2,000 resamples, no correction, every planned
contrast reported whichever way it points. Cells are scored as in followup/analyze_followup.py, and the partners come
from that run's saved per-cell file, which was trained with the same draws, seeds and CPU model.

Usage: python analyze_eq8.py [eq8_v1]
"""
import importlib.util
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RED = os.path.dirname(HERE)
TAG = sys.argv[1] if len(sys.argv) > 1 else "eq8_v1"
sys.argv = sys.argv[:1]
for sub in ("confirmatory", "second_target"):
    sys.path.insert(0, os.path.join(RED, sub))
_spec = importlib.util.spec_from_file_location("analyze_followup", os.path.join(RED, "followup", "analyze_followup.py"))
af = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(af)
an, a2 = af.an, af.a2
ROOT = os.path.join(HERE, TAG)
OUT = os.path.join(ROOT, "outputs")
FOLLOW = os.path.join(RED, "followup", "followup_v1")
NEW = ("eq8", "eq8_si", "smooth_si")


def collect():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    first = np.load(os.path.join(ROOT, "runs", recs[0]["id"], "pred.npz"))
    parts = {t: a2.parts_of(first, t) for t in af.TARGETS}
    _, names = af.names_groups()
    rows, repro = [], []
    for r in recs:
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        if r["variant"] not in NEW:
            old = np.load(os.path.join(FOLLOW, "runs", r["id"], "pred.npz"))
            shared = [k for k in preds.files if k in old.files and preds[k].dtype.kind == "f"]
            same = [k for k in shared if preds[k].shape == old[k].shape]
            repro.append(dict(id=r["id"], keys=len(shared), shape_mismatches=len(shared) - len(same),
                              max_abs_diff=max((af.max_diff(preds[k], old[k]) for k in same), default=None)))
            continue
        base = dict(source=r["source"], draw=r["draw"], seed=r["seed"])
        for t in af.TARGETS:
            for c, i, cy, y in parts[t]:
                rows.append(dict(base, target=t, cell=c, variant=r["variant"], **a2.cell_metrics(preds[f"{t}__clip"][i], y, cy)))
        ft = [k.split("__") for k in preds.files if k.startswith("ft__")]
        for t, arm, mode in sorted({(f[1], f[3], f[4]) for f in ft}):
            acc = {}
            for f in (f for f in ft if (f[1], f[3], f[4]) == (t, arm, mode)):
                p = preds["__".join(f)]
                for c, i, cy, y in parts[t]:
                    if names[(t, c)] != f[2]:  # each cell is scored only by fine-tunes not trained on it
                        acc.setdefault(c, []).append(a2.cell_metrics(p[i], y, cy))
            for c, ms in acc.items():
                avg = {m: float(np.nanmean([x[m] for x in ms])) for m in ("rmse", "rmse_from100", "bias")}
                rows.append(dict(base, target=t, cell=c, variant=f"ft:{r['variant']}:{arm}:{mode}", labelled_cells=len(ms), **avg))
    return pd.DataFrame(rows), recs, repro


SI = {"XJTU": (0.7, 20.0), "MIT": (1.0, 50.0), "HUST": (0.5, 80.0)}
WEIGHTS = {"both": lambda s: (0.7, 0.2), "eq8": lambda s: (0.7, 0.2), "both_si": lambda s: SI[s], "eq8_si": lambda s: SI[s],
           "smooth_si": lambda s: (0.0, SI[s][1]), "none": lambda s: (0.0, 0.0), "none_b512": lambda s: (0.0, 0.0)}


def shape(recs_by_root):
    """Per run and target: within-cell predicted range, share of consecutive predictions that rise, error on the first
    100 rows of own test cells, and the weighted share of each loss term at the best epoch."""
    rows = []
    first = None
    for root, recs in recs_by_root:
        for r in recs:
            if r["variant"] not in WEIGHTS:
                continue
            preds = np.load(os.path.join(root, "runs", r["id"], "pred.npz"))
            first = first or {t: a2.parts_of(preds, t) for t in af.TARGETS}
            hist, valid = preds["loss_history"], preds["valid_history"]
            n = min(len(hist), len(valid))
            l1, l2, l3 = (float(x) for x in hist[int(np.argmin(valid[:n]))])
            a, b = WEIGHTS[r["variant"]](r["source"])
            total = l1 + a * l2 + b * l3
            base = dict(variant=r["variant"], source=r["source"], draw=r["draw"], seed=r["seed"],
                        share_data=l1 / total, share_pde=a * l2 / total, share_pair=b * l3 / total)
            for t in af.TARGETS:
                if t in af.SEEN and t != r["source"]:
                    continue
                p = preds[f"{t}__clip"]
                rng, rise, early = [], [], []
                for c, i, cy, y in first[t]:
                    q = p[i]
                    rng.append(float(np.ptp(q)))
                    rise.append(float((np.diff(q) > 0).mean()) if len(q) > 1 else np.nan)
                    k = cy < 100
                    early.append(float(np.sqrt(np.mean((q[k] - y[k]) ** 2))) if k.any() else np.nan)
                rows.append(dict(base, target="own test cells" if t in af.SEEN else t, pred_range=np.nanmean(rng),
                                 rise_share=np.nanmean(rise), rmse_first100=np.nanmean(early)))
    return pd.DataFrame(rows)


def contrasts(cells, groups):
    out = []
    c = lambda *a, **k: out.append(af.contrast(cells, groups, *a, **k))
    for col in ("rmse_from100", "rmse"):
        c("S1 generic penalty at the supplement's weights, within dataset", "smooth_si", "none_si", af.SEEN, col, own=True)
        c("S2 label-signed prior against generic penalty, supplement's weights, within dataset", "both_si", "smooth_si", af.SEEN, col, own=True)
        c("E1 Eq. 8 at the supplement's weights, within dataset", "eq8_si", "none_si", af.SEEN, col, own=True)
        c("E2 Eq. 8 at the code's weights, within dataset", "eq8", "none", af.SEEN, col, own=True)
        c("E3 Eq. 8 against the label-signed form, supplement's weights, within dataset", "eq8_si", "both_si", af.SEEN, col, own=True)
        c("E4 Eq. 8 against the label-signed form, code's weights, within dataset", "eq8", "both", af.SEEN, col, own=True)
    for targets, cols in ((af.TJU, ("rmse_from100", "rmse")), (("SDU",), ("rmse",)), (("MICH",), ("rmse",))):
        for col in cols:
            c("S3 generic penalty at the supplement's weights, zero-label", "smooth_si", "none_si", targets, col)
            c("S4 label-signed prior against generic penalty, supplement's weights, zero-label", "both_si", "smooth_si", targets, col)
            c("E5 Eq. 8 at the supplement's weights, zero-label", "eq8_si", "none_si", targets, col)
            c("E6 Eq. 8 at the code's weights, zero-label", "eq8", "none", targets, col)
            c("E7 Eq. 8 against label-signed, supplement's weights, zero-label", "eq8_si", "both_si", targets, col)
            c("E8 Eq. 8 at the supplement's weights, fine-tuned", "ft:eq8_si:prior:eval", "ft:none_si:noprior:eval", targets, col)
            c("E9 Eq. 8 at the code's weights, fine-tuned", "ft:eq8:prior:eval", "ft:none:noprior:eval", targets, col)
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    new, recs, repro = collect()
    old = pd.read_csv(os.path.join(FOLLOW, "outputs", "cells.csv.gz"), low_memory=False)
    keep = {"none", "none_si", "both", "both_si", "ft:none_si:noprior:eval", "ft:none:noprior:eval"}
    groups, _ = af.names_groups()
    new["group"] = [groups[(t, c)] for t, c in zip(new.target, new.cell)]
    cells = pd.concat([new, old[old.variant.isin(keep)]], ignore_index=True)
    new.to_csv(os.path.join(OUT, "cells.csv.gz"), index=False)
    own = cells[cells.target.isin(af.SEEN) & (cells.target == cells.source)].assign(target="own test cells")
    table = pd.concat([cells[~cells.target.isin(af.SEEN)], own])
    for col in ("rmse", "rmse_from100"):
        table.pivot_table(index="variant", columns="target", values=col).round(4).to_csv(os.path.join(OUT, f"means_{col}.csv"))
    table.pivot_table(index="variant", columns=["target", "source"], values="rmse").round(4).to_csv(os.path.join(OUT, "means_by_source.csv"))
    nets = pd.DataFrame([dict(variant=r["variant"], source=r["source"], best_valid=r["best_valid"], batch=r.get("batch", 256),
                              epochs_run=len(np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))["valid_history"]))
                         for r in recs if r["variant"] in NEW])
    nets.groupby(["variant", "source"]).agg(["median", "min", "max"]).round(6).to_csv(os.path.join(OUT, "training.csv"))
    t = contrasts(cells, groups)
    t.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    old_recs = [json.loads(x) for x in open(os.path.join(FOLLOW, "results.jsonl"))]
    sh = shape([(ROOT, [r for r in recs if r["variant"] in ("eq8", "eq8_si", "smooth_si")]), (FOLLOW, old_recs)])
    sh.to_csv(os.path.join(OUT, "shape_runs.csv"), index=False)
    sh.groupby(["variant", "target"])[["pred_range", "rise_share", "rmse_first100"]].mean().round(4).to_csv(os.path.join(OUT, "shape.csv"))
    sh.groupby(["variant", "source"])[["share_data", "share_pde", "share_pair"]].median().round(4).to_csv(os.path.join(OUT, "loss_shares.csv"))
    print(pd.read_csv(os.path.join(OUT, "shape.csv")).to_string())
    print(pd.read_csv(os.path.join(OUT, "loss_shares.csv")).to_string())
    summary = dict(runs=len(recs), cpu_secs=round(sum(r["secs"] for r in recs)), repro=repro)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1))
    print(t[["label", "targets", "metric", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST", "median_run"]].round(4).to_string())
    print(pd.read_csv(os.path.join(OUT, "means_rmse.csv"), index_col=0).to_string())


if __name__ == "__main__":
    main()
