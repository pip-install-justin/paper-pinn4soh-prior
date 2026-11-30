"""Analysis of the dropout runs, written before they ran. Exploratory: 2,000 resamples, no correction, every planned
contrast reported whichever way it points. Cells are scored as in followup/analyze_followup.py; the published-dropout
partners come from the saved per-cell files of followup_v1 and eq8_v1 (same draws, seeds and CPU model).

Usage: python analyze_dropout.py [dropout_v1]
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
TAG = sys.argv[1] if len(sys.argv) > 1 else "dropout_v1"
sys.argv = sys.argv[:1]
_spec = importlib.util.spec_from_file_location("analyze_eq8", os.path.join(RED, "eq8", "analyze_eq8.py"))
a8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a8)  # also loads analyze_followup as a8.af
af, a2 = a8.af, a8.a2
ROOT = os.path.join(HERE, TAG)
OUT = os.path.join(ROOT, "outputs")
FOLLOW = os.path.join(RED, "followup", "followup_v1")
EQ8 = os.path.join(RED, "eq8", "eq8_v1")
MODES = ("off", "shared")
PUBLISHED = ("none", "none_si", "both", "both_si", "eq8", "eq8_si", "smooth_si")


def collect():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    first = np.load(os.path.join(ROOT, "runs", recs[0]["id"], "pred.npz"))
    parts = {t: a2.parts_of(first, t) for t in af.TARGETS}
    rows, repro = [], []
    for r in recs:
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        if r["mask"] == "indep":
            old = np.load(os.path.join(FOLLOW, "runs", r["id"][: -len("_indep")], "pred.npz"))
            shared = [k for k in preds.files if k in old.files and preds[k].dtype.kind == "f"]
            same = [k for k in shared if preds[k].shape == old[k].shape]
            repro.append(dict(id=r["id"], keys=len(shared), shape_mismatches=len(shared) - len(same),
                              max_abs_diff=max((af.max_diff(preds[k], old[k]) for k in same), default=None)))
            continue
        base = dict(source=r["source"], draw=r["draw"], seed=r["seed"])
        for t in af.TARGETS:
            for c, i, cy, y in parts[t]:
                rows.append(dict(base, target=t, cell=c, variant=f"{r['variant']}:{r['mask']}",
                                 **a2.cell_metrics(preds[f"{t}__clip"][i], y, cy)))
    cells = pd.DataFrame(rows)
    for m in MODES:  # matched partner at the supplement's batch size, under one name, as in analyze_followup
        part = pd.concat([cells[(cells.source == s) & (cells.variant == f"{p}:{m}")] for s, p in af.PARTNER.items()])
        cells = pd.concat([cells, part.assign(variant=f"none_si:{m}")], ignore_index=True)
    return cells, recs, repro


def contrasts(cells, groups):
    out = []
    c = lambda *a, **k: out.append(af.contrast(cells, groups, *a, **k))
    where = [(af.SEEN, "rmse_from100", True), (af.SEEN, "rmse", True), (af.TJU, "rmse_from100", False),
             (af.TJU, "rmse", False), (("SDU",), "rmse", False), (("MICH",), "rmse", False)]
    for m in MODES:
        for targets, col, own in where:
            c(f"D1 code's form, code's weights, dropout {m}", f"both:{m}", f"none:{m}", targets, col, own=own)
            c(f"D2 code's form, supplement's weights, dropout {m}", f"both_si:{m}", f"none_si:{m}", targets, col, own=own)
            c(f"D3 Eq. 8, code's weights, dropout {m}", f"eq8:{m}", f"none:{m}", targets, col, own=own)
            c(f"D4 Eq. 8, supplement's weights, dropout {m}", f"eq8_si:{m}", f"none_si:{m}", targets, col, own=own)
            c(f"D5 generic penalty, supplement's weights, dropout {m}", f"smooth_si:{m}", f"none_si:{m}", targets, col, own=own)
            c(f"D6 code's form against generic penalty, supplement's weights, dropout {m}", f"both_si:{m}", f"smooth_si:{m}",
              targets, col, own=own)
            for v in PUBLISHED:
                c(f"D7 {v}, dropout {m} against published dropout", f"{v}:{m}", v, targets, col, own=own)
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    new, recs, repro = collect()
    groups, _ = af.names_groups()
    new["group"] = [groups[(t, c)] for t, c in zip(new.target, new.cell)]
    old = pd.concat([pd.read_csv(os.path.join(FOLLOW, "outputs", "cells.csv.gz"), low_memory=False),
                     pd.read_csv(os.path.join(EQ8, "outputs", "cells.csv.gz"), low_memory=False)], ignore_index=True)
    cells = pd.concat([new, old[old.variant.isin(PUBLISHED)]], ignore_index=True)
    new.to_csv(os.path.join(OUT, "cells.csv.gz"), index=False)
    own = cells[cells.target.isin(af.SEEN) & (cells.target == cells.source)].assign(target="own test cells")
    table = pd.concat([cells[~cells.target.isin(af.SEEN)], own])
    for col in ("rmse", "rmse_from100"):
        table.pivot_table(index="variant", columns="target", values=col).round(4).to_csv(os.path.join(OUT, f"means_{col}.csv"))
    runs = [r for r in recs if r["mask"] != "indep"]
    nets = pd.DataFrame([dict(variant=f"{r['variant']}:{r['mask']}", source=r["source"], best_valid=r["best_valid"],
                              epochs_run=len(np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))["valid_history"]))
                         for r in runs])
    nets.groupby(["variant", "source"]).agg(["median", "min", "max"]).round(6).to_csv(os.path.join(OUT, "training.csv"))
    t = contrasts(cells, groups)
    t.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    sh = pd.concat([a8.shape([(ROOT, [r for r in runs if r["mask"] == m])]).assign(mask=m) for m in MODES])
    sh["variant"] = sh.variant + ":" + sh["mask"]
    sh = sh.drop(columns="mask")
    sh.to_csv(os.path.join(OUT, "shape_runs.csv"), index=False)
    sh.groupby(["variant", "target"])[["pred_range", "rise_share", "rmse_first100"]].mean().round(4).to_csv(os.path.join(OUT, "shape.csv"))
    sh.groupby(["variant", "source"])[["share_data", "share_pde", "share_pair"]].median().round(4).to_csv(os.path.join(OUT, "loss_shares.csv"))
    summary = dict(runs=len(recs), cpu_secs=round(sum(r["secs"] for r in recs)), repro=repro)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1))
    print(pd.read_csv(os.path.join(OUT, "loss_shares.csv")).to_string())
    print(pd.read_csv(os.path.join(OUT, "shape.csv")).to_string())
    keep = t.label.str.match(r"D[1-6]")
    print(t.loc[keep, ["label", "targets", "metric", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST"]].round(4).to_string())
    print(pd.read_csv(os.path.join(OUT, "means_rmse_from100.csv"), index_col=0).to_string())


if __name__ == "__main__":
    main()
