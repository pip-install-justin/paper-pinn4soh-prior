"""Planned analysis of the SDU runs, fixed before any SDU or MICH label was read.

Reads second_target/<tag>/ and writes <tag>/outputs/. T1 to T4 use the confirmatory hierarchical bootstrap with
10,000 resamples and Holm correction; everything else is secondary, with 2,000 resamples.

Usage: python analyze_second.py [second_v1]
"""
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CONF = os.path.join(os.path.dirname(HERE), "confirmatory")
sys.path.insert(0, CONF)
import analyze as an
import baselines as bl
import design as dn
from design import sd

ROOT = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "second_v1")
OUT = os.path.join(ROOT, "outputs")
NEW = ("SDU", "MICH")
TJU = ("TJU_1", "TJU_2", "TJU_3")
TARGETS = NEW + tuple(f"{t}_noslope" for t in NEW) + TJU + tuple(f"{t}_eq7" for t in TJU)
KEYS = an.KEYS
PLANNED = [("T1 both vs none, zero-label", "both", "none"),
           ("T2 fine-tuned PINN4SOH vs fine-tuned without prior", "ft:both:prior", "ft:none:noprior"),
           ("T3 both vs weight decay 1e-6, zero-label", "both", "weight_decay_1e-06"),
           ("T4 both vs baseline chosen on source validation", "both", "chosen")]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def cell_metrics(p, y, c):
    k = c >= dn.SCORE_FROM
    return dict(rows=len(y), rmse=rmse(p, y), rmse_from100=rmse(p[k], y[k]) if k.any() else np.nan,
                bias=float((p - y).mean()))


def parts_of(preds, t):
    cell, cycle, y = preds[f"{t}__cell"], preds[f"{t}__cycle"], preds[f"{t}__y"]
    return [(int(c), cell == c, cycle[cell == c], y[cell == c]) for c in np.unique(cell)]


def groups_of():
    stage = "features" if os.environ.get("SECOND_STAND_IN") == "1" else "labels"
    cells = pd.read_csv(os.path.join(HERE, "data", f"cells_{stage}.csv"))
    out, names = {}, {}
    for t in NEW:
        c = cells[cells.target == t].sort_values("cell").reset_index(drop=True)
        for i, row in c.iterrows():
            for suffix in ("", "_noslope"):
                out[(t + suffix, i)] = row.group
                names[(t + suffix, i)] = row.cell
    for root, suffix in ((dn.TJU_ROOT, ""), (os.path.join(HERE, "data", "TJU_eq7"), "_eq7")):
        for name, entries in dn.targets(tju_root=root).items():
            if name.startswith("TJU"):
                for i, (rel, _) in enumerate(entries):
                    out[(name + suffix, i)] = dn.cell_group(name, rel)
                    names[(name + suffix, i)] = os.path.basename(rel)
    return out, names


def collect():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    rows, repro = [], []
    first = np.load(os.path.join(ROOT, "runs", recs[0]["id"], "pred.npz"))
    parts = {t: parts_of(first, t) for t in TARGETS}
    _, names = groups_of()
    for r in recs:
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        base = dict(source=r["source"], draw=r["draw"], seed=r["seed"])
        if r["variant"] in dn.MAIN:
            old = np.load(os.path.join(CONF, "confirmatory_v1", "runs", f"{r['source']}_d{r['draw']}_s{r['seed']}_source_range_{r['variant']}", "pred.npz"))
            repro.append(max(float(np.max(np.abs(preds[f"{t}__clip"] - old[f"{t}__clip"]))) for t in TJU))
        for t in TARGETS:
            for c, i, cy, y in parts[t]:
                rows.append(dict(base, target=t, cell=c, variant=r["variant"], **cell_metrics(preds[f"{t}__clip"][i], y, cy)))
        for t in NEW:
            keys = [k for k in preds.files if k.startswith(f"ft__{t}__")]
            for arm in sorted({k.split("__")[3] for k in keys}):
                acc = {}
                for k in (k for k in keys if k.split("__")[3] == arm):
                    lab = k.split("__")[2]
                    for c, i, cy, y in parts[t]:
                        if names[(t, c)] != lab:
                            acc.setdefault(c, []).append(cell_metrics(preds[k][i], y, cy))
                for c, ms in acc.items():
                    avg = {f: float(np.nanmean([m[f] for m in ms])) for f in ("rmse", "rmse_from100", "bias")}
                    rows.append(dict(base, target=t, cell=c, variant=f"ft:{r['variant']}:{arm}", labelled_cells=len(ms), **avg))
    return pd.DataFrame(rows), recs, repro, parts


def baseline_rows(cells, parts):
    """The source-fitted curve chosen on source validation rows (as in confirmatory analyze.py), scored on every row."""
    rows = []
    seeds = cells.groupby(["source", "draw"]).seed.unique().to_dict()
    for (s, d), ss in seeds.items():
        c, y = sd.stored_rows(dn.draw_cells(s, d), s)
        hold = np.random.default_rng(420).random(len(c)) < 0.2
        scores = {n: rmse(fit(c[~hold], y[~hold])(c[hold]), y[hold]) for n, fit in bl.FITS.items()}
        chosen = min(scores, key=scores.get)
        f = bl.FITS[chosen](c, y)
        for t in TARGETS:
            for k, i, cy, yy in parts[t]:
                m = cell_metrics(f(cy), yy, cy)
                rows += [dict(source=s, draw=d, seed=se, target=t, cell=k, variant="chosen", chosen_name=chosen, **m) for se in ss]
    return pd.DataFrame(rows)


def contrast(cells, groups, a, b, target, col="rmse", n=an.BOOT_SECONDARY, label=""):
    t = cells[cells.target == target]
    get = lambda v: t[t.variant == v].set_index(KEYS)[col]
    d = (get(a) - get(b)).dropna()
    r = an.hierarchical(d, groups, n)
    out = dict(label=label, target=target, contrast=f"{a} - {b}", metric=col, agrees=an.agrees(r), **r)
    for m in an.MARGINS:
        out[f"verdict_{m}"] = an.verdict(r, m)
    return out


def planned(cells, groups):
    rows = [contrast(cells, groups, a, b, "SDU", n=an.BOOT, label=name) for name, a, b in PLANNED]
    t = pd.DataFrame(rows)
    # Each p-value counts only in the predicted direction (a negative estimate), otherwise it is 1.
    directed = np.where(t.estimate < 0, t.p, 1.0)
    t["holm_p"] = an.holm(directed)
    t["verdict"] = t[f"verdict_{an.MARGIN}"]
    t["final"] = ["not supported" if not (h < an.ALPHA and v == "supported") else ("supported" if g else "source-dependent")
                  for h, v, g in zip(t.holm_p, t.verdict, t.agrees)]
    return t


def secondary(cells, groups):
    c = lambda a, b, t, label, col="rmse": contrast(cells, groups, a, b, t, col, label=label)
    out = []
    for name, a, b in PLANNED:
        out.append(c(a, b, "MICH", name + " (MICH)"))
        out.append(c(a, b, "SDU", name + ", scored from row 100", "rmse_from100"))
    for t in NEW:
        out += [c("ft:both:prior", "ft:both:noprior", t, "F2 prior on vs off during fine-tuning, both-pretrained"),
                c("ft:both:prior", "ft:none:prior", t, "F3 learned vs random frozen dynamics"),
                c("both", "rf", t, "both vs random forest"), c("both", "ridge", t, "both vs ridge"),
                c("ft:both:prior", "both", t, "fine-tuned vs zero-label, both"),
                c("ft:none:noprior", "none", t, "fine-tuned vs zero-label, none")]
        for name, a, b in (PLANNED[0], PLANNED[2], PLANNED[3]):
            out.append(c(a, b, f"{t}_noslope", name + ", slopes neutralised"))
    for t in TJU:
        out += [c("both", "none", f"{t}_eq7", "TJU both vs none with Eq. 7 slopes"),
                c("both", "none", t, "TJU both vs none with file slopes (this run)")]
    return pd.DataFrame(out)


def failure_rates(cells):
    """Share of runs whose mean RMSE on a target is over twice the chosen baseline's."""
    m = cells.groupby(["target", "variant", "source", "draw", "seed"]).rmse.mean().reset_index()
    base = m[m.variant == "chosen"].set_index(["target", "source", "draw", "seed"]).rmse
    m = m.join(base.rename("chosen_rmse"), on=["target", "source", "draw", "seed"])
    m["failed"] = m.rmse > 2 * m.chosen_rmse
    return m.groupby(["target", "variant"]).failed.mean().unstack(0)


def main():
    os.makedirs(OUT, exist_ok=True)
    cells, recs, repro, parts = collect()
    cells = pd.concat([cells, baseline_rows(cells, parts)], ignore_index=True)
    groups, _ = groups_of()
    cells["group"] = [groups[(t, c)] for t, c in zip(cells.target, cells.cell)]
    cells.to_csv(os.path.join(OUT, "cells.csv.gz"), index=False)
    means = cells.pivot_table(index="variant", columns="target", values="rmse", aggfunc="mean")
    means.round(4).to_csv(os.path.join(OUT, "means.csv"))
    by_source = cells[cells.target.isin(NEW)].pivot_table(index="variant", columns=["target", "source"], values="rmse")
    by_source.round(4).to_csv(os.path.join(OUT, "means_by_source.csv"))
    by_group = cells[cells.target == "SDU"].pivot_table(index="group", columns="variant", values="rmse")
    by_group.round(4).to_csv(os.path.join(OUT, "sdu_by_protocol.csv"))
    fr = failure_rates(cells)
    fr.round(3).to_csv(os.path.join(OUT, "failure_rates.csv"))
    p = planned(cells, groups)
    p.to_csv(os.path.join(OUT, "planned.csv"), index=False)
    s = secondary(cells, groups)
    s.to_csv(os.path.join(OUT, "secondary.csv"), index=False)
    ft_rec = [v for r in recs if r.get("ft_info") for v in r["ft_info"].values()]
    summary = dict(runs=len(recs), repro_runs=len(repro), repro_max_abs_diff=max(repro) if repro else None, ft_fits=len(ft_rec),
                   ft_epochs_median=float(np.median([x["epochs"] for x in ft_rec])) if ft_rec else None,
                   cpu_secs=round(sum(r["secs"] for r in recs)), planned={r.label: r.final for r in p.itertuples()})
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1))
    cols = ["label", "target", "estimate", "low", "high", "p", "holm_p", "verdict", "agrees", "final", "est_XJTU", "est_MIT", "est_HUST", "median_run", "loo_low", "loo_high"]
    print(p[cols].round(4).to_string())
    print(s[["label", "target", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST", "median_run"]].round(4).to_string())
    print(means.round(4).to_string())
    print(fr.round(3).to_string())


if __name__ == "__main__":
    main()
