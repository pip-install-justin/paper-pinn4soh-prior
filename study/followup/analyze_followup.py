"""Analysis of the follow-up runs, written before they ran. Exploratory: every planned contrast is reported whichever way
it points, with the confirmatory hierarchical bootstrap at 2,000 resamples and no correction. It decides no planned verdict.

Usage: python analyze_followup.py [followup_v1]
"""
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RED = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RED, "confirmatory"))
sys.path.insert(0, os.path.join(RED, "second_target"))
import analyze as an
import analyze_second as a2
import design as dn

TAG = sys.argv[1] if len(sys.argv) > 1 else "followup_v1"
ROOT = os.path.join(HERE, TAG)
OUT = os.path.join(ROOT, "outputs")
CONF = os.path.join(RED, "confirmatory", "confirmatory_v1", "runs")
SECOND = os.path.join(RED, "second_target", "second_v1", "runs")
SEEN = tuple(dn.SOURCES)
TJU = ("TJU_1", "TJU_2", "TJU_3")
NEW = ("SDU", "MICH")
TARGETS = SEEN + TJU + NEW
# The matched no-prior network for the supplement's weights: same batch size (256 for XJTU, 512 for MIT and HUST).
PARTNER = {"XJTU": "none", "MIT": "none_b512", "HUST": "none_b512"}


def names_groups():
    groups, names = a2.groups_of()
    for name, entries in dn.targets().items():
        for i, (rel, _) in enumerate(entries):
            groups[(name, i)] = dn.cell_group(name, rel)
            names[(name, i)] = os.path.basename(rel)
    return groups, names


def max_diff(a, b):
    return float(np.max(np.abs(a - b)))


def collect():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    first = np.load(os.path.join(ROOT, "runs", recs[0]["id"], "pred.npz"))
    parts = {t: a2.parts_of(first, t) for t in TARGETS}
    _, names = names_groups()
    rows, repro = [], dict(tju_vs_confirmatory=[], new_vs_second=[], ft_train_vs_second=[])
    for r in recs:
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        base = dict(source=r["source"], draw=r["draw"], seed=r["seed"])
        if r["variant"] in dn.MAIN:
            old = np.load(os.path.join(CONF, f"{r['source']}_d{r['draw']}_s{r['seed']}_source_range_{r['variant']}", "pred.npz"))
            repro["tju_vs_confirmatory"].append(max(max_diff(preds[f"{t}__clip"], old[f"{t}__clip"]) for t in TJU))
            sec = os.path.join(SECOND, r["id"], "pred.npz")
            if os.path.exists(sec):
                old = np.load(sec)
                repro["new_vs_second"].append(max(max_diff(preds[f"{t}__clip"], old[f"{t}__clip"]) for t in NEW))
                pairs = [(k, "__".join(k.split("__")[:4])) for k in preds.files if k.startswith("ft__") and k.endswith("__train")]
                repro["ft_train_vs_second"] += [max_diff(preds[k], old[o]) for k, o in pairs if o in old.files]
        for t in TARGETS:
            for c, i, cy, y in parts[t]:
                rows.append(dict(base, target=t, cell=c, variant=r["variant"], **a2.cell_metrics(preds[f"{t}__clip"][i], y, cy)))
        ft = [k.split("__") for k in preds.files if k.startswith("ft__")]
        for t, arm, mode in sorted({(f[1], f[3], f[4]) for f in ft}):
            acc = {}
            for f in (f for f in ft if (f[1], f[3], f[4]) == (t, arm, mode)):
                p = preds["__".join(f)]
                for c, i, cy, y in parts[t]:
                    # Each cell is scored only by fine-tunes not trained on it.
                    if names[(t, c)] != f[2]:
                        acc.setdefault(c, []).append(a2.cell_metrics(p[i], y, cy))
            for c, ms in acc.items():
                avg = {m: float(np.nanmean([x[m] for x in ms])) for m in ("rmse", "rmse_from100", "bias")}
                rows.append(dict(base, target=t, cell=c, variant=f"ft:{r['variant']}:{arm}:{mode}", labelled_cells=len(ms), **avg))
    cells = pd.DataFrame(rows)
    # Matched partners for the supplement's weights, under one name.
    for v, new in (("{}", "none_si"), ("ft:{}:noprior:eval", "ft:none_si:noprior:eval")):
        part = pd.concat([cells[(cells.source == s) & (cells.variant == v.format(p))] for s, p in PARTNER.items()])
        cells = pd.concat([cells, part.assign(variant=new)], ignore_index=True)
    return cells, recs, repro


def contrast(cells, groups, label, a, b, targets, col="rmse", own=False):
    t = cells[cells.target.isin(targets)]
    if own:
        t = t[t.target == t.source]
    get = lambda v: t[t.variant == v].set_index(an.KEYS)[col]
    d = (get(a) - get(b)).dropna()
    if d.empty:
        return dict(label=label, targets="+".join(targets), contrast=f"{a} - {b}", metric=col, cells=0)
    r = an.hierarchical(d, groups, an.BOOT_SECONDARY)
    out = dict(label=label, targets="+".join(targets), contrast=f"{a} - {b}", metric=col, agrees=an.agrees(r), **r)
    for m in an.MARGINS:
        out[f"verdict_{m}"] = an.verdict(r, m)
    return out


def contrasts(cells, groups):
    out = []
    c = lambda *a, **k: out.append(contrast(cells, groups, *a, **k))
    for col in ("rmse_from100", "rmse"):
        c("PC1 positive control at the code's weights", "both", "none", SEEN, col, own=True)
        c("PC2 positive control at the supplement's weights", "both_si", "none_si", SEEN, col, own=True)
        c("PC3 supplement's against code's weights, within dataset", "both_si", "both", SEEN, col, own=True)
    for targets, cols in ((TJU, ("rmse_from100", "rmse")), (("SDU",), ("rmse",)), (("MICH",), ("rmse",))):
        for col in cols:
            c("Z0 code's weights, zero-label (repeats H1 and T1)", "both", "none", targets, col)
            c("Z1 supplement's weights, zero-label", "both_si", "none_si", targets, col)
            c("Z2 supplement's against code's weights, zero-label", "both_si", "both", targets, col)
            c("FT0 fine-tuning as run before (repeats T2 and F1)", "ft:both:prior:train", "ft:none:noprior:train", targets, col)
            c("FT1 fine-tuning with dynamics in eval mode", "ft:both:prior:eval", "ft:none:noprior:eval", targets, col)
            c("FT2 prior on against off in fine-tuning, eval mode", "ft:both:prior:eval", "ft:both:noprior:eval", targets, col)
            c("FT3 eval against train mode, prior arm", "ft:both:prior:eval", "ft:both:prior:train", targets, col)
            c("FT4 learned against random frozen dynamics, eval mode", "ft:both:prior:eval", "ft:none:prior:eval", targets, col)
            c("FT5 supplement's weights, fine-tuned", "ft:both_si:prior:eval", "ft:none_si:noprior:eval", targets, col)
            c("FT6 supplement's weights, prior on against off in fine-tuning", "ft:both_si:prior:eval", "ft:both_si:noprior:eval", targets, col)
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    cells, recs, repro = collect()
    groups, _ = names_groups()
    cells["group"] = [groups[(t, c)] for t, c in zip(cells.target, cells.cell)]
    cells.to_csv(os.path.join(OUT, "cells.csv.gz"), index=False)
    own = cells[cells.target.isin(SEEN) & (cells.target == cells.source)].assign(target="own test cells")
    table = pd.concat([cells[~cells.target.isin(SEEN)], own])
    for col in ("rmse", "rmse_from100"):
        table.pivot_table(index="variant", columns="target", values=col).round(4).to_csv(os.path.join(OUT, f"means_{col}.csv"))
    table.pivot_table(index="variant", columns=["target", "source"], values="rmse").round(4).to_csv(os.path.join(OUT, "means_by_source.csv"))
    # Per run, mean RMSE per target, to show any run that trained badly.
    per_run = table.groupby(["target", "variant", "source", "draw", "seed"]).rmse.mean()
    per_run.groupby(level=["target", "variant"]).describe(percentiles=[0.5, 0.9]).round(4).to_csv(os.path.join(OUT, "per_run_spread.csv"))
    nets = pd.DataFrame([dict(variant=r["variant"], source=r["source"], best_valid=r["best_valid"], batch=r.get("batch", 256),
                              epochs_run=len(np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))["valid_history"])) for r in recs])
    nets.groupby(["variant", "source"]).agg(["median", "min", "max"]).round(6).to_csv(os.path.join(OUT, "training.csv"))
    t = contrasts(cells, groups)
    t.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    ft_rec = [v for r in recs for v in r["ft_info"].values()]
    summary = dict(runs=len(recs), ft_fits=len(ft_rec), cpu_secs=round(sum(r["secs"] for r in recs)),
                   ft_epochs_median=float(np.median([x["epochs"] for x in ft_rec])) if ft_rec else None,
                   **{f"repro_{k}_max": (max(v) if v else None) for k, v in repro.items()},
                   **{f"repro_{k}_n": len(v) for k, v in repro.items()})
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1))
    cols = ["label", "targets", "metric", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST", "median_run", "cells", "runs"]
    print(t[[x for x in cols if x in t.columns]].round(4).to_string())
    print(pd.read_csv(os.path.join(OUT, "means_rmse.csv"), index_col=0).to_string())


if __name__ == "__main__":
    main()
