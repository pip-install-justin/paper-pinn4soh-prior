"""Analysis of the exploratory follow-up runs, as fixed before results. Exploratory: decides no planned verdict.

Reads explore_v1/ and, for the confirmatory regulariser strengths and the reproduction check, confirmatory_v1/runs.
Writes explore_v1/outputs/. Contrasts use the confirmatory hierarchical bootstrap with 2,000 resamples, uncorrected.

Usage: python analyze_explore.py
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
import design as dn
import posthoc as ph

ROOT = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "explore_v1")
OUT = os.path.join(ROOT, "outputs")
BATCHES = ph.BATCHES
KEYS = an.KEYS
N = an.BOOT_SECONDARY
OLD_REG = {"weight_decay": "weight_decay_1e-04", "smooth_generic": "smooth_generic_0.2"}
WANG_T4 = (0.0093, 0.0119, 0.0146)  # Wang et al. 2024 Table 4: fine-tuned RMSE on TJU batch 3 from three sources


def groups_of():
    out = {}
    for name, entries in dn.targets().items():
        if name.startswith("TJU"):
            for i, (rel, _) in enumerate(entries):
                out[(name, i)] = dn.cell_group(name, rel)
    return out


def cell_parts(preds, t):
    cell, cycle, y = preds[f"{t}__cell"], preds[f"{t}__cycle"], preds[f"{t}__y"]
    return [(int(c), cell == c, cycle[cell == c], y[cell == c]) for c in np.unique(cell)]


def score(rows, base, label, p, parts, t, scale=None, skip=()):
    for c, i, cy, y in parts:
        if c in skip:
            continue
        m = ph.metrics(p[i], y, cy)
        # Relative labels converted back to capacity over nominal with the cell's first-row ratio, for comparison with abs_nom.
        m["rmse_nomscale"] = m.get("rmse", np.nan) if scale is None else ph.metrics(p[i] * scale[t][c], y * scale[t][c], cy).get("rmse", np.nan)
        rows.append(dict(base, target=t, cell=c, variant=label, **m))


def finetuned(rows, base, preds, parts_by_t):
    """Each cell is scored by the fine-tunes not trained on it, averaged over those labelled cells."""
    keys = [k for k in preds.files if k.startswith("ft__")]
    for t in BATCHES:
        mine = [k for k in keys if k.split("__")[1] == t]
        for kind in sorted({k.split("__")[3] for k in mine}):
            acc = {}
            for k in [k for k in mine if k.split("__")[3] == kind]:
                lab = int(k.split("__")[2])
                for c, i, cy, y in parts_by_t[t]:
                    if c != lab:
                        acc.setdefault(c, []).append(ph.metrics(preds[k][i], y, cy))
            start, arm = kind.split("_", 1)
            label = f"ft:{'scratch' if start == 'scratch' else base['pre']}:{arm}"
            for c, ms in acc.items():
                avg = {f: float(np.nanmean([m.get(f, np.nan) for m in ms])) for f in ("rmse", "offset_100", "early_error", "missed_fall", "bias", "rmse_soh80")}
                rows.append(dict({k: v for k, v in base.items() if k != "pre"}, target=t, cell=c, variant=label, labelled_cells=len(ms), **avg))


def collect():
    recs = [json.loads(x) for x in open(os.path.join(ROOT, "results.jsonl"))]
    rows, losses, repro = [], [], []
    first = np.load(os.path.join(ROOT, "runs", next(r["id"] for r in recs if r["arm"] == "abs_nom"), "pred.npz"))
    ref = {t: cell_parts(first, t) for t in BATCHES}
    scale = {t: {c: float(y[0]) for c, _, _, y in ref[t]} for t in BATCHES}
    for r in recs:
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        parts = {t: cell_parts(preds, t) for t in BATCHES}
        if r["arm"] == "abs_nom" and r["variant"] in dn.MAIN:
            old = np.load(os.path.join(CONF, "confirmatory_v1", "runs", f"{r['source']}_d{r['draw']}_s{r['seed']}_source_range_{r['variant']}", "pred.npz"))
            repro.append(max(float(np.max(np.abs(preds[f"{t}__clip"] - old[f"{t}__clip"]))) for t in BATCHES))
        base = dict(source=r["source"], draw=r["draw"], seed=r["seed"])
        for t in BATCHES:
            score(rows, base, f"{r['arm']}:{r['variant']}", preds[f"{t}__clip"], parts[t], t, scale if r["arm"].endswith("rel") else None)
        if r.get("ft_info"):
            finetuned(rows, dict(base, pre=r["variant"]), preds, parts)
        if "loss_history" in preds.files:
            h, v = preds["loss_history"], preds["valid_history"]
            b = int(np.argmin(v))
            losses.append(dict(base, variant=f"{r['arm']}:{r['variant']}", epochs=len(h), best_epoch=b + 1, best_valid=r["best_valid"],
                               data_best=h[b, 0], pde_best=h[b, 1], pair_best=h[b, 2], data_final=h[-1, 0], pde_final=h[-1, 1], pair_final=h[-1, 2]))
    # The confirmatory strengths of the two generic regularisers, and its random forest, on the same rows and machine type.
    conf = {x["id"]: x for x in map(json.loads, open(os.path.join(CONF, "confirmatory_v1", "results.jsonl")))}
    for s in dn.SOURCES:
        for d in range(dn.DRAWS):
            for k in range(dn.SEEDS_PER_DRAW):
                seed = dn.seed_of(d, k)
                for fam, label in dict(OLD_REG, rf="rf").items():
                    rid = f"{s}_d{d}_s{seed}_source_range_{fam}"
                    preds = np.load(os.path.join(CONF, "confirmatory_v1", "runs", rid, "pred.npz"))
                    base = dict(source=s, draw=d, seed=seed)
                    for t in BATCHES:
                        score(rows, base, f"abs_nom:{label}", preds[f"{t}__clip"], ref[t], t)
                    losses.append(dict(base, variant=f"abs_nom:{label}", best_valid=conf[rid]["best_valid"]))
    return pd.DataFrame(rows), pd.DataFrame(losses), recs, repro


def tuned(cells, losses):
    """Per family and source, the strength with the lowest median source validation MSE."""
    picks = []
    for fam in OLD_REG:
        for s in dn.SOURCES:
            l = losses[(losses.source == s) & losses.variant.str.startswith(f"abs_nom:{fam}")]
            med = l.groupby("variant").best_valid.median()
            picks.append(dict(family=fam, source=s, chosen=med.idxmin(), **{k.split(":")[1]: v for k, v in med.items()}))
    picks = pd.DataFrame(picks)
    add = []
    for p in picks.itertuples():
        x = cells[(cells.variant == p.chosen) & (cells.source == p.source)].copy()
        x["variant"] = f"tuned:{p.family}"
        add.append(x)
    return pd.concat([cells] + add, ignore_index=True), picks


def contrasts(cells, groups):
    tju = cells[cells.cell.notna()]
    scored = tju[tju.rmse.notna()]
    c = lambda a, b, label, col="rmse": ph.contrast(scored, groups, a, b, col, label)
    out = [c("ft:both:prior", "ft:none:noprior", "F1 fine-tuned PINN4SOH vs fine-tuned without prior"),
           c("ft:both:prior", "ft:both:noprior", "F2 prior on vs off during fine-tuning, both-pretrained"),
           c("ft:both:prior", "ft:none:prior", "F3 learned vs random frozen dynamics"),
           c("ft:both:prior", "ft:scratch:prior", "F4 pretrained vs scratch, with prior"),
           c("ft:both:noprior", "ft:scratch:noprior", "F4 pretrained vs scratch, without prior"),
           c("ft:none:noprior", "ft:scratch:noprior", "F4 none-pretrained vs scratch, without prior"),
           c("ft:both:prior", "abs_nom:both", "F5 fine-tuned vs zero-label, both"),
           c("ft:none:noprior", "abs_nom:none", "F5 fine-tuned vs zero-label, none"),
           c("ft:both:prior", "ft:none:noprior", "F1 after 100-row offset", "offset_100")]
    for arm in ("abs_nom", "abs_rel", "norm_nom", "norm_rel"):
        out.append(c(f"{arm}:both", f"{arm}:none", f"N1 both vs none, {arm}"))
        out.append(c(f"{arm}:both", f"{arm}:rf", f"N1 both vs rf, {arm}"))
        out.append(c(f"{arm}:both", f"{arm}:none", f"N1 both vs none, {arm}, after 100-row offset", "offset_100"))
    for arm in ("norm_nom", "norm_rel", "abs_rel"):
        out.append(c(f"{arm}:both", "abs_nom:both", f"N2 {arm} vs abs_nom, both", "rmse_nomscale" if arm.endswith("rel") else "rmse"))
    for fam in OLD_REG:
        out.append(c("abs_nom:both", f"tuned:{fam}", f"R1 both vs tuned {fam}"))
        out.append(c("abs_nom:both", f"abs_nom:{OLD_REG[fam]}", f"R1 both vs confirmatory-strength {fam} (H4c, this machine)"))
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    cells, losses, recs, repro = collect()
    cells, picks = tuned(cells, losses)
    groups = groups_of()
    cells["group"] = [groups[(t, c)] for t, c in zip(cells.target, cells.cell)]
    cells.to_csv(os.path.join(OUT, "cells.csv"), index=False)
    losses.to_csv(os.path.join(OUT, "losses.csv"), index=False)
    picks.to_csv(os.path.join(OUT, "tuned_picks.csv"), index=False)
    scored = cells[cells.rmse.notna()]
    means = scored.groupby("variant")[["rmse", "rmse_nomscale", "offset_100", "early_error", "missed_fall"]].mean()
    by_source = scored.pivot_table(index="variant", columns="source", values="rmse")
    pd.concat([means, by_source], axis=1).round(4).to_csv(os.path.join(OUT, "means.csv"))
    ft = scored[scored.variant.str.startswith("ft:")].pivot_table(index="variant", columns="target", values="rmse")
    ft.round(4).to_csv(os.path.join(OUT, "finetuned_by_batch.csv"))
    ft3 = scored[scored.variant.str.startswith("ft:") & (scored.target == "TJU_3")].pivot_table(index="variant", columns="source", values="rmse")
    ft3.assign(wang_table4_min=min(WANG_T4), wang_table4_max=max(WANG_T4)).round(4).to_csv(os.path.join(OUT, "finetuned_tju3_by_source.csv"))
    loss_tab = losses.groupby("variant")[["epochs", "best_epoch", "best_valid", "data_best", "pde_best", "pair_best", "pde_final", "pair_final"]].mean()
    loss_tab.to_csv(os.path.join(OUT, "loss_terms.csv"))
    con = contrasts(cells, groups)
    con.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)
    ft_rec = [v for r in recs if r.get("ft_info") for v in r["ft_info"].values()]
    summary = dict(runs=len(recs), cells_rows=len(cells), repro_runs=len(repro), repro_max_abs_diff=max(repro) if repro else None,
                   ft_fits=len(ft_rec), ft_epochs_median=float(np.median([x["epochs"] for x in ft_rec])) if ft_rec else None,
                   cpu_secs=round(sum(r["secs"] for r in recs)))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(summary))
    print(con[["label", "metric", "estimate", "low", "high", "est_XJTU", "est_MIT", "est_HUST", "median_run"]].round(4).to_string())
    print(means.round(4).to_string())
    print(ft.round(4).to_string())
    print(ft3.round(4).to_string())
    print(picks.to_string())
    print(loss_tab.round(5).to_string())


if __name__ == "__main__":
    main()
