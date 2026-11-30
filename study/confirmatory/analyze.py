"""The confirmatory analysis, written before any confirmatory result exists.

Primary estimates are on TJU, the only target never seen before. Each difference is matched on source, draw and seed.
Intervals resample draws within source, seeds within draw, condition groups within target and cells within group, so they
include training randomness and do not treat cells from one test condition as independent. The three sources stay fixed.
Usage: python analyze.py [--tag confirmatory_v1]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as dn
import baselines as bl
from design import sd

MARGIN = 0.005
MARGINS = (0.0025, 0.005, 0.01)
ALPHA = 0.05
FADE_LEVELS = (0.95, 0.90, 0.85)
NEITHER, BOTH, MISS, FALSE_ALARM = 0, 1, 2, 3
BOOT = 10000
BOOT_SECONDARY = 2000
TUNED_FROM = ["both", "weak", "strong", "upstream_mit_old", "upstream_mit_new", "upstream_hust_new"]
KEYS = ["source", "draw", "seed", "target", "cell"]
# Each is (name, first term, second term). The second term of H4a and H4b differs from the first in one thing only.
PRIMARY = [("H1 both vs none", "both", "none"),
           ("H4a pairwise term: mono_only vs wrong_direction", "mono_only", "wrong_direction"),
           ("H4b PDE term: both vs mono_only", "both", "mono_only"),
           ("H4c both vs weight_decay", "both", "weight_decay"),
           ("H4c both vs smooth_generic", "both", "smooth_generic")]


def is_tju(names):
    return pd.Series(names).astype(str).str.startswith("TJU").values


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def first_cross(values, cycle, level):
    below = np.where(values <= level)[0]
    return float(cycle[below[0]]) if len(below) else None


def fade(pred_rel, true_rel, cycle, level):
    """State and error in cycles for one fade level. A miss or false alarm gets a lower bound, the distance to the last scored cycle."""
    p, t = first_cross(pred_rel, cycle, level), first_cross(true_rel, cycle, level)
    if p is None and t is None:
        return NEITHER, np.nan
    if p is None:
        return MISS, float(cycle[-1] - t)
    if t is None:
        return FALSE_ALARM, float(cycle[-1] - p)
    return BOTH, abs(p - t)


def cell_metrics(pred, m, q90=None):
    """Metrics for one cell's rows, scored from cycle SCORE_FROM. Returns None if the cell never gets there."""
    keep = m["cycle"] >= dn.SCORE_FROM
    if not keep.any():
        return None
    p, y, c = pred[keep], m["y"][keep], m["cycle"][keep]
    sp, sy = float(p.std()), float(y.std())
    out = dict(rmse=rmse(p, y), mae=float(np.abs(p - y).mean()),
               tracking_r=float(np.corrcoef(p, y)[0, 1]) if sp > 0 and sy > 0 else np.nan,
               spread_ratio=sp / sy if sy > 0 else np.nan,
               mono_violation=float((np.diff(p) > 0).mean()) if len(p) > 1 else np.nan,
               oor=float(m["oor"][keep].mean()), life=int(keep.sum()))
    if q90 is not None:
        out["covered"] = float((np.abs(p - y) <= q90).mean())
    early = ~keep
    if early.any():
        # Labelled rung: the first SCORE_FROM rows give an offset. Scored rows stay the same.
        out["rmse_offset"] = rmse(p + float((m["y"][early] - pred[early]).mean()), y)
        # Fade compares each series with its own early level, so a level error alone does not count against the model.
        ref_p, ref_y = float(pred[early].mean()), float(m["y"][early].mean())
        pred_rel = p / ref_p if ref_p > 0 else np.full(len(p), np.nan)
        for level in FADE_LEVELS:
            out[f"fade{int(level * 100)}_state"], out[f"fade{int(level * 100)}_err"] = fade(pred_rel, y / ref_y, c, level)
    return out


def collect(root):
    """One row per run, target and cell, and one row per run."""
    with open(os.path.join(root, "results.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    rows, metas = [], {}
    for r in recs:
        key = f"{r['source']}_d{r['draw']}_{r['option'] or 'main'}"
        meta = metas.setdefault(key, dict(np.load(os.path.join(root, "meta", f"{key}.npz"))))
        preds = np.load(os.path.join(root, "runs", r["id"], "pred.npz"))
        for name in preds.files:
            target, kind = name.split("__")
            rung = "source_clip" if kind == "clip" else r["rung"]
            cell = meta[f"{target}__cell"]
            groups = meta[f"{target}__groups"]
            m_all = {k: meta[f"{target}__{k}"] for k in ("cycle", "y", "oor")}
            for c in np.unique(cell):
                i = cell == c
                got = cell_metrics(preds[name][i], {k: v[i] for k, v in m_all.items()}, r["q90"])
                if got:
                    rows.append(dict(source=r["source"], draw=r["draw"], seed=r["seed"], target=target, cell=int(c), group=str(groups[c]), rung=rung,
                                     variant=r["variant"], option=r["option"], **got))
    return pd.DataFrame(rows), pd.DataFrame(recs)


def add_tuned(cells, runs):
    """`tuned`: per source, draw and seed, the prior setting with the lowest source validation error. Deployable, and uses no target data."""
    r = runs[(runs.rung == "source_range") & (runs.option == "") & runs.variant.isin(TUNED_FROM)]
    if r.empty:
        return cells, {}
    best = r.loc[r.groupby(["source", "draw", "seed"]).best_valid.idxmin(), ["source", "draw", "seed", "variant"]]
    picked = cells.merge(best, on=["source", "draw", "seed", "variant"])
    picked = picked[(picked.rung.isin(["source_clip", "source_range"])) & (picked.option == "")].assign(variant="tuned")
    return pd.concat([cells, picked], ignore_index=True), best.variant.value_counts().to_dict()


def baseline_cells(root, cells):
    """Source-fitted baselines per cell for each source draw: chosen on source validation rows, and best on the target rows."""
    rows = []
    for (source, draw), _ in cells.groupby(["source", "draw"]):
        c, y = sd.stored_rows(dn.draw_cells(source, draw), source)
        hold = np.random.default_rng(420).random(len(c)) < 0.2
        scores = {n: rmse(fit(c[~hold], y[~hold])(c[hold]), y[hold]) for n, fit in bl.FITS.items()}
        chosen = min(scores, key=scores.get)
        fitted = {n: fit(c, y) for n, fit in bl.FITS.items()}
        meta = np.load(os.path.join(root, "meta", f"{source}_d{draw}_main.npz"))
        for target in sorted({k.split("__")[0] for k in meta.files}):
            cell, cycle, truth = meta[f"{target}__cell"], meta[f"{target}__cycle"], meta[f"{target}__y"]
            keep = cycle >= dn.SCORE_FROM
            per = {n: f(cycle) for n, f in fitted.items()}
            best = min(per, key=lambda n: np.mean([rmse(per[n][keep & (cell == k)], truth[keep & (cell == k)]) for k in np.unique(cell[keep])]))
            for k in np.unique(cell[keep]):
                i = keep & (cell == k)
                e = (cell == k) & ~keep
                ref = truth[e].mean() if e.any() else np.nan
                offset = (truth[e] - per[chosen][e]).mean() if e.any() else np.nan
                rows.append(dict(source=source, draw=draw, target=target, cell=int(k), chosen=rmse(per[chosen][i], truth[i]),
                                 target_best=rmse(per[best][i], truth[i]), chosen_name=chosen, best_name=best,
                                 persistence=rmse(np.full(i.sum(), ref), truth[i]), chosen_offset=rmse(per[chosen][i] + offset, truth[i])))
    return pd.DataFrame(rows)


def cell_weights(strata, rng):
    """Bootstrap counts per cell: groups resampled within target, then cells within each chosen group."""
    w = np.zeros(sum(len(c) for groups in strata for c in groups))
    for groups in strata:
        for g in rng.integers(0, len(groups), len(groups)):
            cells = groups[g]
            np.add.at(w, cells[rng.integers(0, len(cells), len(cells))], 1)
    return w


def run_weights(tree, n_runs, rng):
    """Bootstrap counts per run: draws resampled within source, then seeds within each chosen draw."""
    w = np.zeros(n_runs)
    for draws in tree:
        for d in rng.integers(0, len(draws), len(draws)):
            seeds = draws[d]
            np.add.at(w, seeds[rng.integers(0, len(seeds), len(seeds))], 1)
    return w


def hierarchical(d, groups, n=BOOT, rng=None):
    """d: differences indexed by KEYS. groups: condition group indexed by (target, cell). Negative favours the first term."""
    rng = rng or np.random.default_rng(20261031)
    f = d.rename("v").reset_index()
    runs = f[["source", "draw", "seed"]].drop_duplicates().sort_values(["source", "draw", "seed"]).reset_index(drop=True)
    cells = f[["target", "cell"]].drop_duplicates().sort_values(["target", "cell"]).reset_index(drop=True)
    r_of = {tuple(x): i for i, x in enumerate(runs.values.tolist())}
    c_of = {tuple(x): i for i, x in enumerate(cells.values.tolist())}
    D, M = np.zeros((len(runs), len(cells))), np.zeros((len(runs), len(cells)))
    for s, dr, se, t, c, v in f[["source", "draw", "seed", "target", "cell", "v"]].itertuples(index=False):
        i, j = r_of[(s, dr, se)], c_of[(t, c)]
        D[i, j], M[i, j] = v, 1
    tree = [[g.index.values for _, g in part.groupby("draw")] for _, part in runs.groupby("source")]
    labels = np.array([groups[(t, c)] for t, c in cells.values.tolist()])
    strata = [[np.where((cells.target.values == t) & (labels == g))[0] for g in np.unique(labels[cells.target.values == t])] for t in cells.target.unique()]
    stat = lambda wr, wc: float(wr @ D @ wc) / max(float(wr @ M @ wc), 1e-12)
    one_r, one_c = np.ones(len(runs)), np.ones(len(cells))
    boots = np.array([stat(run_weights(tree, len(runs), rng), cell_weights(strata, rng)) for _ in range(n)])
    low, high = np.percentile(boots, [2.5, 97.5])
    p = float(max(min(1.0, 2 * min((boots >= 0).mean(), (boots <= 0).mean())), 1 / n))
    # Each condition group is left out in turn, because a few groups resample poorly.
    loo = []
    for k in {(t, g) for t, g in zip(cells.target.values, labels)}:
        wc = np.where((cells.target.values == k[0]) & (labels == k[1]), 0.0, 1.0)
        if wc.sum():
            loo.append(stat(one_r, wc))
    per_run = (D * M).sum(axis=1) / np.maximum(M.sum(axis=1), 1)
    per_source = {s: stat((runs.source.values == s).astype(float), one_c) for s in runs.source.unique()}
    return dict(estimate=stat(one_r, one_c), low=float(low), high=float(high), p=p, cells=len(cells), groups=int(sum(len(s) for s in strata)), runs=len(runs),
                median_run=float(np.median(per_run)), loo_low=min(loo) if loo else np.nan, loo_high=max(loo) if loo else np.nan,
                **{f"est_{s}": v for s, v in per_source.items()})


def verdict(r, margin=MARGIN):
    """Negative estimates favour the first term."""
    if r["high"] < 0 and r["estimate"] <= -margin:
        return "supported"
    if -margin < r["low"] and r["high"] < margin:
        return "equivalent within margin"
    if r["low"] > 0:
        return "reversed"
    return "inconclusive"


def agrees(r):
    """Every source and the median run point the same way as the pooled estimate, so one source's failures cannot decide a result."""
    values = [v for k, v in r.items() if k.startswith("est_")] + [r["median_run"]]
    return all(np.sign(v) == np.sign(r["estimate"]) for v in values)


def pick(cells, rung, variant, option="", col="rmse"):
    return cells[(cells.rung == rung) & (cells.variant == variant) & (cells.option == option)].set_index(KEYS)[col].rename("rmse")


def compare(a, b, name, groups, margin=MARGIN, n=BOOT):
    d = (a - b).dropna()
    out = []
    t = is_tju(d.index.get_level_values("target"))
    tgt = d.index.get_level_values("target")
    src = d.index.get_level_values("source")
    seen = ~t & (tgt != src)
    for label, part in (("TJU", d[t]), ("seen cross-dataset", d[seen])):
        if len(part):
            r = hierarchical(part, groups, n)
            out.append(dict(test=name, targets=label, verdict=verdict(r, margin), agrees=agrees(r), **r))
    return out


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.zeros(len(ps)), 0.0
    for i, k in enumerate(order):
        running = max(running, (len(ps) - i) * ps[k])
        adj[k] = min(1.0, running)
    return adj


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz)
    a, b = res(rx), res(ry)
    return float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b))) if np.dot(a, a) > 1e-9 and np.dot(b, b) > 1e-9 else 0.0


def coverage_test(cells, rng=None, n=BOOT_SECONDARY):
    """H5: rank association of RMSE with out-of-range share, adjusted for cell life, within each source and TJU batch, weighted by cells."""
    rng = rng or np.random.default_rng(20261031)
    d = cells[(cells.rung == "source_clip") & (cells.variant == "both") & (cells.option == "") & is_tju(cells.target)]
    d = d.groupby(["source", "target", "cell", "group"])[["rmse", "oor", "life"]].mean().reset_index()
    if d.empty:
        return None
    parts = []
    for (source, target), g in d.groupby(["source", "target"]):
        g = g.sort_values("cell")
        order = [np.where(g.group.values == k)[0] for k in np.unique(g.group.values)]
        parts.append((target, g.oor.values, g.rmse.values, g.life.values, order))

    def stat(index):
        rho, w = [], []
        for target, x, y, z, _ in parts:
            i = index[target] if index else np.arange(len(x))
            if len(i) >= 4:
                rho.append(partial_spearman(x[i], y[i], z[i])); w.append(len(i))
        return float(np.average(rho, weights=w)) if rho else np.nan

    def resample():
        out = {}
        for target, _, _, _, order in parts:
            if target not in out:
                chosen = [order[g] for g in rng.integers(0, len(order), len(order))]
                out[target] = np.concatenate([c[rng.integers(0, len(c), len(c))] for c in chosen])
        return out

    boots = np.array([stat(resample()) for _ in range(n)])
    boots = boots[~np.isnan(boots)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return dict(test="H5 coverage, partial Spearman within batch", targets="TJU", estimate=stat(None), low=float(low), high=float(high),
                p=float(max(min(1.0, 2 * min((boots >= 0).mean(), (boots <= 0).mean())), 1 / n)), cells=len(d[["target", "cell"]].drop_duplicates()),
                verdict="supported" if low > 0 else "not supported", agrees=True)


def mixed_model(cells):
    """Sensitivity to the bootstrap: log RMSE, `both` against `none`, clipped, on TJU, with crossed random effects."""
    import statsmodels.formula.api as smf
    d = cells[(cells.rung == "source_clip") & cells.variant.isin(dn.MAIN) & (cells.option == "") & is_tju(cells.target)].copy()
    if d.empty:
        return None
    d["log_rmse"], d["one"] = np.log(d.rmse), 1
    d["uid"], d["draw_id"] = d.target + "_" + d.cell.astype(str), d.source + "_" + d.draw.astype(str)
    fit = smf.mixedlm("log_rmse ~ C(variant, Treatment('none')) + C(source)", d, groups="one",
                      vc_formula={"cell": "0 + C(uid)", "group": "0 + C(group)", "draw": "0 + C(draw_id)", "seed": "0 + C(seed)"}).fit(reml=True)
    name = next(k for k in fit.params.index if "variant" in k)
    return dict(term=name, log_ratio=float(fit.params[name]), low=float(fit.conf_int().loc[name, 0]), high=float(fit.conf_int().loc[name, 1]),
                p=float(fit.pvalues[name]))


def with_baseline(series, base, col):
    keyed = base.set_index(["source", "draw", "target", "cell"])
    b = series.reset_index().set_index(["source", "draw", "target", "cell"]).join(keyed[col], how="inner").reset_index().set_index(KEYS)
    return b["rmse"], b[col].rename("rmse")


def group_map(cells):
    return cells.drop_duplicates(["target", "cell"]).set_index(["target", "cell"])["group"].to_dict()


def analyze(cells, base, n=BOOT, expected_runs=None):
    groups = group_map(cells)
    clip = lambda v: pick(cells, "source_clip", v)
    out = []
    for name, a, b in PRIMARY:
        out += compare(clip(a), clip(b), name, groups, n=n)
    out += compare(pick(cells, "full_life", "both"), clip("both"), "H2 full_life vs clipped, both", groups, n=n)
    out += compare(*with_baseline(clip("both"), base, "chosen"), "H3 both vs baseline chosen on source validation", groups, n=n)
    out += compare(*with_baseline(clip("both"), base, "target_best"), "H3b both vs best baseline on target", groups, n=n)
    h5 = coverage_test(cells)
    if h5:
        out.append(h5)
    table = pd.DataFrame(out)
    primary = table[table.targets == "TJU"]
    get = lambda s: primary[primary.test.str.startswith(s)]
    family = {"H1": get("H1 "), "H2": get("H2 "), "H3": get("H3 "), "H4a": get("H4a"), "H4b": get("H4b"), "H4c": get("H4c"), "H5": get("H5 ")}
    family = {k: g for k, g in family.items() if len(g)}

    # Each p-value counts only in the predicted direction, otherwise it is 1. H5 predicts a positive association, the others a negative estimate.
    # H4c needs `both` to beat each generic regulariser, so its p-value is the larger of the two.
    def directed(k, g):
        sign = 1 if k == "H5" else -1
        return float(np.where(sign * g.estimate > 0, g.p, 1.0).max())

    names = list(family)
    adjusted = dict(zip(names, holm(np.array([directed(k, family[k]) for k in names]))))
    final = {}
    for k, g in family.items():
        passed = adjusted[k] < ALPHA and (g.verdict == "supported").all()
        # More than 5% of the runs behind a result failed. H5 has no run count, because it averages over runs.
        too_few = expected_runs is not None and "runs" in g and (g.runs < 0.95 * expected_runs).any()
        if not passed or too_few:
            final[k] = "not supported"
        elif g.agrees.all():
            final[k] = "supported"
        else:
            final[k] = "source-dependent"
    return table, {k: dict(holm_p=float(adjusted[k]), final=final[k]) for k in names}


def secondary(cells, base, n=BOOT_SECONDARY):
    """Reported whichever way they point; none of these decides a hypothesis."""
    groups = group_map(cells)
    clip = lambda v: pick(cells, "source_clip", v)
    both, none = clip("both"), clip("none")
    out = []
    for source in dn.SOURCES:
        part = lambda s: s[s.index.get_level_values("source") == source]
        out += compare(part(both), part(none), f"H1 both vs none, source {source}", groups, n=n)
    for opt in dn.OPTIONS:
        out += compare(pick(cells, "source_clip", "both", opt), pick(cells, "source_clip", "none", opt), f"H1 with {opt}", groups, n=n)
    out += compare(pick(cells, "source_range", "both"), pick(cells, "source_range", "none"), "H1 unclipped", groups, n=n)
    pairs = [("tuned", "none"), ("pde_only", "none"), ("mono_only", "none"), ("weight_decay", "none"), ("smooth_generic", "none"),
             ("weak", "none"), ("strong", "none"), ("upstream_mit_old", "none"), ("upstream_mit_new", "none"), ("upstream_hust_new", "none"),
             ("both", "shuffled_time"), ("both", "F_without_u_t"), ("copy_u_t", "mono_only"), ("both", "ridge"), ("both", "rf"), ("tuned", "ridge"), ("tuned", "rf")]
    for a, b in pairs:
        if len(clip(a)) and len(clip(b)):
            out += compare(clip(a), clip(b), f"{a} vs {b}", groups, n=n)
    for v in ("ridge", "rf", "tuned"):
        if len(clip(v)):
            out += compare(*with_baseline(clip(v), base, "chosen"), f"{v} vs baseline chosen on source validation", groups, n=n)
    for k in dn.K_VALUES:
        out += compare(pick(cells, f"first_k_{k}", "both"), both, f"first_k_{k} vs clipped, both", groups, n=n)
    labelled = pick(cells, "source_clip", "both", col="rmse_offset")
    for col in ("persistence", "chosen_offset"):
        out += compare(*with_baseline(labelled, base, col), f"both with labelled offset vs {col}", groups, n=n)
    return pd.DataFrame(out)


def failure_rates(cells, base):
    """Share of runs per variant whose mean RMSE on a target is over twice the chosen baseline's: the failures a mean can hide."""
    c = cells[(cells.rung == "source_clip") & (cells.option == "")]
    run = c.groupby(["source", "draw", "seed", "target", "variant"]).rmse.mean().reset_index()
    ref = base.groupby(["source", "draw", "target"]).chosen.mean().reset_index()
    run = run.merge(ref, on=["source", "draw", "target"])
    run["failed"] = run.rmse > 2 * run.chosen
    run["tju"] = is_tju(run.target)
    return run.groupby(["tju", "source", "variant"]).failed.mean().reset_index()


def fade_table(cells):
    """Counts of each outcome per fade level. Misses and false alarms are counted, never dropped."""
    rows = []
    for level in FADE_LEVELS:
        tag = f"fade{int(level * 100)}"
        if f"{tag}_state" not in cells:
            continue
        for key, g in cells.groupby(["source", "target", "rung", "variant", "option"]):
            s = g[f"{tag}_state"]
            hit = g[s == BOTH][f"{tag}_err"]
            rows.append(dict(zip(["source", "target", "rung", "variant", "option"], key), level=level, both=int((s == BOTH).sum()), miss=int((s == MISS).sum()),
                             false_alarm=int((s == FALSE_ALARM).sum()), neither=int((s == NEITHER).sum()),
                             median_error_when_both=float(hit.median()) if len(hit) else np.nan,
                             mean_error_with_lower_bounds=float(g[f"{tag}_err"].mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="confirmatory_v1")
    a = ap.parse_args()
    root = os.path.join(HERE, a.tag)
    os.makedirs(os.path.join(root, "outputs"), exist_ok=True)
    cells, runs = collect(root)
    cells, tuned = add_tuned(cells, runs)
    print("Prior settings chosen on source validation:", tuned)
    base = baseline_cells(root, cells)
    cells.to_csv(os.path.join(root, "outputs", "cells.csv"), index=False)
    base.to_csv(os.path.join(root, "outputs", "baselines.csv"), index=False)
    table, adjusted = analyze(cells, base, expected_runs=len(dn.SOURCES) * dn.DRAWS * dn.SEEDS_PER_DRAW)
    table.to_csv(os.path.join(root, "outputs", "tests.csv"), index=False)
    print(table[["test", "targets", "verdict", "agrees", "estimate", "low", "high", "median_run", "p", "cells", "groups"]].to_string())
    print("Primary results after Holm correction:", adjusted)
    with open(os.path.join(root, "outputs", "primary.json"), "w") as f:
        json.dump(adjusted, f, indent=1)
    for m in MARGINS:
        print("Verdicts at margin", m, {t.test: verdict(dict(estimate=t.estimate, low=t.low, high=t.high), m)
                                        for t in table[table.targets == "TJU"].itertuples() if not t.test.startswith("H5")})
    secondary(cells, base).to_csv(os.path.join(root, "outputs", "secondary.csv"), index=False)
    failure_rates(cells, base).to_csv(os.path.join(root, "outputs", "failures.csv"), index=False)
    fade_table(cells).to_csv(os.path.join(root, "outputs", "fade.csv"), index=False)
    scored = {t: int(c) for t, c in cells.groupby("target").cell.nunique().items()}
    print("Cells scored per target (others never reach the scoring start):", scored)
    metrics = ["rmse", "rmse_offset", "mae", "tracking_r", "spread_ratio", "mono_violation", "covered"]
    by = ["source", "target", "rung", "variant", "option"]
    cells.groupby(by)[metrics].mean().to_csv(os.path.join(root, "outputs", "summary.csv"))
    cells.groupby(by + ["cell"]).rmse.mean().groupby(level=by).max().to_csv(os.path.join(root, "outputs", "worst_cell.csv"))
    meta = {f.name: np.load(f.path) for f in os.scandir(os.path.join(root, "meta"))}
    pinned = {k: {n.split("__")[0]: float(m[n]) for n in m.files if n.endswith("__pinned")} for k, m in meta.items()}
    with open(os.path.join(root, "outputs", "pinned_features.json"), "w") as f:
        json.dump(pinned, f, indent=1)
    try:
        print("Mixed model:", mixed_model(cells))
    except Exception as e:
        print("Mixed model failed:", e)


if __name__ == "__main__":
    main()
