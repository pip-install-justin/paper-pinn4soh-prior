"""Post hoc analyses. None of these changes a planned verdict, and none trains a model.

Reads the frozen run outputs and writes only to confirmatory_v1/outputs/posthoc/. Contrasts use analyze.hierarchical with 2,000 resamples.

Usage: python posthoc.py   (needs the raw predictions)
       python posthoc.py --from-cells   (recomputes the contrasts from the deposited outputs/posthoc/cells.csv; skips checks that need labels or data)
"""
import glob
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as an
import baselines as bl
import design as dn
from design import sd

ROOT = os.path.join(HERE, "confirmatory_v1")
O = os.path.join(ROOT, "outputs")
P = os.path.join(O, "posthoc")
BATCHES = ("TJU_1", "TJU_2", "TJU_3")
CAP = {"XJTU": 2.0, "MIT": 1.1, "HUST": 1.1}
N = an.BOOT_SECONDARY
KEYS = an.KEYS


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def offset_rmse(p, y, c, score, m):
    early = c < m
    return rmse(p[score] + float((y[early] - p[early]).mean()), y[score]) if early.any() and score.any() else np.nan


def metrics(p, y, c):
    """Every scoring rule for one cell. Rows before 100 are absent from the planned metrics; the last-half rule reaches all 130 cells."""
    k = c >= dn.SCORE_FROM
    half = np.arange(len(y)) >= len(y) // 2
    k80 = k & (y >= 0.8)
    out = dict(rows=len(y), scored_rows=int(k.sum()), rmse_half=rmse(p[half], y[half]), rmse_soh80=rmse(p[k80], y[k80]) if k80.any() else np.nan)
    if not k.any():
        return out
    e = p[k] - y[k]
    bias = float(e.mean())
    early = c < dn.SCORE_FROM
    # Error on the first 100 rows, which an offset can correct, and how far the cell then falls that the prediction does not follow.
    out.update(early_error=float((p[early] - y[early]).mean()) if early.any() else np.nan, missed_fall=float((y[early].mean() - y[k].mean()) - (p[early].mean() - p[k].mean())) if early.any() else np.nan)
    out.update(rmse=rmse(p[k], y[k]), bias=bias, abs_bias=abs(bias), shape_rmse=float(np.sqrt(max((e ** 2).mean() - bias ** 2, 0))), bias_share=bias ** 2 / max((e ** 2).mean(), 1e-12),
               mape=float((np.abs(e) / y[k]).mean() * 100), offset_10=offset_rmse(p, y, c, k, 10), offset_25=offset_rmse(p, y, c, k, 25), offset_100=offset_rmse(p, y, c, k, 100))
    if k.sum() > 1:
        sp, sy = np.polyfit(c[k], p[k], 1)[0] * 100, np.polyfit(c[k], y[k], 1)[0] * 100
        out.update(slope_pred=float(sp), slope_true=float(sy), slope_error=float(abs(sp - sy)))
    return out


def build(recs):
    """One row per run, TJU cell and variant at the clipped rung, with the chosen baseline as a further variant."""
    rows, meta = [], {}
    for s in dn.SOURCES:
        for d in range(dn.DRAWS):
            meta[s, d] = np.load(os.path.join(ROOT, "meta", f"{s}_d{d}_main.npz"))
    parts = {}
    for t in BATCHES:
        m = meta[dn.SOURCES[0], 0]
        cell, cycle, y, g = m[f"{t}__cell"], m[f"{t}__cycle"], m[f"{t}__y"], m[f"{t}__groups"]
        parts[t] = [(int(c), str(g[c]), cell == c, cycle[cell == c], y[cell == c]) for c in np.unique(cell)]
    chosen = {}
    for s, d in meta:
        c, y = sd.stored_rows(dn.draw_cells(s, d), s)
        hold = np.random.default_rng(420).random(len(c)) < 0.2
        scores = {n: rmse(fit(c[~hold], y[~hold])(c[hold]), y[hold]) for n, fit in bl.FITS.items()}
        name = min(scores, key=scores.get)
        chosen[s, d] = bl.FITS[name](c, y)
    for r in recs:
        if r["rung"] != "source_range" or r["option"]:
            continue
        preds = np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))
        for t in BATCHES:
            q = preds[f"{t}__clip"]
            for c, g, i, cy, y in parts[t]:
                rows.append(dict(source=r["source"], draw=r["draw"], seed=r["seed"], target=t, cell=c, group=g, variant=r["variant"], **metrics(q[i], y, cy)))
    seeds = {(r["source"], r["draw"]): sorted({x["seed"] for x in recs if x["source"] == r["source"] and x["draw"] == r["draw"]}) for r in recs}
    for (s, d), f in chosen.items():
        for t in BATCHES:
            for c, g, i, cy, y in parts[t]:
                got = metrics(f(cy), y, cy)
                rows += [dict(source=s, draw=d, seed=se, target=t, cell=c, group=g, variant="chosen", **got) for se in seeds[s, d]]
                # A flat line at the cell's true early level: no early error, and no fade at all. It uses labels, so it is a reference only.
                flat = np.full(len(y), y[cy < dn.SCORE_FROM].mean() if (cy < dn.SCORE_FROM).any() else y.mean())
                got = metrics(flat, y, cy)
                rows += [dict(source=s, draw=d, seed=se, target=t, cell=c, group=g, variant="flat_early", **got) for se in seeds[s, d]]
    return pd.DataFrame(rows)


def contrast(t, groups, a, b, col, label, where=None, n=N):
    def get(v):
        x = t[t.variant == v] if where is None else t[(t.variant == v) & where(t)]
        return x.set_index(KEYS)[col]
    d = (get(a) - get(b)).dropna()
    r = an.hierarchical(d, groups, n)
    return dict(contrast=f"{a} - {b}", metric=col, label=label, verdict=an.verdict(r), **r)


def run_scheme_weights(runs, scheme, rng):
    w = np.zeros(len(runs))
    for _, p in runs.groupby("source"):
        draws = [g.index.values for _, g in p.groupby("draw")]
        if scheme == "seeds_iid":
            s = p.index.values
            np.add.at(w, s[rng.integers(0, len(s), len(s))], 1)
            continue
        for d in rng.integers(0, len(draws), len(draws)):
            s = draws[d]
            np.add.at(w, s[rng.integers(0, len(s), len(s))] if scheme == "two_stage" else s, 1)
    return w


def schemes(t, groups, pairs):
    """The planned interval beside two alternatives for the run level. Cells always resample as planned."""
    out = []
    for a, b, name in pairs:
        x = (t[t.variant == a].set_index(KEYS).rmse - t[t.variant == b].set_index(KEYS).rmse).dropna().rename("v").reset_index()
        m = x.pivot_table(index=["source", "draw", "seed"], columns=["target", "cell"], values="v")
        runs = m.index.to_frame(index=False)
        cells = m.columns.to_frame(index=False)
        labels = np.array([groups[tuple(k)] for k in cells.values.tolist()])
        strata = [[np.where((cells.target.values == bt) & (labels == g))[0] for g in np.unique(labels[cells.target.values == bt])] for bt in cells.target.unique()]
        D = m.values
        row = dict(contrast=name, estimate=float(D.mean()))
        for s in dn.SOURCES:
            row[f"without_{s}"] = float(D[runs.source.values != s].mean())
        for scheme in ("two_stage", "seeds_iid", "draw_only"):
            rng = np.random.default_rng(20261031)
            boots = np.zeros(N)
            for i in range(N):
                wr, wc = run_scheme_weights(runs, scheme, rng), an.cell_weights(strata, rng)
                boots[i] = wr @ D @ wc / (wr.sum() * wc.sum())
            row[f"{scheme}_low"], row[f"{scheme}_high"] = np.percentile(boots, [2.5, 97.5])
            row[f"{scheme}_p"] = float(max(2 * min((boots >= 0).mean(), (boots <= 0).mean()), 1 / N))
        out.append(row)
    return pd.DataFrame(out)


def calibration(t, groups, nsim=1000, nb=300):
    """Coverage of nominal 95% intervals on a simulated additive version of this design, with variance parts estimated from H1.

    Limits: no run-by-cell interaction, which the real data has. It shows how the resampling scheme behaves, not the true coverage of H1.
    """
    x = (t[t.variant == "both"].set_index(KEYS).rmse - t[t.variant == "none"].set_index(KEYS).rmse).dropna().rename("v").reset_index()
    per = x.groupby(["source", "draw", "seed"]).v.mean().reset_index()
    comp = {}
    for s, p in per.groupby("source"):
        within = p.groupby("draw").v.var().mean()
        comp[s] = (max(p.groupby("draw").v.mean().var() - within / 4, 0) ** 0.5, within ** 0.5)
    c = x.groupby(["target", "cell"]).v.mean().reset_index()
    c["group"] = [groups[(a, b)] for a, b in zip(c.target, c.cell)]
    layout = [[(g.cell.nunique()) for _, g in b.groupby("group")] for _, b in c.groupby("target")]
    cg = np.sqrt(np.mean([b.groupby("group").v.mean().var() for _, b in c.groupby("target")]))
    cc = np.sqrt(np.mean([g.v.var() for _, g in c.groupby(["target", "group"]) if len(g) > 1]))
    print("variance parts, SD:", {k: (round(a, 4), round(b, 4)) for k, (a, b) in comp.items()}, "group", round(float(cg), 4), "cell", round(float(cc), 4), flush=True)
    rng = np.random.default_rng(11)

    def noise(sd_, shape, tails):
        return rng.normal(0, sd_, shape) if not tails else rng.standard_t(3, shape) * sd_ / np.sqrt(3)

    def one(scale_draw, scale_group, tails):
        hit = {"two_stage": 0, "seeds_iid": 0}
        for _ in range(nsim):
            runs = np.stack([noise(a * scale_draw, (5, 1), False) + noise(b, (5, 4), tails) for a, b in comp.values()])
            cells = [[noise(cg * scale_group, 1, False) + noise(cc, n, False) for n in batch] for batch in layout]
            truth_free = {"two_stage": np.zeros(nb), "seeds_iid": np.zeros(nb)}
            dd = rng.integers(0, 5, (nb, 3, 5))
            ss = rng.integers(0, 4, (nb, 3, 5, 4))
            y = runs[np.arange(3)[None, :, None], dd]
            truth_free["two_stage"] += np.take_along_axis(y, ss, axis=3).mean(axis=(1, 2, 3))
            flat = runs.reshape(3, 20)
            truth_free["seeds_iid"] += flat[np.arange(3)[None, :, None], rng.integers(0, 20, (nb, 3, 20))].mean(axis=(1, 2))
            cell_part = np.zeros(nb)
            for b in range(nb):
                total, count = 0.0, 0
                for batch in cells:
                    for g in rng.integers(0, len(batch), len(batch)):
                        v = batch[g][rng.integers(0, len(batch[g]), len(batch[g]))]
                        total, count = total + v.sum(), count + len(v)
                cell_part[b] = total / count
            for k, arr in truth_free.items():
                lo, hi = np.percentile(arr + cell_part, [2.5, 97.5])
                hit[k] += lo <= 0 <= hi
        return {k: v / nsim for k, v in hit.items()}

    rows = []
    estimated = dict(comp)
    for name, floor, g_scale, tails in (("estimated parts", 0, 1, False), ("estimated parts, heavy-tailed seeds", 0, 1, True), ("draw SD at least 0.02 per source", 0.02, 1, False), ("group effect doubled", 0, 2, False)):
        # Two sources have an estimated draw SD of zero, so a draw scenario has to set a floor rather than scale it.
        comp.update({k: (max(a, floor), b) for k, (a, b) in estimated.items()})
        rows.append(dict(scenario=name, **one(1, g_scale, tails)))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def dataset_table():
    """Median per cell, so a long cell does not dominate. Labels and features are in the units of the preprocessed files."""
    sets = [(k, sorted(glob.glob(os.path.join(sd.DATA, f"{k} data", "**", "*.csv"), recursive=True)), CAP[k]) for k in CAP]
    sets += [(f"TJU_{i}", sorted(glob.glob(os.path.join(sd.DATA, "TJU data", b, "*.csv"))), dn.TJU_NOMINAL[b]) for i, b in enumerate(dn.TJU_NOMINAL, 1)]
    rows = []
    for name, files, cap in sets:
        per = []
        for f in files:
            d = sd.drop_nonfinite(pd.read_csv(f).astype(float))
            per.append({**d.median(numeric_only=True).drop("capacity").to_dict(), "first_soh": d.capacity.iloc[0] / cap, "last_soh": d.capacity.iloc[-1] / cap, "rows": len(d)})
        per = pd.DataFrame(per)
        rows.append(dict(dataset=name, cells=len(files), rows_min=int(per.rows.min()), **per.drop(columns="rows").median().to_dict()))
    return pd.DataFrame(rows)


def extras(t, s, tju, clip, recs):
    """Checks that need the raw data, the labels or the first-k scaling, so they are skipped with --from-cells."""
    m0 = np.load(os.path.join(ROOT, "meta", "XJTU_d0_main.npz"))
    ys, ends = [], []
    for b in BATCHES:
        cell, cycle, y, g = m0[f"{b}__cell"], m0[f"{b}__cycle"], m0[f"{b}__y"], m0[f"{b}__groups"]
        ys.append(y[cycle >= dn.SCORE_FROM])
        ends += [dict(target=b, group=str(g[c]), last_soh=float(y[cell == c][-1]), rows=int((cell == c).sum())) for c in np.unique(cell)]
    ys = np.concatenate(ys)
    print("scored rows", len(ys), "share with true SOH below 0.8", round(float((ys < 0.8).mean()), 3), flush=True)
    within = [float(m0[f"{b}__y"][(m0[f"{b}__cell"] == c) & (m0[f"{b}__cycle"] >= dn.SCORE_FROM)].std()) for b in BATCHES for c in np.unique(m0[f"{b}__cell"][m0[f"{b}__cycle"] >= dn.SCORE_FROM])]
    print("mean within-cell SD of true SOH on scored rows", round(float(np.mean(within)), 4), flush=True)
    ends = pd.DataFrame(ends).groupby(["target", "group"]).agg(cells=("last_soh", "size"), median_rows=("rows", "median"), median_last_soh=("last_soh", "median")).reset_index()
    ends.to_csv(os.path.join(P, "group_ends.csv"), index=False)
    print(ends.round(3).to_string(), flush=True)
    sat = {k: [] for k in dn.K_VALUES}
    for name in dn.TJU_NOMINAL:
        for f in sorted(glob.glob(os.path.join(sd.DATA, "TJU data", name, "*.csv"))):
            d = sd.drop_nonfinite(pd.read_csv(f).astype(float))
            d.insert(d.shape[1] - 1, sd.CYCLE, np.arange(len(d)))
            if len(d) <= dn.SCORE_FROM:
                continue
            for k in dn.K_VALUES:
                sat[k].append(float(np.mean(np.abs(sd.scale_first_k(d, k)[:, :-1][dn.SCORE_FROM:]) >= 3)))
    print("share of scored feature values at the first-k clip, all scored cells:", {k: (round(float(np.mean(v)), 3), round(float(np.max(v)), 3), len(v)) for k, v in sat.items()}, flush=True)
    r = pd.DataFrame(recs)
    r = r[(r.rung == "source_range") & (r.option == "") & r.variant.isin(an.TUNED_FROM)]
    print("tuned picks", r.loc[r.groupby(["source", "draw", "seed"]).best_valid.idxmin()].variant.value_counts().to_dict(), flush=True)
    data = dataset_table()
    data.to_csv(os.path.join(P, "datasets.csv"), index=False)
    print(data.round(3).T.to_string(), flush=True)


def main():
    from_cells = "--from-cells" in sys.argv
    os.makedirs(P, exist_ok=True)
    recs = []
    if os.path.exists(os.path.join(ROOT, "results.jsonl")):
        with open(os.path.join(ROOT, "results.jsonl")) as f:
            recs = [json.loads(line) for line in f]
    if from_cells:
        t = pd.read_csv(os.path.join(P, "cells.csv"), float_precision="round_trip")
    else:
        t = build(recs)
        t.to_csv(os.path.join(P, "cells.csv"), index=False)
    print("cells table", t.shape, flush=True)

    cells = pd.read_csv(os.path.join(O, "cells.csv"), low_memory=False)
    base = pd.read_csv(os.path.join(O, "baselines.csv"))
    main_cells = cells[cells.option.isna()].assign(option="")
    tju = main_cells[main_cells.target.str.startswith("TJU")]
    clip = tju[tju.rung == "source_clip"]
    groups = t.drop_duplicates(["target", "cell"]).set_index(["target", "cell"]).group.to_dict()

    # Checks that this table agrees with the frozen outputs before anything is reported from it.
    s = t[t.scored_rows > 0]
    chk = s[s.variant == "both"].merge(clip[clip.variant == "both"], on=KEYS, suffixes=("", "_frozen"))
    print("max gap to frozen rmse", float((chk.rmse - chk.rmse_frozen).abs().max()), "offset", float((chk.offset_100 - chk.rmse_offset).abs().max()), "rows", len(chk), flush=True)
    chk = s[s.variant == "chosen"].drop_duplicates(["source", "draw", "target", "cell"]).merge(base, on=["source", "draw", "target", "cell"])
    print("max gap to frozen chosen", float((chk.rmse - chk.chosen).abs().max()), "offset", float((chk.offset_100 - chk.chosen_offset).abs().max()), "rows", len(chk), flush=True)

    # Level and shape, per variant.
    cols = ["rmse", "offset_100", "offset_25", "offset_10", "abs_bias", "bias", "early_error", "missed_fall", "shape_rmse", "bias_share", "mape", "slope_error", "slope_pred"]
    by = s.groupby("variant")[cols].mean().sort_values("rmse")
    by["abs_early_error"] = s.assign(a=s.early_error.abs()).groupby("variant").a.mean()
    by["over_predicted"] = s.assign(o=s.bias > 0).groupby("variant").o.mean()
    by.reset_index().to_csv(os.path.join(P, "level_shape.csv"), index=False)
    print(by.round(3).to_string(), "\ntrue slope per 100 rows, mean and median", round(float(s[s.variant == "both"].slope_true.mean()), 4), round(float(s[s.variant == "both"].slope_true.median()), 4), flush=True)
    bys = s.groupby(["source", "variant"])[cols].mean().reset_index()
    bys.to_csv(os.path.join(P, "level_shape_by_source.csv"), index=False)
    print(bys[bys.variant.isin(["both", "none", "mono_only", "wrong_direction", "rf", "weight_decay", "smooth_generic", "chosen", "flat_early"])].pivot_table(index="variant", columns="source", values=["rmse", "offset_100", "offset_10", "early_error", "missed_fall"]).round(3).to_string(), flush=True)
    x = s[s.variant.isin(["both", "none"])].assign(raised=lambda f: f.offset_100 > f.rmse)
    print("share of cell-run cases where a 100-row offset raises error", x.groupby(["source", "variant"]).raised.mean().round(2).to_dict(), flush=True)
    r = s[s.variant.isin(["both", "none"])].groupby(["source", "draw", "seed", "variant"])[["rmse", "abs_bias", "shape_rmse"]].mean().unstack("variant")
    dr, db, ds = r["rmse"]["both"] - r["rmse"]["none"], r["abs_bias"]["both"] - r["abs_bias"]["none"], r["shape_rmse"]["both"] - r["shape_rmse"]["none"]
    print("H1 pairs: corr(d rmse, d abs bias)", round(float(np.corrcoef(dr, db)[0, 1]), 3), {k: round(float(np.corrcoef(dr[k], db[k])[0, 1]), 3) for k in dn.SOURCES}, "corr(d rmse, d shape)", {k: round(float(np.corrcoef(dr[k], ds[k])[0, 1]), 3) for k in dn.SOURCES}, flush=True)
    print(s[s.variant.isin(["both", "none"])].pivot_table(index="source", columns="variant", values="bias").round(3).to_string(), flush=True)
    three = tju[(tju.target == "TJU_3") & (tju.variant == "both") & tju.rung.isin(["source_clip", "full_life"])].pivot_table(index="source", columns="rung", values=["rmse", "rmse_offset", "tracking_r"])
    three.columns = [f"{a}_{b}" for a, b in three.columns]
    three.reset_index().to_csv(os.path.join(P, "batch3_both.csv"), index=False)
    print(three.round(3).to_string(), flush=True)
    v = clip[clip.variant.isin(["none", "both", "wrong_direction", "mono_only", "weight_decay", "smooth_generic", "strong", "weak", "pde_only", "tuned"])].pivot_table(index="variant", columns="source", values="rmse")
    print((v - v.loc["none"]).round(3).to_string(), flush=True)
    if not from_cells:
        extras(t, s, tju, clip, recs)

    # Contrasts with level removed, then other scoring rules.
    out = []
    pairs = [("both", "none"), ("both", "chosen"), ("none", "chosen"), ("rf", "chosen"), ("both", "rf"), ("both", "weight_decay"), ("both", "smooth_generic"), ("mono_only", "wrong_direction"), ("both", "mono_only")]
    for col, label in (("rmse", "planned scoring"), ("offset_100", "offset from 100 labelled rows"), ("offset_25", "offset from 25 labelled rows"), ("offset_10", "offset from 10 labelled rows"), ("shape_rmse", "cell's own bias removed (not deployable)"),
                       ("rmse_half", "last half of each cell's rows, all 130 cells"), ("rmse_soh80", "rows from 100 with SOH at or above 0.8")):
        for a, b in pairs:
            out.append(contrast(s if col not in ("rmse_half",) else t, groups, a, b, col, label))
        print("done", label, flush=True)
    for rung in [f"first_k_{k}" for k in dn.K_VALUES] + ["full_life"]:
        a = tju[(tju.rung == rung) & (tju.variant == "both")].set_index(KEYS).rmse_offset
        d = (a - tju[(tju.rung == rung) & (tju.variant == "none")].set_index(KEYS).rmse_offset).dropna()
        out.append(dict(contrast="both - none", metric="offset_100", label=rung, verdict="", **an.hierarchical(d, groups, N)))
        x, y = an.with_baseline(a.rename("rmse"), base, "chosen_offset")
        r_ = an.hierarchical((x - y).dropna(), groups, N)
        out.append(dict(contrast="both - chosen", metric="offset_100", label=rung, verdict=an.verdict(r_), **r_))
    for b in BATCHES:
        for x, y in (("both", "none"), ("both", "chosen"), ("both", "rf"), ("both", "weight_decay")):
            for col in ("rmse", "offset_100"):
                out.append(contrast(s, groups, x, y, col, f"batch {b}", where=lambda f: f.target == b))
    table = pd.DataFrame(out)
    table.to_csv(os.path.join(P, "contrasts.csv"), index=False)
    print(table[table.label.isin(["offset from 100 labelled rows", "planned scoring", "last half of each cell's rows, all 130 cells"])][["contrast", "label", "verdict", "estimate", "low", "high", "cells", "groups"]].round(4).to_string(), flush=True)

    # Row-weighted point estimates: every row counts the same, rather than every cell.
    rows = []
    for a, b in pairs:
        x = s[s.variant == a].set_index(KEYS)
        y = s[s.variant == b].set_index(KEYS)
        d = (x.rmse - y.rmse).dropna()
        rows.append(dict(contrast=f"{a} - {b}", cell_weighted=float(d.mean()), row_weighted=float(np.average(d, weights=x.scored_rows.reindex(d.index)))))
    pd.DataFrame(rows).to_csv(os.path.join(P, "row_weighted.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)

    # By source and batch, and by condition group.
    v = ["both", "none", "rf", "weight_decay", "smooth_generic", "chosen"]
    sb = s[s.variant.isin(v)].groupby(["source", "target", "variant"])[["rmse", "offset_100", "shape_rmse", "bias"]].mean().reset_index()
    sb.to_csv(os.path.join(P, "source_batch.csv"), index=False)
    print(sb.pivot_table(index=["source", "target"], columns="variant", values=["rmse", "offset_100"]).round(3).to_string(), flush=True)
    gt = s[s.variant.isin(["both", "none", "rf", "chosen"])].pivot_table(index=["target", "group"], columns="variant", values=["rmse", "offset_100"])
    gt.columns = [f"{a}_{b}" for a, b in gt.columns]
    gt["cells"] = s[s.variant == "both"].groupby(["target", "group"]).cell.nunique()
    gt.reset_index().to_csv(os.path.join(P, "groups.csv"), index=False)

    # Other intervals for the run level, and leaving out each source.
    pr = [("both", "none", "H1"), ("both", "chosen", "H3"), ("mono_only", "wrong_direction", "H4a"), ("both", "mono_only", "H4b"), ("both", "weight_decay", "H4c weight_decay"), ("both", "smooth_generic", "H4c smooth_generic")]
    alt = schemes(s, groups, pr)
    alt.to_csv(os.path.join(P, "interval_schemes.csv"), index=False)
    print(alt.round(4).T.to_string(), flush=True)
    calibration(s, groups).to_csv(os.path.join(P, "calibration.csv"), index=False)

    # Severe errors against one absolute threshold.
    run = s[s.variant.isin(["both", "none", "mono_only", "wrong_direction", "weight_decay", "smooth_generic"])].groupby(["source", "draw", "seed", "target", "variant"]).rmse.mean().reset_index()
    rows = []
    for thr in (0.25, 0.30):
        any_ = run.assign(bad=run.rmse > thr).groupby(["source", "draw", "seed", "variant"]).bad.any().reset_index()
        for (src, va), g in any_.groupby(["source", "variant"]):
            rows.append(dict(threshold=thr, source=src, variant=va, runs_with_any=int(g.bad.sum()), runs=len(g)))
        a, b = any_[any_.variant == "both"].bad.sum(), any_[any_.variant == "none"].bad.sum()
        print("threshold", thr, "both", int(a), "none", int(b), "of 60, Fisher p", round(float(fisher_exact([[a, 60 - a], [b, 60 - b]])[1]), 4), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(P, "severe_absolute.csv"), index=False)

    # Manipulation checks: does each term change what it penalises, and how much do two seeds of one model differ?
    within = main_cells[(main_cells.source == main_cells.target) & (main_cells.rung == "source_clip")]
    names = ["none", "mono_only", "wrong_direction", "both", "pde_only"]
    rises = pd.concat([within[within.variant.isin(names)].pivot_table(index="variant", columns="source", values="mono_violation").add_prefix("own_"),
                       clip[clip.variant.isin(names)].pivot_table(index="variant", columns="source", values="mono_violation").add_prefix("TJU_")], axis=1)
    rises.reset_index().to_csv(os.path.join(P, "rises.csv"), index=False)
    print(rises.round(3).to_string(), flush=True)
    if recs:
        rr = pd.DataFrame(recs)
        fit = rr[(rr.rung == "source_range") & (rr.option == "")].pivot_table(index="variant", columns="source", values="best_valid") * 1e3
        fit = fit.join(within.pivot_table(index="variant", columns="source", values="rmse").add_prefix("own_rmse_"))
        fit.reset_index().to_csv(os.path.join(P, "source_fit.csv"), index=False)
    per_run = s[s.variant.isin(["both", "none"])].groupby(["source", "draw", "seed", "variant"]).rmse.mean().unstack("variant").reset_index()
    rows = []
    for src, g in per_run.groupby("source"):
        pl = {}
        for vn in ("both", "none"):
            pl[vn] = [a - b for _, x in g.groupby("draw") for i, a in enumerate(x[vn].values) for b in x[vn].values[i + 1:]]
        rows.append(dict(source=src, paired_sd_both_minus_none=float((g.both - g.none).std()), same_model_seed_sd_both=float(np.std(pl["both"])), same_model_seed_sd_none=float(np.std(pl["none"]))))
    pd.DataFrame(rows).to_csv(os.path.join(P, "same_model_seeds.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)

    # H5 per source and stratum, log ratio with the planned bootstrap, cell lives, data table, power.
    h = clip[clip.variant == "both"].groupby(["source", "target", "cell"])[["rmse", "oor", "life"]].mean().reset_index()
    rho = [dict(source=a, target=b, cells=len(g), rho=an.partial_spearman(g.oor.values, g.rmse.values, g.life.values)) for (a, b), g in h.groupby(["source", "target"])]
    rho = pd.DataFrame(rho)
    rho.to_csv(os.path.join(P, "h5_strata.csv"), index=False)
    print(rho.round(3).to_string(), "\nby source", {k: round(float(np.average(g.rho, weights=g.cells)), 3) for k, g in rho.groupby("source")}, flush=True)
    d = (np.log(s[s.variant == "both"].set_index(KEYS).rmse) - np.log(s[s.variant == "none"].set_index(KEYS).rmse)).dropna()
    lr = an.hierarchical(d, groups, N)
    print("log ratio with planned bootstrap", {k: round(lr[k], 3) for k in ("estimate", "low", "high", "p")}, flush=True)
    life = t[t.variant == "both"].drop_duplicates(["target", "cell"]).assign(share=lambda f: np.minimum(100, f.rows) / f.rows)
    sc = life[life.scored_rows > 0]
    print("scored cells", len(sc), "first 100 rows at least half of life", int((sc.share >= 0.5).sum()), "under 50 scored rows", int((sc.scored_rows < 50).sum()), "min scored", int(sc.scored_rows.min()), "max", int(sc.scored_rows.max()), flush=True)
    tests = pd.read_csv(os.path.join(O, "tests.csv"))
    tests = tests[(tests.targets == "TJU") & ~tests.test.str.startswith("H5")].assign(se=lambda f: (f.high - f.low) / 3.92, half_width=lambda f: (f.high - f.low) / 2)
    tests = tests.assign(detectable_80pct=lambda f: 2.8 * f.se)
    tests[["test", "estimate", "half_width", "se", "detectable_80pct", "loo_low", "loo_high"]].to_csv(os.path.join(P, "power.csv"), index=False)
    print(tests[["test", "half_width", "detectable_80pct", "loo_low", "loo_high"]].round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
