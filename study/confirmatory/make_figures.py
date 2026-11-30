"""Figures from the main test's outputs. Example cells are chosen by a fixed rule, so none is hand-picked.

Usage: python make_figures.py   (writes confirmatory_v1/figures/*.png and *.pdf)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "confirmatory_v1")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SOURCE = {"XJTU": ("#2a78d6", "o"), "MIT": ("#eb6834", "s"), "HUST": ("#1baf7a", "^")}
SERIES = {"truth": (INK, "-", 1.6), "both": ("#2a78d6", "-", 1.3), "none": ("#eb6834", "--", 1.3), "rf": ("#1baf7a", ":", 1.5)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"{name}.png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def forest():
    t = pd.read_csv(os.path.join(OUT, "tests.csv"))
    t = t[t.targets == "TJU"].set_index("test")
    rows = [("H1 `both` − `none`", "H1 both vs none"), ("H2 full life − clipped", "H2 full_life vs clipped, both"), ("H3 `both` − chosen baseline", "H3 both vs baseline chosen on source validation"),
            ("H3b `both` − best baseline on target", "H3b both vs best baseline on target"), ("H4a `mono_only` − `wrong_direction`", "H4a pairwise term: mono_only vs wrong_direction"),
            ("H4b `both` − `mono_only`", "H4b PDE term: both vs mono_only"), ("H4c `both` − `weight_decay`", "H4c both vs weight_decay"), ("H4c `both` − `smooth_generic`", "H4c both vs smooth_generic")]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.axvspan(-0.005, 0.005, color=GRID, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
    for i, (label, key) in enumerate(rows):
        y = len(rows) - 1 - i
        r = t.loc[key]
        ax.plot([r.low, r.high], [y, y], color=INK, lw=1.4, solid_capstyle="round", zorder=2)
        ax.plot(r.estimate, y, "D", color=INK, ms=5, zorder=4)
        for s, (c, m) in SOURCE.items():
            ax.plot(r[f"est_{s}"], y - 0.25, m, color=c, ms=4.5, mec="white", mew=0.5, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0].replace("`", "") for r in rows][::-1], color=INK)
    ax.set_ylim(-0.7, len(rows) - 0.4)
    ax.set_xlabel("Difference in SOH RMSE on TJU (negative favours the first term)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], marker="D", color=INK, ms=5, lw=1.4, label="Pooled, 95% interval")]
    handles += [plt.Line2D([], [], marker=m, color=c, ms=4.5, lw=0, label=f"From {s}") for s, (c, m) in SOURCE.items()]
    handles += [plt.Rectangle((0, 0), 1, 1, color=GRID, label="±0.005 margin")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.32, 1.13), ncol=5, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=0.9)
    save(fig, "fig1_primary_contrasts")


def models():
    c = pd.read_csv(os.path.join(OUT, "cells.csv"), low_memory=False)
    c = c[c.target.str.startswith("TJU") & c.option.isna() & (c.rung == "source_clip")]
    order = c.groupby("variant").rmse.mean().sort_values().index.tolist()
    order = [v for v in order if v != "copy_u_t"]  # Identical to mono_only.
    means = c.pivot_table(index="variant", columns="source", values=["rmse", "tracking_r"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, metric, label in zip(axes, ("rmse", "tracking_r"), ("SOH RMSE on TJU (lower is better)", "Within-cell correlation with true SOH (higher is better)")):
        for i, v in enumerate(order[::-1]):
            vals = [means.loc[v, (metric, s)] for s in SOURCE]
            ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=1.4, zorder=1)
            for s, (col, m) in SOURCE.items():
                ax.plot(means.loc[v, (metric, s)], i, m, color=col, ms=5, mec="white", mew=0.5, zorder=3)
            ax.plot(c[c.variant == v][metric].mean(), i, "|", color=INK, ms=9, mew=1.5, zorder=4)
        ax.set_xlabel(label, fontsize=7.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order[::-1], color=INK)
    axes[0].tick_params(axis="y", length=0)
    axes[0].spines["left"].set_visible(False)
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker=m, color=col, ms=5, lw=0, label=f"From {s}") for s, (col, m) in SOURCE.items()]
    handles += [plt.Line2D([], [], marker="|", color=INK, ms=9, mew=1.5, lw=0, label="Mean of the three")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97), fontsize=7.5)
    save(fig, "fig2_models")


def examples():
    """The cell with the median number of scored rows in each TJU batch, averaged over all 20 runs per source."""
    with open(os.path.join(ROOT, "results.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    batches = ("TJU_1", "TJU_2", "TJU_3")
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 5.2), sharex="row", sharey=True, gridspec_kw={"hspace": 0.32, "wspace": 0.13})
    for col, source in enumerate(SOURCE):
        meta = np.load(os.path.join(ROOT, "meta", f"{source}_d0_main.npz"))
        for row, b in enumerate(batches):
            cell, cycle, y = meta[f"{b}__cell"], meta[f"{b}__cycle"], meta[f"{b}__y"]
            scored = {k: int(((cell == k) & (cycle >= 100)).sum()) for k in np.unique(cell)}
            ids = sorted((k for k in scored if scored[k] > 0), key=lambda k: (scored[k], k))
            pick = ids[len(ids) // 2]
            i = (cell == pick) & (cycle >= 100)
            ax = axes[row, col]
            ax.plot(cycle[i], y[i], color=SERIES["truth"][0], ls=SERIES["truth"][1], lw=SERIES["truth"][2], label="True SOH", zorder=5)
            for v, label in (("both", "both (prior)"), ("none", "none (no prior)"), ("rf", "random forest")):
                runs = [r for r in recs if r["source"] == source and r["rung"] == "source_range" and r["variant"] == v and not r["option"]]
                p = np.mean([np.load(os.path.join(ROOT, "runs", r["id"], "pred.npz"))[f"{b}__clip"][i] for r in runs], axis=0)
                ax.plot(cycle[i], p, color=SERIES[v][0], ls=SERIES[v][1], lw=SERIES[v][2], label=label)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(f"From {source}", fontsize=8, color=INK)
            if col == 0:
                ax.set_ylabel(f"{b.replace('_', ' batch ')}\nSOH", fontsize=7.5)
            if row == 2:
                ax.set_xlabel("Row")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97), fontsize=7.5)
    save(fig, "fig3_example_cells")


def level_and_rungs():
    """Post hoc. Left: each model's early error and missed fall. Right: error after an offset from 100 labelled rows, at each scaling."""
    lv = pd.read_csv(os.path.join(OUT, "posthoc", "level_shape.csv")).set_index("variant")
    names = {"flat_early": "flat line, true early level", "both": "both", "none": "none", "wrong_direction": "wrong_direction", "rf": "random forest", "smooth_generic": "smooth_generic", "weight_decay": "weight_decay", "chosen": "chosen curve"}
    order = [v for v in lv.index if v in names][::-1]
    c = pd.read_csv(os.path.join(OUT, "cells.csv"), low_memory=False)
    c = c[c.target.str.startswith("TJU") & c.option.isna()]
    rungs = [("source_clip", "Clipped"), ("first_k_10", "k=10"), ("first_k_25", "k=25"), ("first_k_50", "k=50"), ("first_k_100", "k=100"), ("full_life", "Full life")]
    curve = pd.read_csv(os.path.join(OUT, "baselines.csv"))
    curve = curve[curve.target.str.startswith("TJU")].chosen_offset.mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"wspace": 0.42})
    for i, v in enumerate(order):
        a.plot([lv.abs_early_error[v], lv.missed_fall[v]], [i, i], color=GRID, lw=1.4, zorder=1)
        a.plot(lv.abs_early_error[v], i, "o", color=SERIES["both"][0], ms=5, mec="white", mew=0.5, zorder=3)
        a.plot(lv.missed_fall[v], i, "s", color=SERIES["none"][0], ms=5, mec="white", mew=0.5, zorder=3)
    a.set_yticks(range(len(order)))
    a.set_yticklabels([names[v] for v in order], color=INK)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlim(left=0)
    a.set_xlabel("SOH, mean per cell, TJU, clipped inputs")
    a.grid(axis="x", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    a.legend(handles=[plt.Line2D([], [], marker="o", color=SERIES["both"][0], ms=5, lw=0, label="Absolute early error"), plt.Line2D([], [], marker="s", color=SERIES["none"][0], ms=5, lw=0, label="Missed fall")],
             loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=2, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=0.8)
    x = range(len(rungs))
    for v, marker in (("both", "o"), ("none", "s")):
        y = [c[(c.rung == r) & (c.variant == v)].rmse_offset.mean() for r, _ in rungs]
        b.plot(x, y, color=SERIES[v][0], ls=SERIES[v][1], lw=SERIES[v][2], marker=marker, ms=4.5, mec="white", mew=0.5, label=v)
    b.axhline(curve, color=INK, lw=1, ls=":", label="Chosen curve")
    b.axhline(lv.offset_100["flat_early"], color=MUTED, lw=1, ls="-.", label="Flat line")
    b.set_xticks(list(x))
    b.set_xticklabels([n for _, n in rungs], fontsize=7)
    b.set_ylim(bottom=0)
    b.set_xlabel("How inputs were scaled")
    b.set_ylabel("RMSE with offset from first 100 rows", fontsize=7.5)
    b.grid(axis="y", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=0.8)
    save(fig, "fig4_error_parts_and_rungs")


if __name__ == "__main__":
    forest()
    models()
    examples()
    level_and_rungs()
    print("written to", FIG)
