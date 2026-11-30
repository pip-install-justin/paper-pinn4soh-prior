"""Overview figures: SOH trajectories of every dataset, and the prior's effect across targets.

Reads label files and saved follow-up contrasts only; trains nothing.
Usage: python make_overview_figures.py   (writes overview/figures/*.png and *.pdf)
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RED = os.path.dirname(HERE)
DATA = os.path.join(os.path.dirname(RED), "PINN4SOH", "data")
SD = os.path.join(RED, "second_target")
FU = os.path.join(RED, "followup", "followup_v1", "outputs")
FIG = os.path.join(HERE, "figures")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
SOURCE = {"XJTU": (C1, "o"), "MIT": (C2, "s"), "HUST": (C3, "^")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"{name}.png"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def soh(path, nominal):
    return pd.read_csv(path)["capacity"].to_numpy() / nominal


def trajectories():
    st = pd.read_csv(os.path.join(SD, "outputs", "sdu_structure.csv")).set_index("battery_id")
    panels = []  # (title, [(soh, colour)], legend)
    panels.append(("XJTU (NCM523, 2.0 Ah)", [(soh(p, 2.0), C1) for p in sorted(glob.glob(os.path.join(DATA, "XJTU data", "*.csv")))], None))
    panels.append(("MIT (LFP, 1.1 Ah)", [(soh(p, 1.1), C2) for p in sorted(glob.glob(os.path.join(DATA, "MIT data", "*", "*.csv")))], None))
    panels.append(("HUST (LFP, 1.1 Ah)", [(soh(p, 1.1), C3) for p in sorted(glob.glob(os.path.join(DATA, "HUST data", "*.csv")))], None))
    temp = {"25": C1, "35": C3, "45": C2}
    for i, (folder, nom, title) in enumerate([("Dataset_1_NCA_battery", 3.5, "TJU 1 (NCA, 3.5 Ah)"), ("Dataset_2_NCM_battery", 3.5, "TJU 2 (NCM, 3.5 Ah)"),
                                              ("Dataset_3_NCM_NCA_battery", 2.5, "TJU 3 (blend, 2.5 Ah)")]):
        lines = [(soh(p, nom), temp[os.path.basename(p)[2:4]]) for p in sorted(glob.glob(os.path.join(DATA, "TJU data", folder, "*.csv")))]
        panels.append((title, lines, [("25 °C", C1), ("35 °C", C3), ("45 °C", C2)] if i == 0 else None))
    sdu = []
    for p in sorted(glob.glob(os.path.join(SD, "data", "SDU", "SDU_*.csv"))):
        m = re.fullmatch(r"SDU_(\d+)\.csv", os.path.basename(p))
        if m:
            v = st.loc[int(m.group(1)), "v_end"] if int(m.group(1)) in st.index else 4.2
            sdu.append((soh(p, 2.4), C2 if v > 4.25 else C1))
    panels.append(("SDU (NCM523, 2.4 Ah)", sdu, [("Charged to 4.2 V", C1), ("Charged to 4.3 V", C2)]))
    mich = [(soh(p, 2.36), C2 if "_45C_" in os.path.basename(p) else C1)
            for p in sorted(glob.glob(os.path.join(SD, "data", "MICH", "*.csv"))) if not p.endswith(".features.csv")]
    panels.append(("MICH (NCM111 pouch, 2.36 Ah)", mich, [("25 °C", C1), ("45 °C", C2)]))

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharey=True)
    for ax, (title, lines, legend) in zip(axes.ravel(), panels):
        for y, col in lines:
            ax.plot(range(1, len(y) + 1), y, color=col, lw=0.5, alpha=0.6)
        ax.axhline(0.8, color=MUTED, lw=0.6, ls=":")
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_ylim(0.0, 1.15)
        if legend:
            ax.legend(handles=[plt.Line2D([], [], color=c, lw=1.2, label=l) for l, c in legend], loc="lower left", frameon=False, fontsize=6, handlelength=1.2)
    for ax in axes[1]:
        ax.set_xlabel("Row (cycle) in file")
    for ax in axes[:, 0]:
        ax.set_ylabel("SOH (capacity / nominal)")
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    save(fig, "fig1_trajectories")


def summary():
    c = pd.read_csv(os.path.join(FU, "contrasts.csv"))

    def row(prefix, targets, metric):
        r = c[c.label.str.startswith(prefix) & (c.targets == targets) & (c.metric == metric)]
        assert len(r) == 1, (prefix, targets, metric)
        return r.iloc[0]

    tju = "TJU_1+TJU_2+TJU_3"
    own = "XJTU+MIT+HUST"
    panels = [
        ("a  No target labels, code's weights", [("Own test cells", row("PC1", own, "rmse_from100")), ("TJU", row("Z0", tju, "rmse_from100")),
                                                  ("SDU", row("Z0", "SDU", "rmse")), ("MICH", row("Z0", "MICH", "rmse"))]),
        ("b  No target labels, supplement's weights", [("Own test cells", row("PC2", own, "rmse_from100")), ("TJU", row("Z1", tju, "rmse_from100")),
                                                        ("SDU", row("Z1", "SDU", "rmse")), ("MICH", row("Z1", "MICH", "rmse"))]),
        ("c  Fine-tuned on one target cell", [("TJU", row("FT1", tju, "rmse_from100")), ("SDU", row("FT1", "SDU", "rmse")), ("MICH", row("FT1", "MICH", "rmse"))]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
    for ax, (title, rows) in zip(axes, panels):
        ax.axvspan(-0.005, 0.005, color=GRID, lw=0, zorder=0)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        for i, (label, r) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.plot([r.low, r.high], [y, y], color=INK, lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(r.estimate, y, "D", color=INK, ms=4.5, zorder=4)
            for s, (col, m) in SOURCE.items():
                ax.plot(r[f"est_{s}"], y - 0.25, m, color=col, ms=4, mec="white", mew=0.5, zorder=3)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([l for l, _ in rows][::-1], color=INK)
        ax.set_ylim(-0.7, 3.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    axes[1].set_xlabel("Prior − no prior, SOH RMSE (negative favours the prior)")
    handles = [plt.Line2D([], [], marker="D", color=INK, ms=4.5, lw=1.4, label="Pooled, 95% interval")]
    handles += [plt.Line2D([], [], marker=m, color=col, ms=4, lw=0, label=f"From {s}") for s, (col, m) in SOURCE.items()]
    handles += [plt.Rectangle((0, 0), 1, 1, color=GRID, label="±0.005")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_prior_effect_summary")


if __name__ == "__main__":
    trajectories()
    summary()
