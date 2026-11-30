"""Builds per-cell PINN4SOH feature files for SDU and MICH, and TJU files with Eq. 7 slopes.

Stage `features` never loads a capacity or energy column, and also writes the TJU files (run tju_feature_check.py first).
Stage `labels` reads discharge capacity; it writes the final per-cell CSVs (16 features, then capacity in Ah) used by
the run.

Usage: python build_targets.py features SDU_ZIP MICH_ZIP
       python build_targets.py labels SDU_ZIP MICH_ZIP
"""
import io
import os
import pickle
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "foundations"))
import features as ft
import sohdata as sd

DATA = os.path.join(HERE, "data")
NOMINAL = {"SDU": 2.4, "MICH": 2.36}
DIAG_A, DIAG_TOL = 0.48, 0.03
TOP_TOL = 0.015
SDU_FEATURE_COLS = ["Test_Time(s)", "Cycle_Index", "Current(A)", "Voltage(V)", "Charge_Capacity(Ah)",
                    "Battery_ID", "Protocol_ID"]


class Safe(pickle.Unpickler):
    """BatteryLife pickles hold only dicts and lists; anything else is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def charge_masks(v, i, v_end):
    """Charge samples split at the first one within TOP_TOL of the cut-off: before it CC, from it CV."""
    ch = i > 0.02
    idx = np.flatnonzero(ch)
    cc, cv = np.zeros(len(v), bool), np.zeros(len(v), bool)
    top = idx[v[idx] >= v_end - TOP_TOL]
    if len(top) == 0:
        return cc, cv, False
    cc[idx[idx < top[0]]] = True
    cv[idx[idx >= top[0]]] = True
    return cc, cv, True


def cut_off(v_max):
    """The protocol's charge cut-off: SDU uses 4.2 V or 4.3 V, MICH 4.2 V."""
    return 4.3 if v_max >= 4.25 else 4.2


def sdu_cells(zpath, labels):
    cols = SDU_FEATURE_COLS + (["Discharge_Capacity(Ah)"] if labels else [])
    with zipfile.ZipFile(zpath) as z:
        for name in sorted((n for n in z.namelist() if n.endswith(".csv")), key=lambda s: int(s.split(".")[0])):
            d = pd.read_csv(io.TextIOWrapper(z.open(name)), usecols=cols)
            bid, pid = int(d.Battery_ID.iloc[0]), int(d.Protocol_ID.iloc[0])
            v_end = cut_off(d.loc[d["Current(A)"] > 0.02, "Voltage(V)"].quantile(0.99))
            cycles = list(d.groupby("Cycle_Index", sort=True))
            dis_a = np.array([-c.loc[c["Current(A)"] < -0.02, "Current(A)"].mean() for _, c in cycles])
            is_diag = np.abs(dis_a - DIAG_A) <= DIAG_TOL
            if np.nanmedian(np.abs(dis_a - DIAG_A)) <= DIAG_TOL:
                is_diag[:] = False  # protocol 14 cycles at 0.2C itself, so its cycles cannot be told apart
            rows, kept_cycles = [], []
            for (cyc, c), diag in zip(cycles, is_diag):
                if diag:
                    continue
                i = c["Current(A)"].to_numpy(float)
                t, v = c["Test_Time(s)"].to_numpy(float), c["Voltage(V)"].to_numpy(float)
                cc, cv, reached = charge_masks(v, i, v_end)
                if not reached:
                    continue
                f = ft.cycle_features(t, v, i, c["Charge_Capacity(Ah)"].to_numpy(float), cc, cv, v_end)
                if not np.isfinite(f).all():
                    continue
                if labels:
                    f = f + [float(c["Discharge_Capacity(Ah)"].max())]
                rows.append(f)
                kept_cycles.append(int(cyc))
            yield f"SDU_{bid}", dict(target="SDU", group=f"P{pid}", battery_id=bid, protocol_id=pid, file=name,
                                     v_end=v_end, cycles=d.Cycle_Index.nunique()), rows, kept_cycles


def mich_cells(zpath, labels):
    with zipfile.ZipFile(zpath) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".pkl")):
            d = Safe(z.open(name)).load()
            cell = name.split("/")[-1][:-4]
            parts = cell.split("_")  # MICH_<formation><n>_pouch_NMC_<T>C_...
            group = f"{''.join(ch for ch in parts[1] if not ch.isdigit())}_{parts[4]}"
            rows, kept_cycles = [], []
            for c in d["cycle_data"]:
                t, v, i = (np.asarray(c[k], float) for k in ("time_in_s", "voltage_in_V", "current_in_A"))
                cc, cv, reached = charge_masks(v, i, 4.2)
                if not reached:
                    continue
                f = ft.cycle_features(t, v, i, np.asarray(c["charge_capacity_in_Ah"], float), cc, cv, 4.2)
                if not np.isfinite(f).all():
                    continue
                if labels:
                    f = f + [float(max(c["discharge_capacity_in_Ah"]))]
                rows.append(f)
                kept_cycles.append(int(c["cycle_number"]))
            yield cell, dict(target="MICH", group=group, file=name, v_end=4.2, cycles=len(d["cycle_data"])), rows, kept_cycles


def tju_eq7():
    """PINN4SOH TJU files with both slopes replaced by Eq. 7 values recomputed from raw data."""
    ours = pd.read_csv(os.path.join(HERE, "outputs", "tju_feature_rows.csv.gz"))
    for (batch, fname), g in ours.groupby(["batch", "file"]):
        df = pd.read_csv(os.path.join(sd.DATA, "TJU data", batch, fname))
        g = g.sort_values("row")
        assert len(g) == len(df) and (g.row.values == np.arange(len(df))).all(), (batch, fname)
        for k in ("voltage slope", "current slope"):
            df[k] = g[k].values
        os.makedirs(os.path.join(DATA, "TJU_eq7", batch), exist_ok=True)
        df.to_csv(os.path.join(DATA, "TJU_eq7", batch, fname), index=False)


def main(stage, sdu_zip, mich_zip):
    labels = stage == "labels"
    os.makedirs(DATA, exist_ok=True)
    index = []
    for gen in (sdu_cells(sdu_zip, labels), mich_cells(mich_zip, labels)):
        for cell, meta, rows, kept in gen:
            cols = ft.NAMES + ([sd.LABEL] if labels else [])
            df = pd.DataFrame(rows, columns=cols)
            sub = os.path.join(DATA, meta["target"])
            os.makedirs(sub, exist_ok=True)
            df.to_csv(os.path.join(sub, f"{cell}{'' if labels else '.features'}.csv"), index=False)
            index.append(dict(cell=cell, rel=os.path.join(meta["target"], f"{cell}.csv"), rows=len(df),
                              first_cycle=kept[0] if kept else -1, last_cycle=kept[-1] if kept else -1,
                              nominal=NOMINAL[meta["target"]], **meta))
            print(cell, meta["group"], len(df), flush=True)
    pd.DataFrame(index).to_csv(os.path.join(DATA, f"cells_{stage}.csv"), index=False)
    if not labels:
        tju_eq7()


if __name__ == "__main__":
    main(*sys.argv[1:4])
