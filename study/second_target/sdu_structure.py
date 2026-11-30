"""Label-free structural check of the raw SDU primary-use files (Zenodo record 14859405).

Never loads Discharge_Capacity, Discharge_Energy or Charge_Energy. Per cell and protocol it reports cycle counts,
the share of diagnostic cycles (mean discharge current near -0.48 A, i.e. 0.2C), charge currents, the charge
cut-off voltage, the end-of-charge current and the sampling density in PINN4SOH's two feature windows.
Writes outputs/sdu_structure.csv. Usage: python sdu_structure.py Primary_use_phase.zip
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["Test_Time(s)", "Cycle_Index", "Step_Index", "Current(A)", "Voltage(V)", "Battery_ID", "Protocol_ID"]


def cycle_info(c):
    t, i, v = (c[k].to_numpy(float) for k in ("Test_Time(s)", "Current(A)", "Voltage(V)"))
    out = {"n": len(t)}
    ch = i > 0.02
    dis = i < -0.02
    out["i_dis"] = float(-i[dis].mean()) if dis.any() else np.nan
    if ch.sum() < 3:
        return out
    tc, ic, vc = t[ch], i[ch], v[ch]
    v_end = round(float(vc.max()), 2)
    top = np.flatnonzero(vc >= v_end - 0.015)
    k = top[0]
    out.update(v_end=v_end, i_cc=float(np.median(ic[:k])) if k else np.nan, i_end=float(ic[-1]),
               cc_win_n=int((vc[:k] >= v_end - 0.2).sum()),
               cv_win_n=int(((ic[k:] >= 0.1) & (ic[k:] <= 0.5)).sum()),
               dt=float(np.median(np.diff(tc))), cv_to_0p1=bool(ic[k:].min() <= 0.105),
               charge_steps=len(np.unique(c["Step_Index"].to_numpy()[ch])))
    return out


def main(zpath):
    rows = []
    with zipfile.ZipFile(zpath) as z:
        for name in sorted((n for n in z.namelist() if n.endswith(".csv")), key=lambda s: int(s.split(".")[0])):
            d = pd.read_csv(io.TextIOWrapper(z.open(name)), usecols=COLS)
            info = pd.DataFrame([cycle_info(c) for _, c in d.groupby("Cycle_Index")])
            diag = (info.i_dis - 0.48).abs() <= 0.03
            reg = info[~diag]

            def med(s):
                return float(s.median()) if s.notna().any() else np.nan

            rows.append({
                "file": name, "battery_id": d.Battery_ID.iloc[0], "protocol_id": d.Protocol_ID.iloc[0],
                "n_battery_ids": d.Battery_ID.nunique(), "n_protocol_ids": d.Protocol_ID.nunique(),
                "cycles": len(info), "diagnostic": int(diag.sum()), "regular": len(reg),
                "reg_i_cc_A": med(reg.i_cc), "reg_i_dis_A": med(reg.i_dis), "diag_i_cc_A": med(info[diag].i_cc),
                "v_end": med(reg.v_end), "v_end_values": "|".join(map(str, sorted(reg.v_end.dropna().unique()))),
                "i_end_A": med(reg.i_end), "dt_s": med(reg.dt), "cc_win_n": med(reg.cc_win_n),
                "cv_win_n": med(reg.cv_win_n), "share_cv_to_0p1": float(reg.cv_to_0p1.fillna(False).mean()),
                "charge_steps": med(reg.charge_steps), "share_no_charge": float(reg.v_end.isna().mean()),
            })
            print(rows[-1]["file"], rows[-1]["battery_id"], rows[-1]["protocol_id"], rows[-1]["cycles"], flush=True)
    out = os.path.join(HERE, "outputs", "sdu_structure.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
