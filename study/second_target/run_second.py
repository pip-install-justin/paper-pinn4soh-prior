"""Confirmatory runs on SDU, with MICH secondary and a TJU slope check.

Reuses the frozen confirmatory/sweep.py functions and the exploratory fine-tuning code unchanged. Resumable per run.
Reads SDU and MICH labels only from data/*/<cell>.csv, which build_targets.py writes.

Usage: python run_second.py --workers 94 [--tag second_v1]
       python run_second.py --workers 2 --dry --limit 1 --epochs 2 --tag dry
       python run_second.py --check-reference --tag second_v1
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exploratory"))
import explore as ex  # imports confirmatory/sweep.py first, which sets threads before torch loads

import argparse
import copy
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

sw, dn, sd = ex.sw, ex.dn, ex.sd
DATA = os.path.join(HERE, "data")
NETS = ["both", "none", "weight_decay_1e-06"]
FT_FROM = {"both": ["prior", "noprior"], "none": ["noprior", "prior"]}
LABELLED = {"SDU": (20261104, 6), "MICH": (20261105, 3)}
SLOPES = ["voltage slope", "current slope"]
# Test mode only (SECOND_STAND_IN=1): real SDU and MICH features with a synthetic label (nominal capacity falling 0.02% per row).
STAND_IN = os.environ.get("SECOND_STAND_IN") == "1"


def cell_table():
    if STAND_IN:
        c = pd.read_csv(os.path.join(DATA, "cells_features.csv"))
        c["rel"] = c.rel.str.replace(".csv", ".features.csv", regex=False)
        return c
    return pd.read_csv(os.path.join(DATA, "cells_labels.csv"))


def read_target_cell(path, cap):
    if not STAND_IN:
        return sd.read_cell(path)
    df = pd.read_csv(path)
    df[sd.LABEL] = cap * (1 - 0.0002 * np.arange(len(df)))
    df.insert(df.shape[1] - 1, sd.CYCLE, np.arange(len(df)))
    return df.astype(float)


def labelled_cells(target, cells):
    """Fixed before labels: cells with at least 100 rows; for SDU at most one per protocol."""
    seed, n = LABELLED[target]
    rng = np.random.default_rng(seed)
    c = cells[(cells.target == target) & (cells.rows >= dn.SCORE_FROM)].reset_index(drop=True)
    if target == "SDU":
        groups = sorted(c.group.unique())
        pick = rng.choice(groups, n, replace=False)
        names = [rng.choice(sorted(c[c.group == g].cell)) for g in pick]
    else:
        names = rng.choice(sorted(c.cell), n, replace=False).tolist()
    return sorted(names)


def frames_of(entries, new=False):
    frames, cell, cycle, y = [], [], [], []
    for i, (path, cap) in enumerate(entries):
        df = sd.drop_nonfinite(read_target_cell(path, cap) if new else sd.read_cell(path))
        frames.append(df)
        cell.append(np.full(len(df), i)); cycle.append(df[sd.CYCLE].values); y.append(df[sd.LABEL].values / cap)
    return frames, dict(cell=np.concatenate(cell), cycle=np.concatenate(cycle), y=np.concatenate(y).astype(np.float32))


def neutralised(frames, source_frames):
    """Both slope features set to their mean over the source training rows."""
    m = pd.concat(source_frames)[SLOPES].mean()
    out = []
    for df in frames:
        d = df.copy()
        for k in SLOPES:
            d[k] = m[k]
        out.append(d)
    return out


def targets(source_frames):
    """name -> (frames, meta, caps, cell names)."""
    cells = cell_table()
    out = {}
    for t in ("SDU", "MICH"):
        c = cells[cells.target == t].sort_values("cell")
        entries = [(os.path.join(DATA, r), cap) for r, cap in zip(c.rel, c.nominal)]
        frames, meta = frames_of(entries, new=True)
        out[t] = (frames, meta, list(c.nominal), list(c.cell))
        out[f"{t}_noslope"] = (neutralised(frames, source_frames), meta, list(c.nominal), list(c.cell))
    for root, suffix in ((dn.TJU_ROOT, ""), (os.path.join(DATA, "TJU_eq7"), "_eq7")):
        for name, entries in dn.targets(tju_root=root).items():
            if name.startswith("TJU"):
                frames, meta = frames_of(entries)
                out[name + suffix] = (frames, meta, [cap for _, cap in entries], [os.path.basename(p) for p, _ in entries])
    return out


def finetune_all(job, net, tg, lo, hi, folder, epochs, preds):
    """Each labelled SDU and MICH cell, with and without the prior; the prediction for each cell is kept per fine-tune."""
    state = (copy.deepcopy(net.solution_u.state_dict()), copy.deepcopy(net.best_F))
    info, k = {}, 0
    cells = cell_table()
    for t in ("SDU", "MICH"):
        frames, _, caps, names = tg[t]
        xs = [np.clip(sw.scale(df, "source_range", lo, hi), -1, 1).astype(np.float32) for df in frames]
        xall = np.concatenate(xs)
        for name in labelled_cells(t, cells):
            c = names.index(name)
            y = (frames[c][sd.LABEL].values / caps[c]).astype(np.float32)
            for arm in FT_FROM[job["variant"]]:
                k += 1
                alpha, beta = ex.FT_ARMS[arm]
                ft, rec = ex.finetune(state, alpha, beta, xs[c], y, job["seed"] * 100 + k, folder, epochs)
                key = f"ft__{t}__{name}__{arm}"
                preds[key] = sw.predict(ft, xall)
                info[key] = rec
    return info


def job_id(j):
    return f"{j['source']}_d{j['draw']}_s{j['seed']}_{j['variant']}"


def jobs():
    out = []
    for source in ex.ORDER:
        for draw in range(dn.DRAWS):
            for s in range(dn.SEEDS_PER_DRAW):
                common = dict(source=source, draw=draw, seed=dn.seed_of(draw, s))
                out += [dict(common, variant=v, arm="abs_nom") for v in NETS + dn.FEATURE_MODELS]
    return sorted(out, key=lambda j: (ex.ORDER.index(j["source"]), j["variant"] not in FT_FROM, j["variant"] in dn.FEATURE_MODELS))


def run(job, epochs, out):
    t0 = time.time()
    folder = os.path.join(out, "runs", job_id(job))
    os.makedirs(folder, exist_ok=True)
    frames, lo, hi = ex.source_frames(job)
    tg = targets([sd.features(f) for f in frames])
    pred_targets = {name: (f, m) for name, (f, m, _, _) in tg.items()}
    preds = {f"{name}__{k}": v for name, (_, m, _, _) in tg.items() for k, v in m.items()}
    if job["variant"] in dn.FEATURE_MODELS:
        p, info = sw.fit_feature_model(frames, job["source"], "source_range", job["variant"], job["seed"], pred_targets, lo, hi)
        preds.update(p)
    else:
        sw.Net = ex.Logged
        p, info = sw.train_and_predict(frames, job["source"], "source_range", job["variant"], job["seed"], epochs, folder, pred_targets, lo, hi)
        preds.update(p)
        net = ex.Logged.made[-1]
        preds["loss_history"] = np.array(net.history, dtype=np.float32)
        preds["valid_history"] = np.array(net.valids, dtype=np.float32)
        net.close()
        if job["variant"] in FT_FROM:
            info["ft_info"] = finetune_all(job, net, tg, lo, hi, folder, epochs, preds)
    np.savez_compressed(os.path.join(folder, "pred.npz"), **preds)
    return dict(job, id=job_id(job), secs=round(time.time() - t0, 1), epochs=epochs, **info)


def work(args):
    job, epochs, out = args
    torch.set_num_threads(1)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        return dict(ok=True, rec=run(job, epochs, out))
    except Exception:
        return dict(ok=False, id=job_id(job), error=traceback.format_exc())


def check_reference(out):
    """Retrained `both` and `none` TJU predictions (file features) against confirmatory_v1, from exploratory/reference.npz."""
    ref = np.load(os.path.join(ex.HERE, "reference.npz"))
    worst = 0.0
    for rid in ex.REFERENCE:
        source, draw, seed, _, _, variant = rid.split("_")
        path = os.path.join(out, "runs", f"{source}_{draw}_{seed}_{variant}", "pred.npz")
        if not os.path.exists(path):
            print(rid, "not run yet")
            continue
        new = np.load(path)
        for b in ("TJU_1", "TJU_2", "TJU_3"):
            d = float(np.max(np.abs(new[f"{b}__clip"] - ref[f"{rid}__{b}__clip"])))
            worst = max(worst, d)
            print(rid, b, "largest difference", d)
    print("largest difference overall", worst)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="second_v1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--check-reference", action="store_true")
    a = ap.parse_args()
    out = os.path.join(HERE, a.tag)
    if STAND_IN and not a.dry:
        sys.exit("The stand-in labels are for test runs only and need --dry.")
    if a.check_reference:
        sys.exit(0 if check_reference(out) == 0 else 1)
    if not a.dry and (a.epochs != 200 or a.limit):
        sys.exit("Changing epochs or limit needs --dry.")
    os.makedirs(out, exist_ok=True)
    sw.check_environment(out, a.dry)
    jsonl = os.path.join(out, "results.jsonl")
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl) as f:
            done = {r["id"] for r in map(json.loads, f)}
    todo = jobs()
    if a.limit:
        kinds = {}
        for j in todo:
            kinds.setdefault((j["source"], j["variant"]), []).append(j)
        todo = [j for v in kinds.values() for j in v[:a.limit]]
    if a.only:
        todo = [j for j in todo if job_id(j) in a.only.split(",")]
    todo = [j for j in todo if job_id(j) not in done]
    print(f"{len(todo)} runs to do, {len(done)} already done, {a.workers} workers", flush=True)
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = [pool.submit(work, (j, a.epochs, out)) for j in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            failed += not r["ok"]
            with open(os.path.join(out, "results.jsonl" if r["ok"] else "failures.jsonl"), "a") as f:
                f.write(json.dumps(r["rec"] if r["ok"] else r) + "\n")
            print(f"{n}/{len(todo)} {time.time() - t0:.0f}s failed {failed} {r.get('id') or r['rec']['id']}", flush=True)
    print("finished, failed", failed, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
