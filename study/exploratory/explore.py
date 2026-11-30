"""Exploratory follow-up runs on TJU, after the confirmatory results were read. Decides no planned verdict.

Reuses the frozen confirmatory/sweep.py functions unchanged and adds arms around them: fine-tuning, normalised inputs,
relative SOH, tuned generic regularisers and logged loss terms. Resumable per run, like sweep.py.

Usage: python explore.py --workers 90 [--tag explore_v1] [--only XJTU_d0_s1001_abs_nom_both_ft,...]
       python explore.py --workers 2 --dry --limit 2 --epochs 2 --tag dry
       python explore.py --check-reference --tag explore_v1
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "confirmatory"))
import sweep as sw  # sets one thread per run before torch loads

import argparse
import copy
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

import controls
import design as dn
from pilot import mkargs, sd, seed_all

ORDER = ["HUST", "MIT", "XJTU"]  # slowest first, so the run does not end on a long tail
VCUT = {"XJTU": 4.2, "MIT": 3.6, "HUST": 3.6, "TJU": 4.2}
ARMS = {"abs_nom": (False, False), "abs_rel": (False, True), "norm_nom": (True, False), "norm_rel": (True, True)}
REG = {"weight_decay_1e-06": (0.0, 0.0, "down", True, False, 1e-6),
       "weight_decay_1e-05": (0.0, 0.0, "down", True, False, 1e-5),
       "weight_decay_3e-05": (0.0, 0.0, "down", True, False, 3e-5),
       "smooth_generic_0.002": (0.0, 0.002, "smooth", True, False, 0.0),
       "smooth_generic_0.01": (0.0, 0.01, "smooth", True, False, 0.0),
       "smooth_generic_0.05": (0.0, 0.05, "smooth", True, False, 0.0)}
controls.VARIANTS.update(REG)
LABELLED_SEED = 20261103
LABELLED_PER_BATCH = 3
FT_LR, FT_BATCH, FT_EPOCHS, FT_PATIENCE = 0.002, 128, 200, 10
FT_ARMS = {"prior": (0.7, 0.2), "noprior": (0.0, 0.0)}
REFERENCE = ["XJTU_d0_s1001_source_range_both", "XJTU_d0_s1001_source_range_none",
             "MIT_d1_s1005_source_range_both", "HUST_d2_s1009_source_range_none"]


def normalise(df, cap, vcut):
    """Rescales each row from its own values only. The constant-current rate is read from the row itself."""
    d = df.copy()
    rate = d["CC Q"] * 3600 / d["CC charge time"] / cap
    d["voltage mean"] = (d["voltage mean"] - (vcut - 0.2)) / 0.2
    d["voltage std"] = d["voltage std"] / 0.2
    d["voltage slope"] = d["voltage slope"] * 3600 / rate / 0.2
    d["CC Q"] = d["CC Q"] / cap
    d["CC charge time"] = rate
    d["current mean"] = d["current mean"] / cap
    d["current std"] = d["current std"] / cap
    d["CV Q"] = d["CV Q"] / cap
    d["CV charge time"] = d["CV charge time"] * rate / 3600
    d["current slope"] = d["current slope"] * 3600 / rate / cap
    return sd.drop_nonfinite(d)


def relative(df, cap):
    """Capacity rescaled so that capacity / cap is SOH against the cell's first row."""
    d = df.copy()
    d[sd.LABEL] = d[sd.LABEL] * cap / d[sd.LABEL].iloc[0]
    return d


def transform(df, arm, cap, vcut):
    norm, rel = ARMS[arm]
    if norm:
        df = normalise(df, cap, vcut)
    return relative(df, cap) if rel else df


def source_frames(job):
    frames = [transform(sd.upstream_filter(sd.read_cell(r)), job["arm"], sd.NOMINAL[job["source"]], VCUT[job["source"]])
              for r in dn.draw_cells(job["source"], job["draw"])]
    return (frames, *sd.fit_range([sd.features(f) for f in frames]))


def tju_targets(arm):
    """TJU only, with each frame transformed like the sources. Rows stand alone, as in sweep.load_target."""
    out = {}
    for name, entries in dn.targets().items():
        if not name.startswith("TJU"):
            continue
        frames, cell, cycle, y = [], [], [], []
        for i, (rel, cap) in enumerate(entries):
            df = transform(sd.drop_nonfinite(sd.read_cell(rel)), arm, cap, VCUT["TJU"])
            frames.append(df)
            cell.append(np.full(len(df), i)); cycle.append(df[sd.CYCLE].values); y.append(df[sd.LABEL].values / cap)
        out[name] = (frames, dict(cell=np.concatenate(cell), cycle=np.concatenate(cycle), y=np.concatenate(y).astype(np.float32)),
                     [cap for _, cap in entries])
    return out


def labelled_cells(name, frames):
    """Fixed per batch: cells with at least 100 rows, drawn once."""
    ok = [i for i, f in enumerate(frames) if len(f) >= dn.SCORE_FROM]
    rng = np.random.default_rng([LABELLED_SEED, int(name[-1])])
    return sorted(rng.choice(ok, LABELLED_PER_BATCH, replace=False).tolist())


class Logged(sw.Net):
    """Records loss terms and validation MSE per epoch, and keeps the dynamics network from the best epoch.

    Adds no random numbers, so a run matches sweep.py for the same seed."""

    made = []

    def __init__(self, args):
        super().__init__(args)
        self.history, self.valids = [], []
        Logged.made.append(self)

    def train_one_epoch(self, epoch, dataloader):
        out = super().train_one_epoch(epoch, dataloader)
        self.history.append(out)
        return out

    def Valid(self, loader):
        v = super().Valid(loader)
        self.valids.append(v)
        return v

    def Test(self, loader):
        out = super().Test(loader)
        self.best_F = copy.deepcopy(self.dynamical_F.state_dict())
        return out

    def close(self):
        for h in list(self.logger.handlers):
            h.close()
            self.logger.removeHandler(h)


def finetune(state, alpha, beta, x, y, seed, folder, epochs):
    """Upstream adaptation: freeze the dynamics network and fine-tune the solution network on one labelled cell."""
    seed_all(seed)
    net = Logged(mkargs(alpha, beta, folder, epochs))
    if state is not None:
        net.solution_u.load_state_dict(state[0])
        net.dynamical_F.load_state_dict(state[1])
    for p in net.dynamical_F.parameters():
        p.requires_grad = False
    net.optimizer1 = torch.optim.Adam(net.solution_u.parameters(), lr=FT_LR)
    s = train_test_split(x[:-1], x[1:], y[:-1], y[1:], test_size=0.2, random_state=420)
    t = torch.from_numpy
    ds_of = lambda p: TensorDataset(t(p[0]), t(p[1]), t(p[2]).view(-1, 1), t(p[3]).view(-1, 1))
    train = DataLoader(ds_of(s[0::2]), batch_size=FT_BATCH, shuffle=True)
    valid = DataLoader(ds_of(s[1::2]), batch_size=FT_BATCH, shuffle=False)
    best, best_state, wait = np.inf, copy.deepcopy(net.solution_u.state_dict()), 0
    for e in range(1, epochs + 1):
        net.train_one_epoch(e, train)
        v = net.Valid(valid)
        if v < best:
            best, best_state, wait = v, copy.deepcopy(net.solution_u.state_dict()), 0
        else:
            wait += 1
            if wait > FT_PATIENCE:
                break
    net.solution_u.load_state_dict(best_state)
    net.close()
    return net, dict(epochs=e, best_valid=float(best), first_valid=float(net.valids[0]))


def finetune_all(job, net, targets, lo, hi, folder, epochs, preds):
    """Every labelled cell of every batch, with and without the prior, and from scratch in `both` runs."""
    state = (copy.deepcopy(net.solution_u.state_dict()), copy.deepcopy(net.best_F))
    info, k = {}, 0
    starts = [("pre", state)] + ([("scratch", None)] if job["variant"] == "both" else [])
    for name, (frames, meta, caps) in targets.items():
        xs = [np.clip(sw.scale(df, "source_range", lo, hi), -1, 1).astype(np.float32) for df in frames]
        xall = np.concatenate(xs)
        for c in labelled_cells(name, frames):
            y = (frames[c][sd.LABEL].values / caps[c]).astype(np.float32)
            for start, st in starts:
                for arm, (alpha, beta) in FT_ARMS.items():
                    k += 1
                    ft, rec = finetune(st, alpha, beta, xs[c], y, job["seed"] * 100 + k, folder, epochs)
                    key = f"ft__{name}__{c}__{start}_{arm}"
                    preds[key] = sw.predict(ft, xall)
                    info[key] = rec
    return info


def job_id(j):
    return f"{j['source']}_d{j['draw']}_s{j['seed']}_{j['arm']}_{j['variant']}" + ("_ft" if j["ft"] else "")


def jobs():
    out = []
    for source in ORDER:
        for draw in range(dn.DRAWS):
            for s in range(dn.SEEDS_PER_DRAW):
                common = dict(source=source, draw=draw, seed=dn.seed_of(draw, s))
                out += [dict(common, arm="abs_nom", variant=v, ft=True) for v in dn.MAIN]
                out += [dict(common, arm=a, variant=v, ft=False) for a in ARMS if a != "abs_nom" for v in dn.MAIN + ["rf"]]
                out += [dict(common, arm="abs_nom", variant=v, ft=False) for v in REG]
    # Longest first: fine-tuning runs, then networks, then forests.
    return sorted(out, key=lambda j: (ORDER.index(j["source"]), not j["ft"], j["variant"] == "rf"))


def run(job, epochs, out):
    t0 = time.time()
    folder = os.path.join(out, "runs", job_id(job))
    os.makedirs(folder, exist_ok=True)
    frames, lo, hi = source_frames(job)
    targets = tju_targets(job["arm"])
    pred_targets = {name: (f, m) for name, (f, m, _) in targets.items()}
    preds = {}
    for name, (_, meta, _) in targets.items():
        for k, v in meta.items():
            preds[f"{name}__{k}"] = v
    if job["variant"] in dn.FEATURE_MODELS:
        p, info = sw.fit_feature_model(frames, job["source"], "source_range", job["variant"], job["seed"], pred_targets, lo, hi)
        preds.update(p)
    else:
        sw.Net = Logged
        p, info = sw.train_and_predict(frames, job["source"], "source_range", job["variant"], job["seed"], epochs, folder, pred_targets, lo, hi)
        preds.update(p)
        net = Logged.made[-1]
        preds["loss_history"] = np.array(net.history, dtype=np.float32)
        preds["valid_history"] = np.array(net.valids, dtype=np.float32)
        net.close()
        if job["ft"]:
            info["ft_info"] = finetune_all(job, net, targets, lo, hi, folder, epochs, preds)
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
    """Retrained abs_nom runs against the confirmatory predictions, from reference.npz (built from the confirmatory predictions; not included)."""
    ref = np.load(os.path.join(HERE, "reference.npz"))
    worst = 0.0
    for rid in REFERENCE:
        source, draw, seed, _, _, variant = rid.split("_")
        path = os.path.join(out, "runs", f"{source}_{draw}_{seed}_abs_nom_{variant}_ft", "pred.npz")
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
    ap.add_argument("--tag", default="explore_v1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--check-reference", action="store_true")
    a = ap.parse_args()
    out = os.path.join(HERE, a.tag)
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
        # The first jobs of each kind, from each source.
        kinds = {}
        for j in todo:
            kinds.setdefault((j["source"], j["arm"], j["variant"], j["ft"]), []).append(j)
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
