"""Exploratory pilot: information ladder and input coverage. Not confirmatory, and not citable as a final result.

Rungs (how much a deployed model is allowed to know about a target cell's inputs):
  source_range  bounds from source training cells only (also scored with inputs clipped to [-1, 1])
  first_k       each cell's features scaled by its own first 50 rows, clipped to [-3, 3]; cycle uses the source range
  full_life     each cell's own full life, the upstream look-ahead

Source cells are complete history, so they keep the upstream filter. Test cells drop only non-finite rows.
The script can pause after each batch (environment variable PILOT_SLEEP_SHARE, default 0.2; 0 turns it off); this
does not change the numbers.

Usage: python pilot.py [--pairs a,b] [--rungs a,b] [--models a,b] [--seeds 1,2,3] [--epochs 200] [--tag NAME]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "foundations"))
import sohdata as sd

sys.path.insert(0, sd.PIN)
os.chdir(sd.PIN)
from Model.Model import PINN

PAIRS = ["XJTU_2C_to_XJTU_3C", "XJTU_2C_to_XJTU_R2.5", "XJTU_to_MIT", "MIT_to_XJTU", "MIT_to_HUST"]
RUNGS = ["source_range", "first_k", "full_life"]
MODELS = {"B1_PINN": (0.7, 0.2), "B2_data_only": (0.0, 0.0)}
K = 50
SLEEP_SHARE = float(os.environ.get("PILOT_SLEEP_SHARE", 0.20))


class Throttled:
    """Wraps a training loader and rests after each batch for a share of the time the batch took."""

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        t = time.perf_counter()
        for batch in self.loader:
            yield batch
            time.sleep((time.perf_counter() - t) * SLEEP_SHARE)
            t = time.perf_counter()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mkargs(alpha, beta, folder, epochs):
    return argparse.Namespace(batch_size=256, normalization_method="min-max", epochs=epochs, early_stop=20,
                              warmup_epochs=min(30, epochs), warmup_lr=0.002, lr=0.01, final_lr=0.0002, lr_F=0.001,
                              F_layers_num=3, F_hidden_dim=60, alpha=alpha, beta=beta, log_dir="log.txt", save_folder=folder)


def scale(df, rung, lo, hi):
    if rung == "full_life":
        return sd.scale_full_life(df)
    if rung == "source_range":
        return sd.scale_range(sd.features(df).values, lo, hi)
    x = np.clip(sd.scale_first_k(df, K), -3, 3)
    x[:, -1] = sd.scale_range(df[sd.CYCLE].values, lo[-1], hi[-1])
    return x


def train_arrays(frames, ds, rung, lo, hi):
    X1, X2, Y1, Y2 = [], [], [], []
    for df in frames:
        x, y = scale(df, rung, lo, hi), sd.soh(df, ds)
        X1.append(x[:-1]); X2.append(x[1:]); Y1.append(y[:-1]); Y2.append(y[1:])
    return [np.concatenate(v).astype(np.float32) for v in (X1, X2, Y1, Y2)]


def test_arrays(rels, ds, rung, lo, hi):
    """Returns inputs, labels and row details. source_range appends a clipped copy, so one model is scored both ways."""
    X, Y, cell, cyc, oor = [], [], [], [], []
    for i, r in enumerate(rels):
        df = sd.drop_nonfinite(sd.read_cell(r))
        x = scale(df, rung, lo, hi)
        X.append(x); Y.append(sd.soh(df, ds))
        cell.append(np.full(len(df), i)); cyc.append(df[sd.CYCLE].values)
        src = sd.scale_range(sd.features(df).values, lo, hi)
        oor.append((np.abs(src) > 1).mean(axis=1))
    meta = dict(cell=np.concatenate(cell), cycle=np.concatenate(cyc), oor=np.concatenate(oor), y=np.concatenate(Y))
    X, Y = np.concatenate(X), meta["y"]
    if rung == "source_range":
        X = np.concatenate([X, np.clip(X, -1, 1)])
        Y = np.concatenate([Y, Y])
    return X.astype(np.float32), Y.astype(np.float32), meta


def run(pair, rung, model, seed, epochs, out, cache):
    src, tgt = pair.split("_to_")
    a, b = MODELS[model]
    folder = os.path.join(out, "runs", pair, rung, model, f"seed_{seed}")
    os.makedirs(folder, exist_ok=True)
    seed_all(seed)
    if src not in cache:
        frames = [sd.upstream_filter(sd.read_cell(r)) for r in sd.split_files(src)[0]]
        cache[src] = (frames, *sd.fit_range([sd.features(f) for f in frames]))
    frames, lo, hi = cache[src]
    tr = train_arrays(frames, sd.dataset_of(src), rung, lo, hi)
    xt, yt, meta = test_arrays(sd.split_files(tgt)[1], sd.dataset_of(tgt), rung, lo, hi)
    np.savez_compressed(os.path.join(folder, "meta.npz"), **meta)
    s = train_test_split(*tr, test_size=0.2, random_state=420)
    t = lambda v: torch.from_numpy(v)
    ds = lambda i: TensorDataset(t(s[i]), t(s[i + 2]), t(s[i + 4]).view(-1, 1), t(s[i + 6]).view(-1, 1))
    train = Throttled(DataLoader(ds(0), batch_size=256, shuffle=True))
    valid = DataLoader(ds(1), batch_size=256, shuffle=True)
    xx, yy = t(xt), t(yt).view(-1, 1)
    test = DataLoader(TensorDataset(xx, xx, yy, yy), batch_size=256, shuffle=False)
    t0 = time.time()
    net = PINN(mkargs(a, b, folder, epochs))
    net.Train(trainloader=train, validloader=valid, testloader=test)
    pred = np.load(os.path.join(folder, "pred_label.npy")).ravel()
    n = len(meta["y"])
    rec = dict(pair=pair, rung=rung, model=model, seed=seed, epochs=epochs, rows=n, secs=round(time.time() - t0, 1),
               rmse=float(np.sqrt(np.mean((pred[:n] - meta["y"]) ** 2))),
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print(rec, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=",".join(PAIRS))
    ap.add_argument("--rungs", default=",".join(RUNGS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="pilot_v1")
    a = ap.parse_args()
    out = os.path.join(HERE, a.tag)
    os.makedirs(out, exist_ok=True)
    jsonl = os.path.join(out, "results.jsonl")
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl) as f:
            done = {(r["pair"], r["rung"], r["model"], r["seed"]) for r in map(json.loads, f)}
    cache = {}
    for seed in map(int, a.seeds.split(",")):
        for pair in a.pairs.split(","):
            for rung in a.rungs.split(","):
                for model in a.models.split(","):
                    if (pair, rung, model, seed) in done:
                        continue
                    rec = run(pair, rung, model, seed, a.epochs, out, cache)
                    with open(jsonl, "a") as f:
                        f.write(json.dumps(rec) + "\n")
    print("finished", flush=True)


if __name__ == "__main__":
    main()
