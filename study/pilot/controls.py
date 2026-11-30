"""Exploratory prior controls: is any benefit due to the degradation prior, or to generic regularisation?

Each variant changes one thing, using the source_range rung. `both` and `none` must match pilot.py exactly for the
same seed, which checks that this script changes nothing else.

Usage: python controls.py --pairs a,b [--variants a,b] [--seeds 1,2,3] [--epochs 200] [--tag NAME]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

import pilot
from pilot import PINN, Throttled, mkargs, sd, seed_all, test_arrays, train_arrays

# name: (alpha, beta, monotonic term, F sees u_t, shuffle cycle index, weight decay)
VARIANTS = {
    "none": (0.0, 0.0, "down", True, False, 0.0),
    "both": (0.7, 0.2, "down", True, False, 0.0),
    "pde_only": (0.7, 0.0, "down", True, False, 0.0),
    "mono_only": (0.0, 0.2, "down", True, False, 0.0),
    "weak": (0.07, 0.02, "down", True, False, 0.0),
    "strong": (2.0, 0.6, "down", True, False, 0.0),
    "upstream_mit_old": (1.0, 0.02, "down", True, False, 0.0),
    "upstream_mit_new": (0.5, 0.01, "down", True, False, 0.0),
    "upstream_hust_new": (0.6, 0.1, "down", True, False, 0.0),
    "wrong_direction": (0.0, 0.2, "up", True, False, 0.0),
    "smooth_generic": (0.0, 0.2, "smooth", True, False, 0.0),
    "weight_decay": (0.0, 0.0, "down", True, False, 1e-4),
    "shuffled_time": (0.7, 0.2, "down", True, True, 0.0),
    "F_without_u_t": (0.7, 0.2, "down", False, False, 0.0),
    "copy_u_t": (0.7, 0.2, "down", True, False, 0.0),
}


class Control(PINN):
    """Same model as PINN, with a choice of third loss term and an option to hide u_t from F."""

    mono = "down"
    show_u_t = True
    copy_u_t = False

    def forward(self, xt):
        if self.copy_u_t:
            # F still runs, so its dropout uses the same random numbers, but the residual is exactly zero.
            u, f = super().forward(xt)
            return u, torch.zeros_like(f)
        if self.show_u_t:
            return super().forward(xt)
        xt.requires_grad = True
        x, t = xt[:, 0:-1], xt[:, -1:]
        u = self.solution_u(torch.cat((x, t), dim=1))
        u_t = torch.autograd.grad(u.sum(), t, create_graph=True, only_inputs=True, allow_unused=True)[0]
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True, only_inputs=True, allow_unused=True)[0]
        F = self.dynamical_F(torch.cat([xt, u, u_x, torch.zeros_like(u_t)], dim=1))
        return u, u_t - F

    def third_term(self, u1, u2, y1, y2):
        if self.mono == "up":
            return self.relu(torch.mul(u1 - u2, y1 - y2)).sum()
        if self.mono == "smooth":
            return ((u2 - u1) ** 2).sum()
        return self.relu(torch.mul(u2 - u1, y1 - y2)).sum()

    def train_one_epoch(self, epoch, dataloader):
        self.train()
        m = [[], [], []]
        dev = next(self.parameters()).device
        for x1, x2, y1, y2 in dataloader:
            x1, x2, y1, y2 = x1.to(dev), x2.to(dev), y1.to(dev), y2.to(dev)
            u1, f1 = self.forward(x1)
            u2, f2 = self.forward(x2)
            loss1 = 0.5 * self.loss_func(u1, y1) + 0.5 * self.loss_func(u2, y2)
            zero = torch.zeros_like(f1)
            loss2 = 0.5 * self.loss_func(f1, zero) + 0.5 * self.loss_func(f2, zero)
            loss3 = self.third_term(u1, u2, y1, y2)
            loss = loss1 + self.alpha * loss2 + self.beta * loss3
            self.optimizer1.zero_grad()
            self.optimizer2.zero_grad()
            loss.backward()
            self.optimizer1.step()
            self.optimizer2.step()
            for meter, v in zip(m, (loss1, loss2, loss3)):
                meter.append(v.item())
        return tuple(float(np.mean(v)) for v in m)


def run(pair, variant, seed, epochs, out, cache):
    src, tgt = pair.split("_to_")
    alpha, beta, mono, show_u_t, shuffle, decay = VARIANTS[variant]
    folder = os.path.join(out, "runs", pair, variant, f"seed_{seed}")
    os.makedirs(folder, exist_ok=True)
    seed_all(seed)
    if src not in cache:
        frames = [sd.upstream_filter(sd.read_cell(r)) for r in sd.split_files(src)[0]]
        cache[src] = (frames, *sd.fit_range([sd.features(f) for f in frames]))
    frames, lo, hi = cache[src]
    tr = train_arrays(frames, sd.dataset_of(src), "source_range", lo, hi)
    xt, yt, meta = test_arrays(sd.split_files(tgt)[1], sd.dataset_of(tgt), "source_range", lo, hi)
    np.savez_compressed(os.path.join(folder, "meta.npz"), **meta)
    if shuffle:
        idx = np.random.default_rng(seed).permutation(len(tr[0]))
        tr[0][:, -1] = tr[0][idx, -1]
        tr[1][:, -1] = tr[1][idx, -1]
    s = train_test_split(*tr, test_size=0.2, random_state=420)
    t = lambda v: torch.from_numpy(v)
    ds = lambda i: TensorDataset(t(s[i]), t(s[i + 2]), t(s[i + 4]).view(-1, 1), t(s[i + 6]).view(-1, 1))
    train = Throttled(DataLoader(ds(0), batch_size=256, shuffle=True))
    valid = DataLoader(ds(1), batch_size=256, shuffle=True)
    xx, yy = t(xt), t(yt).view(-1, 1)
    test = DataLoader(TensorDataset(xx, xx, yy, yy), batch_size=256, shuffle=False)
    t0 = time.time()
    net = Control(mkargs(alpha, beta, folder, epochs))
    net.mono, net.show_u_t = mono, show_u_t
    for g in net.optimizer1.param_groups:
        g["weight_decay"] = decay
    net.Train(trainloader=train, validloader=valid, testloader=test)
    pred = np.load(os.path.join(folder, "pred_label.npy")).ravel()
    n = len(meta["y"])
    rec = dict(pair=pair, variant=variant, seed=seed, epochs=epochs, rows=n, secs=round(time.time() - t0, 1),
               rmse=float(np.sqrt(np.mean((pred[:n] - meta["y"]) ** 2))))
    print(rec, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="controls_v1")
    a = ap.parse_args()
    out = os.path.join(pilot.HERE, a.tag)
    os.makedirs(out, exist_ok=True)
    jsonl = os.path.join(out, "results.jsonl")
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl) as f:
            done = {(r["pair"], r["variant"], r["seed"]) for r in map(json.loads, f)}
    cache = {}
    for seed in map(int, a.seeds.split(",")):
        for pair in a.pairs.split(","):
            for v in a.variants.split(","):
                if (pair, v, seed) in done:
                    continue
                rec = run(pair, v, seed, a.epochs, out, cache)
                with open(jsonl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
    print("finished", flush=True)


if __name__ == "__main__":
    main()
