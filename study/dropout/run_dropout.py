"""Exploratory: the strong penalties and their no-prior partners retrained with dropout off in training ("off") and with
one dropout mask shared by u1 and u2 ("shared"). No fine-tuning.
Reuses eq8/run_eq8.py and followup/run_followup.py unchanged; only the training loop's dropout handling, the job list
and the run folder names are new. Resumable per run.

Usage: python run_dropout.py --workers 46 [--tag dropout_v1]
       python run_dropout.py --workers 2 --dry --limit 1 --epochs 2 --tag dry
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eq8"))
import run_eq8 as r8  # patches run_followup with the eq8 and smooth_si variants

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torch import nn

rf, controls, ex, sw, dn = r8.rf, r8.controls, r8.ex, r8.sw, r8.dn
MODES = ("off", "shared")
NETS = ["none", "none_b512", "both", "both_si", "eq8", "eq8_si", "smooth_si"]


def train_one_epoch(self, epoch, dataloader):
    """controls.Control.train_one_epoch with a choice of dropout handling; "indep" is the original, step for step."""
    self.train()
    if self.mask == "off":
        for mod in self.modules():
            if isinstance(mod, nn.Dropout):
                mod.eval()
    m = [[], [], []]
    dev = next(self.parameters()).device
    for x1, x2, y1, y2 in dataloader:
        x1, x2, y1, y2 = x1.to(dev), x2.to(dev), y1.to(dev), y2.to(dev)
        state = torch.get_rng_state() if self.mask == "shared" else None
        u1, f1 = self.forward(x1)
        if state is not None:
            torch.set_rng_state(state)  # same random numbers, so rows k and k+1 get the same masks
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


controls.Control.mask = "indep"
controls.Control.train_one_epoch = train_one_epoch
rf.FT_FROM.update({v: [] for v in NETS})  # no fine-tuning in this stage
_job_id = rf.job_id


def job_id(j):
    return f"{_job_id(j)}_{j['mask']}"


rf.job_id = job_id


def run(job, epochs, out):
    controls.Control.mask = job["mask"]
    return r8.run(job, epochs, out)


def work(args):
    job, epochs, out = args
    torch.set_num_threads(1)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        return dict(ok=True, rec=run(job, epochs, out))
    except Exception:
        import traceback
        return dict(ok=False, id=job_id(job), error=traceback.format_exc())


def jobs():
    out = []
    for source in ex.ORDER:
        for draw in range(dn.DRAWS):
            for s in range(dn.SEEDS_PER_DRAW):
                common = dict(source=source, draw=draw, seed=dn.seed_of(draw, s), arm="abs_nom")
                out += [dict(common, variant=v, mask=m) for m in MODES for v in NETS
                        if not (v == "none_b512" and rf.SI[source][2] == 256)]
    out += [dict(j, arm="abs_nom", mask="indep") for j in r8.REPRO]
    return sorted(out, key=lambda j: ex.ORDER.index(j["source"]))  # slowest sources first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="dropout_v1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(HERE, a.tag)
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
            kinds.setdefault((j["source"], j["variant"], j["mask"]), []).append(j)
        todo = [j for v in kinds.values() for j in v[:a.limit]]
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
