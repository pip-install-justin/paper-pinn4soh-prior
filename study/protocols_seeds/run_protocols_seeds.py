"""Exploratory runs. Two job kinds share one process pool:

m3  The public PINN4SOH scripts' per-batch and small-sample protocols, within datasets: one model per batch (XJTU,
    TJU), the full training set (MIT, HUST), and their small-sample settings. Each setting is trained with the prior
    at the script's own weights, without it, with the PDE term only and with the pairwise term only, on matched seeds;
    the XJTU small-sample settings also get the prior with one dropout mask shared by u1 and u2. The public data
    loaders (with the float cast described in README.md) and PINN.Train run unchanged; only file listing is sorted
    (os.listdir order is arbitrary on Linux) and seeds are set.
m4  More seeds for the zero-label contrast `both` - `none` at the code's weights (run_followup.py's networks, no
    fine-tuning), predicting TJU, SDU, MICH and each source's own test cells. Three earlier follow-up networks are
    repeated to check that this machine type reproduces them.

Resumable per run. --units/--of split the job list across machines (job i goes to unit i % of).
Usage: python run_protocols_seeds.py --workers 190 --units 0,1,2,3 --of 6
       python run_protocols_seeds.py --workers 2 --dry --limit 1 --epochs 2 --tag dry
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  PILOT_SLEEP_SHARE=os.environ.get("PILOT_SLEEP_SHARE", "0"))

import argparse
import importlib
import json
import multiprocessing as mp
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RED = os.path.dirname(HERE)
PIN = os.path.join(os.path.dirname(RED), "PINN4SOH")

XJTU_BATCHES = ["2C", "3C", "R2.5", "R3", "RW", "satellite"]
SCRIPT = {"XJTU": ("main_XJTU", "load_data"), "MIT": ("main_MIT", "load_MIT_data"),
          "HUST": ("main_HUST", "load_HUST_data"), "TJU": ("main_TJU", "load_TJU_data")}
M3_ARMS = ["prior", "none", "pde", "pair"]
M3_SEEDS = list(range(5001, 5021))
M4_SEEDS_PER_DRAW = 40
M4_FIRST_SEED = 7001
# Rough seconds per run on one EPYC 7K62 thread, used only to order and balance the job list.
EST = {("m4", "HUST"): 420, ("m4", "XJTU"): 100, ("m4", "MIT"): 75, ("m3", "HUST", None): 400, ("m3", "MIT", None): 300,
       ("m3", "TJU", None): 250, ("m3", "XJTU", None): 40}


def m3_settings():
    out = [dict(data="XJTU", batch=b, n=None) for b in XJTU_BATCHES]
    out += [dict(data="XJTU", batch=b, n=n) for n in (1, 2, 3, 4) for b in XJTU_BATCHES]
    out += [dict(data="MIT", batch=None, n=None), dict(data="MIT", batch=None, n=2)]
    out += [dict(data="HUST", batch=None, n=None)] + [dict(data="HUST", batch=None, n=n) for n in (1, 2, 3, 4)]
    out += [dict(data="TJU", batch=b, n=None) for b in (0, 1, 2)] + [dict(data="TJU", batch=2, n=2)]
    return out


def m4_repro():
    import design as dn
    return [dict(source="XJTU", draw=0, seed=dn.seed_of(0, 0), variant="none"),
            dict(source="MIT", draw=1, seed=dn.seed_of(1, 1), variant="both"),
            dict(source="HUST", draw=2, seed=dn.seed_of(2, 2), variant="both")]


def job_id(j):
    if j["kind"] == "m3":
        return f"{j['data']}_b{j['batch']}_n{j['n']}_{j['arm']}_s{j['seed']}"
    return f"{j['source']}_d{j['draw']}_s{j['seed']}_{j['variant']}"


def est(j):
    if j["kind"] == "m4":
        return EST[("m4", j["source"])]
    return EST.get(("m3", j["data"], j["n"]), 30)


def jobs():
    out = []
    for s in m3_settings():
        arms = M3_ARMS + (["prior_shared"] if s["data"] == "XJTU" and s["n"] is not None else [])
        out += [dict(kind="m3", **s, arm=a, seed=seed) for a in arms for seed in M3_SEEDS]
    for source in ("HUST", "MIT", "XJTU"):
        for draw in range(5):
            for k in range(M4_SEEDS_PER_DRAW):
                seed = M4_FIRST_SEED + draw * M4_SEEDS_PER_DRAW + k
                out += [dict(kind="m4", source=source, draw=draw, seed=seed, variant=v, arm="abs_nom") for v in ("both", "none")]
    out += [dict(kind="m4", arm="abs_nom", repro=True, **r) for r in m4_repro()]
    return sorted(out, key=lambda j: (-est(j), job_id(j)))  # longest first, so no machine ends on a long tail


def seed_all(s):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def sorted_listdir():
    real = os.listdir
    if getattr(real, "_sorted", False):
        return
    def listdir(path="."):
        return sorted(real(path))
    listdir._sorted = True
    os.listdir = listdir


def run_m3(job, epochs, out):
    import torch
    sorted_listdir()
    os.chdir(PIN)
    sys.path.insert(0, PIN)
    from Model import Model as M
    from dataloader import dataloader as D
    modname, loader = SCRIPT[job["data"]]
    mod = importlib.import_module(modname)
    argv, sys.argv = sys.argv, [modname]
    try:
        args = mod.get_args()
    finally:
        sys.argv = argv
    # The public scripts' own settings for each protocol.
    if job["data"] == "XJTU":
        args.batch = job["batch"]
        if job["n"] is not None:
            args.batch_size, args.alpha, args.beta = 128, 0.5, 10
    elif job["data"] == "TJU":
        args.in_same_batch, args.batch = True, job["batch"]
        if job["n"] is not None:
            args.batch_size = 128
    elif job["n"] is not None:
        args.batch_size = 128
    if job["arm"] == "none":
        args.alpha, args.beta = 0.0, 0.0
    elif job["arm"] == "pde":
        args.beta = 0.0
    elif job["arm"] == "pair":
        args.alpha = 0.0
    folder = os.path.join(out, "runs", job_id(job))
    os.makedirs(folder, exist_ok=True)
    args.save_folder, args.log_dir, args.epochs = folder, "logging.txt", epochs
    args.warmup_epochs = min(args.warmup_epochs, epochs)
    # Record which files each loader call used and how many rows each file gives, without changing the loaders.
    calls = []
    original = D.DF.load_all_battery

    def recording(self, path_list, nominal_capacity):
        rows = [len(self.load_one_battery(p, nominal_capacity)[0][0]) for p in path_list]
        calls.append((list(path_list), rows))
        return original(self, path_list, nominal_capacity)

    D.DF.load_all_battery = recording
    seed_all(job["seed"])
    data = getattr(mod, loader)(args, small_sample=job["n"])
    net = (SharedMask if job["arm"] == "prior_shared" else M.PINN)(args)
    net.Train(trainloader=data["train"], validloader=data["valid"], testloader=data["test"])
    true = np.load(os.path.join(folder, "true_label.npy")).ravel()
    pred = np.load(os.path.join(folder, "pred_label.npy")).ravel()
    (train_files, _), (test_files, test_rows) = calls[0], calls[-1]
    assert sum(test_rows) == len(true), (sum(test_rows), len(true))
    edges = np.cumsum([0] + test_rows)
    cells = [dict(file=os.path.basename(f), rows=n, rmse=float(np.sqrt(np.mean((pred[a:b] - true[a:b]) ** 2))))
             for f, n, a, b in zip(test_files, test_rows, edges[:-1], edges[1:])]
    np.savez_compressed(os.path.join(folder, "pred.npz"), pred=pred, true=true, rows=np.array(test_rows))
    for f in ("pred_label.npy", "true_label.npy", "model.pth"):
        if os.path.exists(os.path.join(folder, f)):
            os.remove(os.path.join(folder, f))
    err = pred - true
    return dict(alpha=args.alpha, beta=args.beta, batch_size=args.batch_size, early_stop=args.early_stop,
                train_files=[os.path.basename(f) for f in train_files], rmse=float(np.sqrt(np.mean(err ** 2))),
                mae=float(np.mean(np.abs(err))), cells=cells)


def make_shared():
    import torch
    sys.path.insert(0, PIN)
    from Model import Model as M

    class Shared(M.PINN):
        """PINN.train_one_epoch, step for step, except that u2's forward pass reuses u1's dropout masks."""

        def train_one_epoch(self, epoch, dataloader):
            self.train()
            m = [[], [], []]
            for x1, x2, y1, y2 in dataloader:
                x1, x2, y1, y2 = x1.to(M.device), x2.to(M.device), y1.to(M.device), y2.to(M.device)
                state = torch.get_rng_state()
                u1, f1 = self.forward(x1)
                torch.set_rng_state(state)
                u2, f2 = self.forward(x2)
                loss1 = 0.5 * self.loss_func(u1, y1) + 0.5 * self.loss_func(u2, y2)
                f_target = torch.zeros_like(f1)
                loss2 = 0.5 * self.loss_func(f1, f_target) + 0.5 * self.loss_func(f2, f_target)
                loss3 = self.relu(torch.mul(u2 - u1, y1 - y2)).sum()
                loss = loss1 + self.alpha * loss2 + self.beta * loss3
                self.optimizer1.zero_grad()
                self.optimizer2.zero_grad()
                loss.backward()
                self.optimizer1.step()
                self.optimizer2.step()
                for meter, v in zip(m, (loss1, loss2, loss3)):
                    meter.append(v.item())
            return tuple(float(np.mean(v)) for v in m)

    return Shared


def SharedMask(args):
    return make_shared()(args)


def run_m4(job, epochs, out):
    sys.path.insert(0, os.path.join(RED, "followup"))
    import run_followup as rf
    rf.FT_FROM.update({"both": [], "none": []})  # no fine-tuning in this stage
    j = {k: v for k, v in job.items() if k in ("source", "draw", "seed", "variant", "arm")}
    rec = rf.run(j, epochs, out)
    return {k: v for k, v in rec.items() if k not in j and k not in ("id", "secs", "epochs")}


def work(args):
    job, epochs, out = args
    import torch
    torch.set_num_threads(1)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    t0 = time.time()
    try:
        info = (run_m3 if job["kind"] == "m3" else run_m4)(job, epochs, out[job["kind"]])
        return dict(ok=True, rec=dict(job, id=job_id(job), secs=round(time.time() - t0, 1), epochs=epochs, **info))
    except Exception:
        return dict(ok=False, id=job_id(job), kind=job["kind"], error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--units", default="0")
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not a.dry and (a.epochs != 200 or a.limit):
        sys.exit("Changing epochs or limit needs --dry.")
    sys.path.insert(0, os.path.join(RED, "confirmatory"))
    import sweep as sw
    out = {"m3": os.path.join(HERE, f"protocols_{a.tag}"), "m4": os.path.join(HERE, f"seeds_{a.tag}")}
    done = set()
    for o in out.values():
        os.makedirs(o, exist_ok=True)
        sw.check_environment(o, a.dry)
        p = os.path.join(o, "results.jsonl")
        if os.path.exists(p):
            done |= {r["id"] for r in map(json.loads, open(p))}
    units = {int(u) for u in a.units.split(",")}
    todo = [j for i, j in enumerate(jobs()) if i % a.of in units]
    if a.limit:
        kinds = {}
        for j in todo:
            kinds.setdefault((j["kind"], j.get("data"), j.get("n") is None, j.get("arm"), j.get("source"), j.get("variant")), []).append(j)
        todo = sorted((j for v in kinds.values() for j in v[:a.limit]), key=lambda j: (-est(j), job_id(j)))
    todo = [j for j in todo if job_id(j) not in done]
    print(f"{len(todo)} runs to do, {len(done)} already done, {a.workers} workers, units {sorted(units)} of {a.of}", flush=True)
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = [pool.submit(work, (j, a.epochs, out)) for j in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            failed += not r["ok"]
            kind = r["rec"]["kind"] if r["ok"] else r["kind"]
            with open(os.path.join(out[kind], "results.jsonl" if r["ok"] else "failures.jsonl"), "a") as f:
                f.write(json.dumps(r["rec"] if r["ok"] else r) + "\n")
            print(f"{n}/{len(todo)} {time.time() - t0:.0f}s failed {failed} {r.get('id') or r['rec']['id']}", flush=True)
    print("finished, failed", failed, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
