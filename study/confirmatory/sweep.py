"""Runs the confirmatory jobs as parallel single-thread processes. Resumable per run; failures are recorded and retried on restart.

A --dry run uses seeds from 1, few epochs and a stand-in TJU folder.

Usage: python sweep.py --workers 35 [--tag confirmatory_v1]
       python sweep.py --workers 2 --dry --tju-root FOLDER --limit 31 --epochs 2 --tag dry
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PILOT_SLEEP_SHARE=os.environ.get("PILOT_SLEEP_SHARE", "0"))

import argparse
import copy
import json
import multiprocessing as mp
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pilot"))
sys.path.insert(0, HERE)
import controls
import design as dn
from pilot import Throttled, mkargs, sd, seed_all


class Net(controls.Control):
    """Keeps the weights from the best validation epoch, so all targets are predicted once at the end.

    Test still iterates its small loader, which uses the same random numbers as scoring a full test set at that epoch.
    """

    def Valid(self, loader):
        self.last_valid = super().Valid(loader)
        return self.last_valid

    def Test(self, loader):
        out = super().Test(loader)
        self.best_state = copy.deepcopy(self.solution_u.state_dict())
        self.best_valid = self.last_valid
        return out


def scale(df, rung, lo, hi):
    if rung == "full_life":
        return sd.scale_full_life(df)
    if rung == "source_range":
        return sd.scale_range(sd.features(df).values, lo, hi)
    x = np.clip(sd.scale_first_k(df, int(rung.rsplit("_", 1)[1])), -3, 3)
    x[:, -1] = sd.scale_range(df[sd.CYCLE].values, lo[-1], hi[-1])
    return x


def train_arrays(frames, ds, rung, lo, hi):
    X1, X2, Y1, Y2, C = [], [], [], [], []
    for i, df in enumerate(frames):
        x, y = scale(df, rung, lo, hi), sd.soh(df, ds)
        X1.append(x[:-1]); X2.append(x[1:]); Y1.append(y[:-1]); Y2.append(y[1:]); C.append(np.full(len(y) - 1, i))
    return [np.concatenate(v).astype(np.float32) for v in (X1, X2, Y1, Y2)], np.concatenate(C)


def split(tr, cells, by_cell):
    """Train and validation parts in the order x1, x2, y1, y2. The row split matches the pilot."""
    if not by_cell:
        s = train_test_split(*tr, test_size=0.2, random_state=420)
        return s[0::2], s[1::2]
    ids = np.random.default_rng(420).permutation(np.unique(cells))
    valid = np.isin(cells, ids[:max(1, round(0.2 * len(ids)))])
    return [v[~valid] for v in tr], [v[valid] for v in tr]


def load_target(entries, lo, hi):
    """Each row stands alone: non-finite rows are dropped and no target statistic is used, apart from what the rung allows."""
    frames, cell, cycle, y, oor, out_by_feature = [], [], [], [], [], []
    for i, (rel, cap) in enumerate(entries):
        df = sd.drop_nonfinite(sd.read_cell(rel))
        frames.append(df)
        cell.append(np.full(len(df), i)); cycle.append(df[sd.CYCLE].values); y.append(df[sd.LABEL].values / cap)
        out = np.abs(sd.scale_range(sd.features(df).values, lo, hi)) > 1
        oor.append(out.mean(axis=1)); out_by_feature.append(out)
    # The share of features almost always out of range: clipping pins these at a fixed value, so they carry little information.
    pinned = (np.concatenate(out_by_feature).mean(axis=0) > 0.99).mean()
    meta = dict(cell=np.concatenate(cell), cycle=np.concatenate(cycle), y=np.concatenate(y).astype(np.float32),
                oor=np.concatenate(oor).astype(np.float32), pinned=np.array(pinned))
    return frames, meta


def predict(net, x):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net.predict(torch.from_numpy(x[i:i + 8192])).numpy().ravel() for i in range(0, len(x), 8192)]).astype(np.float32)


def target_predictions(fn, targets, rung, lo, hi):
    preds = {}
    for name, (tf, _) in targets.items():
        x = np.concatenate([scale(df, rung, lo, hi) for df in tf]).astype(np.float32)
        preds[f"{name}__raw"] = fn(x)
        if rung == "source_range":
            preds[f"{name}__clip"] = fn(np.clip(x, -1, 1))
    for k, v in preds.items():
        if not np.isfinite(v).all():
            raise ValueError(f"non-finite predictions in {k}")
    return preds


def fit_feature_model(frames, ds, rung, variant, seed, targets, lo, hi):
    """Ridge and random forest on the same scaled inputs and row split as the networks. Settings follow Liu et al. 2027."""
    tr, cells = train_arrays(frames, ds, rung, lo, hi)
    a, b = split(tr, cells, False)
    if variant == "ridge":
        model = Ridge(alpha=1.0)
    else:
        model = RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=2, random_state=seed, n_jobs=1)
    model.fit(a[0], a[2])
    fn = lambda x: model.predict(x).astype(np.float32)
    err = fn(b[0]) - b[2]
    return target_predictions(fn, targets, rung, lo, hi), dict(q90=float(np.quantile(np.abs(err), 0.9)), best_valid=float(np.mean(err ** 2)))


def train_and_predict(frames, ds, rung, variant, seed, epochs, folder, targets, lo, hi, option=""):
    """Returns predictions per target, the 90% absolute error and the MSE on source validation rows."""
    alpha, beta, mono, show_u_t, shuffle, decay = controls.VARIANTS[variant]
    seed_all(seed)
    tr, cells = train_arrays(frames, ds, rung, lo, hi)
    if shuffle:
        idx = np.random.default_rng(seed).permutation(len(tr[0]))
        tr[0][:, -1] = tr[0][idx, -1]
        tr[1][:, -1] = tr[1][idx, -1]
    a, b = split(tr, cells, option == "val_by_cell")
    t = torch.from_numpy
    ds_of = lambda p: TensorDataset(t(p[0]), t(p[1]), t(p[2]).view(-1, 1), t(p[3]).view(-1, 1))
    train = Throttled(DataLoader(ds_of(a), batch_size=256, shuffle=True))
    valid = DataLoader(ds_of(b), batch_size=256, shuffle=True)
    one = t(b[0][:1])
    tiny = DataLoader(TensorDataset(one, one, t(b[2][:1]).view(-1, 1), t(b[2][:1]).view(-1, 1)), batch_size=256, shuffle=False)
    net = Net(mkargs(alpha, beta, folder, epochs))
    net.mono, net.show_u_t, net.copy_u_t = mono, show_u_t, variant == "copy_u_t"
    for g in net.optimizer1.param_groups:
        g["weight_decay"] = decay
    net.Train(trainloader=train, validloader=valid, testloader=tiny)
    net.solution_u.load_state_dict(net.best_state)
    preds = target_predictions(lambda x: predict(net, x), targets, rung, lo, hi)
    q90 = float(np.quantile(np.abs(predict(net, b[0]) - b[2]), 0.9))
    for f in ("pred_label.npy", "true_label.npy", "model.pth"):
        if os.path.exists(os.path.join(folder, f)):
            os.remove(os.path.join(folder, f))
    return preds, dict(q90=q90, best_valid=float(net.best_valid))


def source_frames(job):
    read = sd.drop_nonfinite if job["option"] == "no_filter" else sd.upstream_filter
    frames = [read(sd.read_cell(r)) for r in dn.draw_cells(job["source"], job["draw"])]
    return (frames, *sd.fit_range([sd.features(f) for f in frames]))


def run(job, epochs, out, tju_root, seen_only):
    t0 = time.time()
    folder = os.path.join(out, "runs", dn.job_id(job))
    os.makedirs(folder, exist_ok=True)
    frames, lo, hi = source_frames(job)
    targets = {}
    metas = {}
    for name, entries in dn.targets(tju_root, seen_only).items():
        targets[name] = load_target(entries, lo, hi)
        for k, v in targets[name][1].items():
            metas[f"{name}__{k}"] = v
        metas[f"{name}__groups"] = np.array([dn.cell_group(name, rel) for rel, _ in entries])
    meta_path = os.path.join(out, "meta", f"{job['source']}_d{job['draw']}_{job['option'] or 'main'}.npz")
    if not os.path.exists(meta_path):
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        tmp = f"{meta_path}.{os.getpid()}.npz"
        np.savez_compressed(tmp, **metas)
        os.replace(tmp, meta_path)
    if job["variant"] in dn.FEATURE_MODELS:
        preds, info = fit_feature_model(frames, job["source"], job["rung"], job["variant"], job["seed"], targets, lo, hi)
    else:
        preds, info = train_and_predict(frames, job["source"], job["rung"], job["variant"], job["seed"], epochs, folder, targets, lo, hi, job["option"])
    np.savez_compressed(os.path.join(folder, "pred.npz"), **preds)
    return dict(job, id=dn.job_id(job), secs=round(time.time() - t0, 1), epochs=epochs, **info)


def environment():
    """What must stay the same across a run, including after a restart."""
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)
    return dict(cpu=cpu, python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, threads_per_run=1)


def check_environment(out, dry):
    """Numbers change with the machine, so a resumed run must match the one that started it."""
    path = os.path.join(out, "environment.json")
    now = environment()
    if os.path.exists(path):
        with open(path) as f:
            first = json.load(f)
        if first != now and not dry:
            sys.exit(f"Environment changed: started on {first}, now {now}. Start again on one machine type.")
    else:
        with open(path, "w") as f:
            json.dump(now, f, indent=1)


def work(args):
    job, epochs, out, tju_root, seen_only = args
    torch.set_num_threads(1)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        return dict(ok=True, rec=run(job, epochs, out, tju_root, seen_only))
    except Exception:
        return dict(ok=False, id=dn.job_id(job), error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="confirmatory_v1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--tju-root", default=dn.TJU_ROOT)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not a.dry and (a.epochs != 200 or a.limit or os.path.abspath(a.tju_root) != os.path.abspath(dn.TJU_ROOT)):
        sys.exit("Changing epochs, limit or the TJU folder needs --dry.")
    out = os.path.join(HERE, a.tag)
    os.makedirs(out, exist_ok=True)
    check_environment(out, a.dry)
    jsonl = os.path.join(out, "results.jsonl")
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl) as f:
            done = {r["id"] for r in map(json.loads, f)}
    todo = dn.jobs(1 if a.dry else dn.FIRST_SEED)
    if a.limit:
        # The first jobs of each source: one draw and seed covers 31 jobs, so 31 touches every rung and variant.
        todo = [j for s in dn.SOURCES for j in [x for x in todo if x["source"] == s][:a.limit]]
    todo = [j for j in todo if dn.job_id(j) not in done]
    print(f"{len(todo)} runs to do, {len(done)} already done, {a.workers} workers", flush=True)
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        futures = [pool.submit(work, (j, a.epochs, out, a.tju_root, False)) for j in todo]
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
