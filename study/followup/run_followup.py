"""Exploratory follow-up. Decides no planned verdict.

Two questions. Does the prior help at the weights in Wang et al.'s supplement (SI Note 3), within a dataset and across
datasets? And does fine-tuning change when the frozen dynamics network runs in eval mode, as in the upstream adaptation
code, rather than with its dropout on, as in the earlier runs? Reuses the frozen sweep, exploratory and second-target code
unchanged. Resumable per run.

Usage: python run_followup.py --workers 94 [--tag followup_v1]
       python run_followup.py --workers 2 --dry --limit 1 --epochs 2 --tag dry
       python run_followup.py --check-reference --tag followup_v1
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "second_target"))
import run_second as rs  # imports explore, which imports confirmatory/sweep.py first; that sets threads before torch loads

import argparse
import copy
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ex, sw, dn, sd = rs.ex, rs.sw, rs.dn, rs.sd
controls = ex.controls
# Supplement weights and batch sizes per source dataset: alpha, beta, batch.
SI = {"XJTU": (0.7, 20.0, 256), "MIT": (1.0, 50.0, 512), "HUST": (0.5, 80.0, 512)}
for _s, (_a, _b, _) in SI.items():
    controls.VARIANTS[f"both_si_{_s}"] = (_a, _b, "down", True, False, 0.0)
NETS = ["both", "none", "both_si", "none_b512"]
FT_FROM = {"both": ["prior", "noprior"], "none": ["noprior", "prior"], "both_si": ["prior", "noprior"], "none_b512": ["noprior"]}
# "train" repeats the earlier fine-tuning, with dropout on in the frozen dynamics network; "eval" follows upstream.
MODES = {"both": ("train", "eval"), "none": ("train", "eval"), "both_si": ("eval",), "none_b512": ("eval",)}
TJU = ("TJU_1", "TJU_2", "TJU_3")


def setting(job):
    """Name in controls.VARIANTS, batch size, and the (alpha, beta) of the prior arm in fine-tuning."""
    v, s = job["variant"], job["source"]
    if v == "both_si":
        a, b, batch = SI[s]
        return f"both_si_{s}", batch, (a, b)
    if v == "none_b512":
        return "none", 512, ex.FT_ARMS["prior"]
    return v, 256, ex.FT_ARMS["prior"]


def targets():
    """name -> (frames, meta, caps, cell names): SDU, MICH, the three TJU batches and each source dataset's test cells."""
    cells = rs.cell_table()
    out = {}
    for t in ("SDU", "MICH"):
        c = cells[cells.target == t].sort_values("cell")
        entries = [(os.path.join(rs.DATA, r), cap) for r, cap in zip(c.rel, c.nominal)]
        frames, meta = rs.frames_of(entries, new=True)
        out[t] = (frames, meta, list(c.nominal), list(c.cell))
    for name, entries in dn.targets().items():
        frames, meta = rs.frames_of(entries)
        out[name] = (frames, meta, [cap for _, cap in entries], [os.path.basename(p) for p, _ in entries])
    return out


def train_and_predict(frames, job, epochs, folder, targets, lo, hi):
    name, batch, _ = setting(job)
    if batch == 256:
        return sw.train_and_predict(frames, job["source"], "source_range", name, job["seed"], epochs, folder, targets, lo, hi)
    # sw.train_and_predict with the training and validation batch size changed, and nothing else.
    alpha, beta, mono, show_u_t, shuffle, decay = controls.VARIANTS[name]
    sw.seed_all(job["seed"])
    tr, cells = sw.train_arrays(frames, job["source"], "source_range", lo, hi)
    a, b = sw.split(tr, cells, False)
    t = torch.from_numpy
    ds_of = lambda p: TensorDataset(t(p[0]), t(p[1]), t(p[2]).view(-1, 1), t(p[3]).view(-1, 1))
    train = sw.Throttled(DataLoader(ds_of(a), batch_size=batch, shuffle=True))
    valid = DataLoader(ds_of(b), batch_size=batch, shuffle=True)
    one = t(b[0][:1])
    tiny = DataLoader(TensorDataset(one, one, t(b[2][:1]).view(-1, 1), t(b[2][:1]).view(-1, 1)), batch_size=batch, shuffle=False)
    net = sw.Net(sw.mkargs(alpha, beta, folder, epochs))
    net.mono, net.show_u_t, net.copy_u_t = mono, show_u_t, False
    for g in net.optimizer1.param_groups:
        g["weight_decay"] = decay
    net.Train(trainloader=train, validloader=valid, testloader=tiny)
    net.solution_u.load_state_dict(net.best_state)
    preds = sw.target_predictions(lambda x: sw.predict(net, x), targets, "source_range", lo, hi)
    q90 = float(np.quantile(np.abs(sw.predict(net, b[0]) - b[2]), 0.9))
    for f in ("pred_label.npy", "true_label.npy", "model.pth"):
        if os.path.exists(os.path.join(folder, f)):
            os.remove(os.path.join(folder, f))
    return preds, dict(q90=q90, best_valid=float(net.best_valid), batch=batch)


class FtNet(ex.Logged):
    """Logged, with the option to keep the frozen dynamics network in eval mode, as the upstream adaptation code does."""

    f_eval = False

    def train(self, mode=True):
        super().train(mode)
        if self.f_eval:
            self.dynamical_F.eval()
        return self


def finetune(state, alpha, beta, x, y, seed, folder, epochs, f_eval):
    """explore.finetune with the dynamics network's mode as an option. In train mode it matches explore.finetune exactly."""
    ex.seed_all(seed)
    net = FtNet(ex.mkargs(alpha, beta, folder, epochs))
    net.f_eval = f_eval
    if state is not None:
        net.solution_u.load_state_dict(state[0])
        net.dynamical_F.load_state_dict(state[1])
    for p in net.dynamical_F.parameters():
        p.requires_grad = False
    net.optimizer1 = torch.optim.Adam(net.solution_u.parameters(), lr=ex.FT_LR)
    s = ex.train_test_split(x[:-1], x[1:], y[:-1], y[1:], test_size=0.2, random_state=420)
    t = torch.from_numpy
    ds_of = lambda p: TensorDataset(t(p[0]), t(p[1]), t(p[2]).view(-1, 1), t(p[3]).view(-1, 1))
    train = DataLoader(ds_of(s[0::2]), batch_size=ex.FT_BATCH, shuffle=True)
    valid = DataLoader(ds_of(s[1::2]), batch_size=ex.FT_BATCH, shuffle=False)
    best, best_state, wait = np.inf, copy.deepcopy(net.solution_u.state_dict()), 0
    for e in range(1, epochs + 1):
        net.train_one_epoch(e, train)
        v = net.Valid(valid)
        if v < best:
            best, best_state, wait = v, copy.deepcopy(net.solution_u.state_dict()), 0
        else:
            wait += 1
            if wait > ex.FT_PATIENCE:
                break
    net.solution_u.load_state_dict(best_state)
    net.close()
    return net, dict(epochs=e, best_valid=float(best), first_valid=float(net.valids[0]))


def finetune_all(job, net, tg, lo, hi, folder, epochs, preds):
    """SDU and MICH labelled cells as in run_second.py (same order and seeds), then the TJU labelled cells of explore.py."""
    state = (copy.deepcopy(net.solution_u.state_dict()), copy.deepcopy(net.best_F))
    arms = {"prior": setting(job)[2], "noprior": (0.0, 0.0)}
    cells = rs.cell_table()
    info, k = {}, 0
    for t in ("SDU", "MICH") + TJU:
        frames, _, caps, names = tg[t]
        xs = [np.clip(sw.scale(df, "source_range", lo, hi), -1, 1).astype(np.float32) for df in frames]
        xall = np.concatenate(xs)
        chosen = rs.labelled_cells(t, cells) if t in ("SDU", "MICH") else [names[c] for c in ex.labelled_cells(t, frames)]
        for name in chosen:
            c = names.index(name)
            y = (frames[c][sd.LABEL].values / caps[c]).astype(np.float32)
            for arm in FT_FROM[job["variant"]]:
                k += 1
                for mode in MODES[job["variant"]]:
                    ft, rec = finetune(state, *arms[arm], xs[c], y, job["seed"] * 100 + k, folder, epochs, mode == "eval")
                    key = f"ft__{t}__{name}__{arm}__{mode}"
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
                common = dict(source=source, draw=draw, seed=dn.seed_of(draw, s), arm="abs_nom")
                out += [dict(common, variant=v) for v in NETS if not (v == "none_b512" and SI[source][2] == 256)]
    # Most fine-tunes first, then the slowest sources, so the run does not end on a long tail.
    return sorted(out, key=lambda j: (-len(FT_FROM[j["variant"]]) * len(MODES[j["variant"]]), ex.ORDER.index(j["source"])))


def run(job, epochs, out):
    t0 = time.time()
    folder = os.path.join(out, "runs", job_id(job))
    os.makedirs(folder, exist_ok=True)
    frames, lo, hi = ex.source_frames(job)
    tg = targets()
    pred_targets = {name: (f, m) for name, (f, m, _, _) in tg.items()}
    preds = {f"{name}__{k}": v for name, (_, m, _, _) in tg.items() for k, v in m.items()}
    sw.Net = ex.Logged
    p, info = train_and_predict(frames, job, epochs, folder, pred_targets, lo, hi)
    preds.update(p)
    net = ex.Logged.made[-1]
    preds["loss_history"] = np.array(net.history, dtype=np.float32)
    preds["valid_history"] = np.array(net.valids, dtype=np.float32)
    net.close()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="followup_v1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--check-reference", action="store_true")
    a = ap.parse_args()
    out = os.path.join(HERE, a.tag)
    if a.check_reference:
        sys.exit(0 if rs.check_reference(out) == 0 else 1)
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
