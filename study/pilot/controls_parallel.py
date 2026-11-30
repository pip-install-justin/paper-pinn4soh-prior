"""Runs controls.py's variants as parallel single-thread processes, each run in a fresh process. Resumable per run.

Failed runs are written to failures.jsonl and retried on the next start. Exits 1 if any run failed.

Usage: python controls_parallel.py --pairs a,b --workers 36 [--variants a,b] [--seeds 1,2,3] [--epochs 200] [--tag NAME]
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PILOT_SLEEP_SHARE=os.environ.get("PILOT_SLEEP_SHARE", "0"))

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

import controls
import pilot


def work(job):
    pair, variant, seed, epochs, out = job
    torch.set_num_threads(1)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        return dict(ok=True, rec=controls.run(pair, variant, seed, epochs, out, {}))
    except Exception:
        return dict(ok=False, pair=pair, variant=variant, seed=seed, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--variants", default=",".join(controls.VARIANTS))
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
    jobs = [(p, v, s, a.epochs, out) for s in map(int, a.seeds.split(",")) for p in a.pairs.split(",")
            for v in a.variants.split(",") if (p, v, s) not in done]
    # Largest pairs first, so a slow start shows up early and the short runs fill the gaps at the end.
    jobs.sort(key=lambda j: j[0].startswith("XJTU_2C"))
    print(f"{len(jobs)} runs to do, {len(done)} already done, {a.workers} workers", flush=True)
    failed, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        for n, fut in enumerate(as_completed([pool.submit(work, j) for j in jobs]), 1):
            r = fut.result()
            name = "results.jsonl" if r["ok"] else "failures.jsonl"
            failed += not r["ok"]
            with open(os.path.join(out, name), "a") as f:
                f.write(json.dumps(r["rec"] if r["ok"] else r) + "\n")
            print(f"{n}/{len(jobs)} {time.time() - t0:.0f}s failed {failed} {r.get('rec', r.get('pair'))}", flush=True)
    print("finished, failed", failed, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
