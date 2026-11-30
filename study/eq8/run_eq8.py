"""Exploratory: the pairwise term in the form of Wang et al.'s Eq. 8, sum ReLU(u_{k+1} - u_k), which penalises every
predicted rise, at the supplement's weights and batch sizes (eq8_si) and at the code's weights (eq8), plus a generic
smoothness penalty at the supplement's weights (smooth_si, no fine-tuning).
Reuses followup/run_followup.py unchanged; only the third loss term and the job list are new. Resumable per run.

Usage: python run_eq8.py --workers 46 [--tag eq8_v1]
       python run_eq8.py --workers 2 --dry --limit 1 --epochs 2 --tag dry
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "followup"))
import run_followup as rf  # imports run_second, explore and confirmatory/sweep.py, which sets threads before torch loads

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

controls, ex, sw, dn = rf.controls, rf.ex, rf.sw, rf.dn
_third = controls.Control.third_term


def third_term(self, u1, u2, y1, y2):
    """Eq. 8: rows are ordered (k, k+1) as in the public code, so this penalises any predicted rise."""
    if self.mono == "eq8":
        return self.relu(u2 - u1).sum()
    return _third(self, u1, u2, y1, y2)


controls.Control.third_term = third_term
controls.VARIANTS["eq8"] = (0.7, 0.2, "eq8", True, False, 0.0)
for _s, (_a, _b, _) in rf.SI.items():
    controls.VARIANTS[f"eq8_si_{_s}"] = (_a, _b, "eq8", True, False, 0.0)
    # Generic penalty at the supplement's weight: squared change between adjacent rows, no PDE term (as smooth_generic).
    controls.VARIANTS[f"smooth_si_{_s}"] = (0.0, _b, "smooth", True, False, 0.0)
rf.FT_FROM.update(eq8=["prior", "noprior"], eq8_si=["prior", "noprior"], smooth_si=[])
rf.MODES.update(eq8=("eval",), eq8_si=("eval",), smooth_si=("eval",))
NETS = ["eq8", "eq8_si", "smooth_si"]
# Three earlier follow-up runs, repeated to check that they reproduce exactly.
REPRO = [dict(source="XJTU", draw=0, seed=dn.seed_of(0, 0), variant="none"),
         dict(source="MIT", draw=1, seed=dn.seed_of(1, 1), variant="none_b512"),
         dict(source="HUST", draw=2, seed=dn.seed_of(2, 2), variant="both_si")]
_setting = rf.setting


def setting(job):
    v, s = job["variant"], job["source"]
    if v == "eq8_si":
        a, b, batch = rf.SI[s]
        return f"eq8_si_{s}", batch, (a, b)
    if v == "eq8":
        return "eq8", 256, ex.FT_ARMS["prior"]
    if v == "smooth_si":
        a, b, batch = rf.SI[s]
        return f"smooth_si_{s}", batch, (0.0, b)
    return _setting(job)


rf.setting = setting


def run(job, epochs, out):
    # Fine-tuning's prior arm uses the pretrained network's own form of the pairwise term.
    rf.FtNet.mono = "eq8" if job["variant"].startswith("eq8") else "down"
    return rf.run(job, epochs, out)


def work(args):
    job, epochs, out = args
    rf.torch.set_num_threads(1)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        return dict(ok=True, rec=run(job, epochs, out))
    except Exception:
        import traceback
        return dict(ok=False, id=rf.job_id(job), error=traceback.format_exc())


def jobs():
    out = []
    for source in ex.ORDER:
        for draw in range(dn.DRAWS):
            for s in range(dn.SEEDS_PER_DRAW):
                common = dict(source=source, draw=draw, seed=dn.seed_of(draw, s), arm="abs_nom")
                out += [dict(common, variant=v) for v in NETS]
    out += [dict(j, arm="abs_nom") for j in REPRO]
    return sorted(out, key=lambda j: ex.ORDER.index(j["source"]))  # slowest sources first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tag", default="eq8_v1")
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
            kinds.setdefault((j["source"], j["variant"]), []).append(j)
        todo = [j for v in kinds.values() for j in v[:a.limit]]
    todo = [j for j in todo if rf.job_id(j) not in done]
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
