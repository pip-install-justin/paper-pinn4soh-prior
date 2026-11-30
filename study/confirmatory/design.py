"""The confirmatory design as data: source draws, targets and the full job list."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "foundations"))
import sohdata as sd

SOURCES = ["XJTU", "MIT", "HUST"]
TJU_ROOT = os.path.join(sd.DATA, "TJU data")
# Wang et al. 2024, Table 1. Set by folder, because upstream's TJUdata.read_one_batch indexes this list off by one.
TJU_NOMINAL = {"Dataset_1_NCA_battery": 3.5, "Dataset_2_NCM_battery": 3.5, "Dataset_3_NCM_NCA_battery": 2.5}

SOURCE_CELLS = 40
DRAWS = 5
SEEDS_PER_DRAW = 4
FIRST_SEED = 1001
K_VALUES = (10, 25, 50, 100)
SCORE_FROM = max(K_VALUES)
RUNGS = ["source_range"] + [f"first_k_{k}" for k in K_VALUES] + ["full_life"]
MAIN = ["both", "none"]
CONTROLS = ["pde_only", "mono_only", "weight_decay", "smooth_generic", "wrong_direction", "shuffled_time", "F_without_u_t",
            "weak", "strong", "upstream_mit_old", "upstream_mit_new", "upstream_hust_new", "copy_u_t"]
OPTIONS = ["val_by_cell", "no_filter"]
FEATURE_MODELS = ["ridge", "rf"]


def draw_cells(source, draw):
    """A fixed draw of source training cells. Depends only on the source and draw number."""
    train = sorted(sd.split_files(source)[0])
    rng = np.random.default_rng([20261031, SOURCES.index(source), draw])
    return sorted(rng.choice(train, SOURCE_CELLS, replace=False).tolist())


def seed_of(draw, s, first_seed=FIRST_SEED):
    return first_seed + draw * SEEDS_PER_DRAW + s


def jobs(first_seed=FIRST_SEED):
    out = []
    for source in SOURCES:
        for draw in range(DRAWS):
            for s in range(SEEDS_PER_DRAW):
                common = dict(source=source, draw=draw, seed=seed_of(draw, s, first_seed))
                out += [dict(common, rung=r, variant=v, option="") for r in RUNGS for v in MAIN]
                out += [dict(common, rung="source_range", variant=v, option="") for v in CONTROLS + FEATURE_MODELS]
                out += [dict(common, rung="source_range", variant=v, option=o) for v in MAIN for o in OPTIONS]
    return out


def job_id(j):
    return f"{j['source']}_d{j['draw']}_s{j['seed']}_{j['rung']}_{j['variant']}" + (f"_{j['option']}" if j["option"] else "")


def cell_group(target, path):
    """The recorded test condition or batch a cell belongs to, from its path. Cells in a group are not independent."""
    name = os.path.basename(path)
    if target.startswith("TJU"):
        return name.split("-#")[0]
    if target == "XJTU":
        return name.split("_battery")[0]
    if target == "MIT":
        return os.path.basename(os.path.dirname(path))
    return name.split("-")[0]


def targets(tju_root=TJU_ROOT, seen_only=False):
    """Target name -> list of (path relative to the data folder or absolute, nominal capacity)."""
    out = {ds: [(r, sd.NOMINAL[ds]) for r in sd.split_files(ds)[1]] for ds in SOURCES}
    if seen_only:
        return out
    for i, (batch, cap) in enumerate(TJU_NOMINAL.items(), 1):
        folder = os.path.join(tju_root, batch)
        out[f"TJU_{i}"] = [(os.path.join(folder, f), cap) for f in sorted(os.listdir(folder)) if f.endswith(".csv")]
    return out
