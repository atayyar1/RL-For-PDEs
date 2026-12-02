"""The notebook 17 KS environment (problem, weights, score, pass 1, map, menu, env), without its checks and demos,
plus the map saver and checkpoint lookup shared by the KS figure scripts. No training is run."""
import contextlib
import glob
import io
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
NOTEBOOK = ROOT / "17. Backward KS Standalone reduced state.ipynb"
SEEDS = (1, 3, 5)
EXAMPLE = (25, 10)                     # training/selection query, t* = 0.25 (the KS a-priori test query)
RUN = "runs*/nb17_ks_menu_multi_z25-10_eps1e-03_seed{s}_dt025_reduced"
# cell -> where its checks / pictures start (code before it is kept)
CUTS = {1: None, 3: "# ── Check: the reference", 5: "# ── Check 1", 9: "# ── Check:", 10: "# ── Check:",
        11: "# ── Check 1:", 13: None, 15: "# ── Check 1:", 18: "# ── Cost of each rule", 19: "# ── Check:",
        21: "# ── Check: one random episode", 25: None}


def notebook_environment():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    env = {"__name__": "ks_env"}
    for index, cut in CUTS.items():
        source = "".join(cells[index]["source"])
        if cut:
            source = source[:source.index(cut)]
        source = "\n".join(l for l in source.split("\n") if not l.lstrip().startswith(("%", "!")))
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f"{NOTEBOOK.name}:cell{index}", "exec"), env)
    return env


def run_folder(seed):
    found = sorted(glob.glob(str(ROOT / RUN.format(s=seed))))
    if not found:
        raise FileNotFoundError(f"no run folder for seed {seed}")
    return Path(found[-1])


def load_agent(env, seed, name="best.zip"):
    return env["MaskablePPO"].load(run_folder(seed) / name, device="cpu",
                                   custom_objects={"lr_schedule": lambda _: 0., "clip_range": lambda _: 0.})


def play(env, model, z):
    """Deterministic episode at z (pass-1 guess, no shaping); returns the finished episode and its decisions."""
    episode = env["MapEnv"](queries=[z], stops=False, shaping=None, points_cost="step", menu=env["MENU"])
    obs, _ = episode.reset(seed=0)
    decisions, done = {}, False
    while not done:
        p = env["next_point"](episode.m)
        action, _ = model.predict(obs, action_masks=episode.action_masks(), deterministic=True)
        decisions[p] = int(action)
        obs, _, terminated, truncated, _ = episode.step(action)
        done = terminated or truncated
    if episode.m["pending"]:
        raise RuntimeError(f"incomplete map at {z}")
    return episode, decisions


def rule_map(env, z, rule):
    """A rule-built map at z on the same pass-1 guess as the agent. Returns (map, pass-1 points)."""
    n1 = env["use_guess"](z)
    return env["build_map"](z, rule), n1


def save_map(env, mesh, values, action_ids, basename):
    parents = sorted(mesh["stencil"], key=lambda p: (-p[1], p[0]))
    nodes = list(parents)
    lookup = {p: k for k, p in enumerate(nodes)}
    edges, weights = [], []
    for p in parents:
        for q, w in zip(mesh["stencil"][p][0], mesh["w_used"][p]):
            if q not in lookup:
                lookup[q] = len(nodes)
                nodes.append(q)
            edges.append((lookup[p], lookup[q]))
            weights.append(w)
    u = np.array([values[p] if p in values else env["Ug"](p) for p in nodes])
    influence = np.zeros(len(nodes))
    influence[lookup[mesh["z_star"]]] = 1
    for (i, j), w in zip(edges, weights):
        influence[j] += influence[i] * w
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / basename, nodes=np.array(nodes), edges=edges, u=u, beta=influence,
                        actions=[action_ids.get(p, -1) for p in parents],
                        n_computed=len(parents), dx=env["dx"], dt=env["dt"])
