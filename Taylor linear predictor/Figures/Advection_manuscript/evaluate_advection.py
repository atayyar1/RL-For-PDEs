"""Replay the 2x-dt advection multi-query checkpoints with the notebook 16 (2dt) environment."""
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
NOTEBOOK = ROOT / "16. Backward Advection Standalone reduced state machine 2dt.ipynb"
QUERIES = [(i, n) for n in (7, 17, 25) for i in (12, 25, 38)]
EXAMPLE = (25, 17)  # Middle of the test grid, chosen independently of error.
SEEDS = (1, 3, 5)
AGENT = "agents/advection_multi_2dt_wall_seed{s}_best.zip"
RUN = "runs*/nb16_adv_ou_menu_multi_z25-15_eps1e-03_seed{s}_2dt_wall_pass1_obs66/best.zip"


def notebook_environment():
    """Code cells 0-12 (problem, weights, score, guesses, map, window, rules, stops, pass 1, environment),
    each stopped before its demonstrations; the near-wall diagnostic (cell 6) is skipped. No training is run."""
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    stops = {1: "# ── Pictures", 5: "for z in Z_CHECK", 8: "z = (25, 18)", 9: "# ── Cost of each rule", 11: "# ── Check"}
    env = {}
    for index in range(13):
        if index == 6:
            continue
        source = "".join(cells[index]["source"]).replace("%matplotlib inline", "")
        if index in stops:
            source = source[:source.index(stops[index])]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f"{NOTEBOOK.name}:code{index}", "exec"), env)
    return env


def checkpoint(seed):
    path = ROOT / AGENT.format(s=seed)
    if path.exists():
        return path
    found = sorted(glob.glob(str(ROOT / RUN.format(s=seed))))
    if not found:
        raise FileNotFoundError(f"No best.zip for seed {seed}: put it at {AGENT.format(s=seed)}")
    return Path(found[-1])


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
    assert np.isclose(influence[len(parents):].sum(), 1, atol=1e-7)
    np.savez_compressed(DATA / basename, nodes=np.array(nodes), edges=edges, u=u, beta=influence,
                        actions=[action_ids.get(p, -1) for p in parents],
                        n_computed=len(parents), dx=env["dx"], dt=env["dt"])


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = notebook_environment()
    menu = env["MENU"]
    np.save(DATA / "menu.npy", np.asarray(env["WINDOW"])[np.array(menu)])
    provenance = {"notebook": NOTEBOOK.name, "dt": env["dt"], "training_menu_queries": env["Z_MULTI"],
                  "example_query": EXAMPLE, "checkpoints": {}}
    rows = []
    for seed in SEEDS:
        path = checkpoint(seed)
        model = env["MaskablePPO"].load(path, device="cpu",
                    custom_objects={"lr_schedule": lambda _: 0., "clip_range": lambda _: 0.})
        assert model.action_space.n == len(menu) + 1 and model.observation_space.shape == (env["N_OBS"],)
        provenance["checkpoints"][seed] = {"file": path.name, "path": str(path.relative_to(ROOT)), "steps": model.num_timesteps,
                                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for z in QUERIES:
            episode = env["MapEnv"](queries=[z], stops=False, shaping=None, points_cost="step", menu=menu)
            obs, _ = episode.reset(seed=0)
            decisions, done = {}, False
            while not done:
                p = env["next_point"](episode.m)
                action, _ = model.predict(obs, action_masks=episode.action_masks(), deterministic=True)
                decisions[p] = int(action)
                obs, _, terminated, truncated, _ = episode.step(action)
                done = terminated or truncated
            if episode.m["pending"]:
                raise RuntimeError(f"Incomplete map at {z}, seed {seed}")
            rep = env["report"](episode.m)
            rows.append(dict(seed=seed, ix=z[0], it=z[1], total=rep["points"] + episode.guess_points,
                             coarse=episode.guess_points, error=rep["error"], bound=rep["bound"],
                             policy_decisions=len(decisions)))
            if z == EXAMPLE:
                save_map(env, episode.m, env["evaluate"](episode.m), decisions, f"seed{seed}_map.npz")
            print(seed, z, rows[-1]["total"], f"{rows[-1]['error']:.2e}", flush=True)
    with (DATA / "query_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    # No-learning control at the same dt: every point takes its lowest-score admissible stencil
    # (the fixed five-point stencil of the Burgers figures is not admissible next to the inflow walls at 2x dt).
    rule = env["build_map"](EXAMPLE, env["lowest_score"])
    save_map(env, rule, env["evaluate"](rule), {}, "rule_map.npz")
    # Characteristic through z*: dx/dt = C_OU (x - X0), traced back to t = 0 (it may leave the domain through a wall).
    times = np.linspace(EXAMPLE[1] * env["dt"], 0, 101)
    xs = env["X0"] + (EXAMPLE[0] * env["dx"] - env["X0"]) * np.exp(env["C_OU"] * (times - times[0]))
    np.savetxt(DATA / "characteristic.csv", np.column_stack([times, xs]), delimiter=",", header="t,x", comments="")
    (DATA / "checkpoints.json").write_text(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
