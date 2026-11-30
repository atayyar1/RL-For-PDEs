"""Replay the supplied multi-query checkpoints with the notebook 15 environment."""
import csv
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
NOTEBOOK = ROOT / "15. Backward Burgers Standalone state reduced.ipynb"
QUERIES = [(i, n) for n in (25, 50, 75) for i in (12, 25, 38)]
EXAMPLE = (25, 50)  # Middle of the test grid, chosen independently of error.
SEEDS = (1, 3, 5)


def notebook_environment():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    # Stop each cell before its interactive demonstrations. No training is run.
    sections = [(1, None), (3, "from scipy.interpolate import CubicSpline"),
                (5, None), (7, "U = lambda"), (9, "rng ="),
                (11, "for z in [(10"), (13, "z = (25, 37)"),
                (15, "z = (25, 37)"), (17, "n1 ="), (19, "z = (25, 37)"),
                (21, "\nz = (25, 37)")]
    env = {}
    for index, stop in sections:
        source = "".join(cells[index]["source"]).replace("%matplotlib inline", "")
        if stop:
            source = source[:source.index(stop)]
        exec(compile(source, f"{NOTEBOOK.name}:cell{index}", "exec"), env)
    return env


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
    xy = np.array(nodes)
    u = np.array([values[p] if p in values else env["Ug"](p) for p in nodes])
    influence = np.zeros(len(nodes))
    influence[lookup[mesh["z_star"]]] = 1
    for (i, j), w in zip(edges, weights):
        influence[j] += influence[i] * w
    assert np.isclose(influence[len(parents):].sum(), 1, atol=1e-7)
    np.savez_compressed(DATA / basename, nodes=xy, edges=edges, u=u, beta=influence,
                        actions=[action_ids.get(p, -1) for p in parents],
                        n_computed=len(parents), dx=env["dx"], dt=env["dt"])


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = notebook_environment()
    menu = env["MENU"]
    np.save(DATA / "menu.npy", np.asarray(env["WINDOW"])[np.array(menu)])
    reference = json.loads((ROOT / "Figures/burgers_fig3_data.json").read_text())
    provenance = {"notebook": NOTEBOOK.name, "training_menu_queries": env["Z_MULTI"],
                  "example_query": EXAMPLE, "checkpoints": {}}
    rows = []
    for seed in SEEDS:
        path = ROOT / "agents" / f"burgers_multi_obs54_seed{seed}_best.zip"
        # Only the saved inference policy is required; skip deserializing training schedules.
        model = env["MaskablePPO"].load(path, device="cpu",
                    custom_objects={"lr_schedule": lambda _: 0., "clip_range": lambda _: 0.})
        assert model.action_space.n == len(menu) + 1 and model.observation_space.shape == (54,)
        provenance["checkpoints"][seed] = {"file": path.name, "steps": model.num_timesteps,
                                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for z in QUERIES:
            episode = env["MapEnv"](queries=[z], menu=menu)
            obs, _ = episode.reset(seed=0)
            decisions = {}
            done = False
            while not done:
                p = env["next_point"](episode.m)
                action, _ = model.predict(obs, action_masks=episode.action_masks(), deterministic=True)
                decisions[p] = int(action)
                obs, _, terminated, truncated, _ = episode.step(action)
                done = terminated or truncated
            if episode.m["pending"]:
                raise RuntimeError(f"Incomplete map at {z}, seed {seed}")
            rep = env["report"](episode.m)
            row = dict(seed=seed, ix=z[0], it=z[1], total=rep["points"] + episode.guess_points,
                       coarse=episode.guess_points, error=rep["error"], bound=rep["bound"],
                       policy_decisions=len(decisions))
            key = f"{z[0]},{z[1]}"
            old = reference["agents"].get(str(seed), {}).get(key, {})
            if old and (old["total"] != row["total"] or not np.isclose(old["error"], row["error"], atol=1e-10)):
                print("Saved figure cache differs; using fresh replay:", seed, z, flush=True)
            rows.append(row)
            if z == EXAMPLE:
                save_map(env, episode.m, env["evaluate"](episode.m), decisions, f"seed{seed}_map.npz")
            print(seed, z, row["total"], flush=True)
    with (DATA / "query_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fixed = env["build_map"](EXAMPLE, env["wide"])
    save_map(env, fixed, env["evaluate"](fixed), {}, "fixed_map.npz")
    z = EXAMPLE
    times = np.linspace(z[1]*env["dt"], 0, 101)
    sol = solve_ivp(lambda t, x: env["u_true"](x,t), (times[0], 0.), [z[0]*env["dx"]],
                    t_eval=times, rtol=1e-8, atol=1e-10)
    assert sol.success
    np.savetxt(DATA / "characteristic.csv", np.column_stack([times, sol.y[0]]),
               delimiter=",", header="t,x", comments="")
    (DATA / "checkpoints.json").write_text(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
