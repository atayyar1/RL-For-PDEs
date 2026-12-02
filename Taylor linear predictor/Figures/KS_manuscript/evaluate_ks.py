"""KS evaluation, one notebook load (~3 min): classical schemes at the same dx (largest stable dt, refined),
the reference (fixed-stencil) and greedy maps, and every available seed's best.zip on the 3x3 test grid.
Usage: python evaluate_ks.py            (seeds whose best.zip exists; re-run when seed 5 is done)"""
import csv
import json

import numpy as np
import torch

import classical_ks as C
from ks_env import DATA, EXAMPLE, SEEDS, load_agent, notebook_environment, play, rule_map, run_folder, save_map

QUERIES = [(i, n) for n in (6, 10, 14) for i in (12, 25, 38)]          # t* = 0.15, 0.25, 0.35; x* = 0.24, 0.51, 0.78
FACTORS = (1, 2, 3, 4, 6, 8, 16)                                       # dt = largest stable dt / factor


def main():
    torch.set_num_threads(1)
    DATA.mkdir(exist_ok=True)
    env = notebook_environment()
    dx, dt = env["dx"], env["dt"]
    # ── classical: largest stable dt per t*, then refined; error at each query ──
    walls = C.wall_data(env)
    classical, stable = {}, {}
    for n in sorted({z[1] for z in QUERIES}):
        T = n * dt
        for scheme in C.REACH:
            N = C.largest_stable_steps(env, scheme, T, walls)
            stable[f"{scheme}|{n}"] = N
            for f in FACTORS:
                field = C.solve(env, scheme, N * f, T, walls)
                for z in [q for q in QUERIES if q[1] == n]:
                    err = abs(field[-1][z[0]] - env["u_true"](z[0] * dx, T)[0])
                    pts = C.cone(env, scheme, z, N * f)[2]
                    classical.setdefault(f"{z[0]},{z[1]}", {}).setdefault(scheme, []).append([T / (N * f), pts, float(err)])
                if f == 1 and scheme == "RK4 + FD2" and n == EXAMPLE[1]:            # the cone for the space-time figure
                    nodes, edges, computed = C.cone(env, scheme, EXAMPLE, N)
                    np.savez_compressed(DATA / "rk4_cone.npz", nodes=np.array(nodes), edges=np.array(edges),
                                        u=np.array([field[j][i] for i, j in nodes]), n_computed=computed, dt=T / N)
            print(scheme, f"t* = {T:.2f}: largest stable dt {T / N:.5f} ({N} steps)", flush=True)
    (DATA / "classical.json").write_text(json.dumps({"stable_steps": stable, "factors": FACTORS, "queries": classical}))
    # ── rule maps on the pass-1 guess: reference (fixed stencil) and greedy ──
    rows = []
    for name, rule in [("reference", env["wide"]), ("greedy", env["greedy_rule"](1.0))]:
        for z in QUERIES:
            m, n1 = rule_map(env, z, rule)
            rep = env["report"](m)
            rows.append(dict(method=name, ix=z[0], it=z[1], total=rep["points"] + n1, coarse=n1,
                             error=rep["error"], bound=rep["bound"]))
            if z == EXAMPLE:
                save_map(env, m, env["evaluate"](m), {}, f"{name}_map.npz")
        print(name, "done", flush=True)
    # ── agents ──
    for seed in SEEDS:
        try:
            run_folder(seed)
            if not (run_folder(seed) / "final.zip").exists():
                print(f"seed {seed}: still training, skipped"); continue
            model = load_agent(env, seed)
        except FileNotFoundError:
            print(f"seed {seed}: no run, skipped"); continue
        for z in QUERIES:
            episode, decisions = play(env, model, z)
            rep = env["report"](episode.m)
            rows.append(dict(method=f"seed{seed}", ix=z[0], it=z[1], total=rep["points"] + episode.guess_points,
                             coarse=episode.guess_points, error=rep["error"], bound=rep["bound"]))
            if z == EXAMPLE:
                save_map(env, episode.m, env["evaluate"](episode.m), decisions, f"seed{seed}_map.npz")
            print(seed, z, rows[-1]["total"], f"{rows[-1]['error']:.2e}", flush=True)
    with (DATA / "query_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
