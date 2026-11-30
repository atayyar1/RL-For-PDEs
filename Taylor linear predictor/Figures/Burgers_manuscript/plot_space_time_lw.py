"""Add the matched-grid LW dependence cone to the saved Burgers geometry panels."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from evaluate_classical import code, stage_count
from plot_burgers import DATA, DT, DX, INK, SEEDS, Z, panel, save


def lw_map():
    env = {"np": np}
    setup = code("15. Backward Burgers Standalone state reduced.ipynb", 3)
    exec(setup[:setup.index("r_, nu_")], env)
    exec(code("15.9 comparisons for paper.ipynb", 1), env)
    nx = env["nx"]
    x = np.arange(nx) * DX
    tstar = Z[1] * DT
    budget, error = json.loads((DATA / "classical.json").read_text())["25,50"]["LW"][4]
    steps = stage_count(nx, Z[0] * DX, 1, budget)
    tau = tstar / steps
    step = env["schemes"](nx)["LW"][0]
    field = [env["u0"](x)]
    for j in range(steps):
        u = step(field[-1], tau, j * tau)
        u[0], u[-1] = env["g_left"]((j+1)*tau), env["g_right"]((j+1)*tau)
        field.append(u)
    root = (Z[0], steps)
    nodes = [root]
    ids = {root: 0}
    edges = []
    computed = 0
    for i, j in nodes:
        if j == 0 or i in (0, nx-1):
            continue
        computed += 1
        for k in (i-1, i, i+1):
            parent = (k, j-1)
            if parent not in ids:
                ids[parent] = len(nodes)
                nodes.append(parent)
            edges.append((ids[i,j], ids[parent]))
    actual = abs(field[-1][Z[0]] - env["u_true"](Z[0]*DX, tstar)[0])
    assert computed == budget and np.isclose(actual, error, atol=1e-12, rtol=0)
    print(f"LW: {steps} steps, dt={tau:.9f}, {computed} updates, error={actual:.8g}; GFDM dt={DT:.9f}")
    return dict(nodes=np.array(nodes), edges=np.array(edges), u=np.array([field[j][i] for i,j in nodes]), n_computed=computed), tau, float(env["u_true"](Z[0]*DX, tstar)[0])


def sci(v):
    """2.70e-03 -> 2.7 \u00d7 10\u207b\u00b3 in mathtext."""
    e = int(np.floor(np.log10(v)))
    return rf"{v / 10**e:.1f}\times10^{{{e}}}"


def main():
    lw, tau, reference = lw_map()
    fixed = np.load(DATA / "fixed_map.npz")
    learned = {s: np.load(DATA / f"seed{s}_map.npz") for s in SEEDS}
    datasets = [lw, fixed, *learned.values()]
    norm = Normalize(min(m["u"].min() for m in datasets), max(m["u"].max() for m in datasets))
    for seed in SEEDS:
        fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45), sharex=True, sharey=True, layout="constrained")
        panels = [(lw, tau, "Lax\u2013Wendroff (largest stable $\\Delta t$)"),
                  (fixed, DT, "Backward map, fixed stencil"),
                  (learned[seed], DT, f"Backward map, learned (seed {seed})")]
        for ax, letter, (m, dt, title) in zip(axes, "abc", panels):
            xy = m["nodes"] * [DX, dt]
            ax.add_collection(LineCollection(xy[m["edges"]], colors="#607782", linewidths=.28, alpha=.24))
            sc = ax.scatter(*xy.T, c=m["u"], s=3.3, cmap="plasma", norm=norm, linewidths=0)
            ax.scatter(Z[0]*DX, Z[1]*DT, s=80, marker="*", color="white", edgecolor=INK, lw=.9, zorder=5)
            ax.set(xlim=(-.018, 1.018), ylim=(-.005, Z[1]*DT*1.04), xlabel="$x$")
            ax.set_title(f"{letter}   {title}", loc="left", pad=17, fontweight="semibold")
            root = np.all(m["nodes"] == (Z[0], round(Z[1]*DT/dt)), axis=1)
            error = abs(m["u"][root].item() - reference)
            ax.text(0, 1.015, rf'{int(m["n_computed"]):,} points$\;\cdot\;\Delta t = {dt / tau:.2f}\,\Delta t_{{\mathrm{{LW}}}}'
                    rf'\;\cdot\;$error ${sci(error)}$', transform=ax.transAxes, va="bottom", fontsize=7, color="#4A5A66")
        axes[0].set_ylabel("$t$")
        fig.colorbar(sc, ax=axes, label=r"Solution value $u$", shrink=.84, pad=.025, aspect=26)
        save(fig, f"07_space_time_maps_lw_seed{seed}")


if __name__ == "__main__":
    main()

