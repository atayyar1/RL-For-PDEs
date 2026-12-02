"""KS, 3x IC, n_x = 50, z* = (ix 25, t* 0.25): explicit schemes at their stable dts vs the backward map (greedy, lam 1)
with exact derivatives (oracle) and with the pass-1 guess (a priori). Points include pass 1.
Explicit numbers: ks_expl.py (Nov 25), re-run Dec 2; runs with max grid error > 1 (blown up) are left out."""
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXPLICIT = {  # (dt, cone points, error at z*)
    "FTCS (Euler + FD2)": [(0.00625, 1563, 1.01e-3), (0.00556, 1793, 1.68e-3), (0.005, 2023, 1.84e-3), (0.00417, 2483, 2.07e-3),
                           (0.00313, 3403, 2.37e-3), (0.0025, 4323, 2.55e-3), (0.00167, 6623, 2.79e-3), (0.00125, 8923, 2.91e-3)],
    "RK4 + FD2": [(0.00758, 1430, 3.26e-3), (0.00714, 1522, 3.27e-3), (0.00625, 1752, 3.27e-3), (0.005, 2212, 3.27e-3),
                  (0.00417, 2672, 3.27e-3), (0.00313, 3592, 3.27e-3), (0.0025, 4512, 3.27e-3), (0.00167, 6812, 3.27e-3),
                  (0.00125, 9112, 3.27e-3)],
}
COLORS = {"FTCS (Euler + FD2)": "#eb6834", "RK4 + FD2": "#e87ba4"}
DT_COLORS = {0.005: "#1b4f8f", 0.01: "#2a78d6", 0.025: "#6aa6ea", 0.05: "#a9cdf5"}


def main():
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(HERE / "data" / "ks_ap_*.json")))]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for name, rows in EXPLICIT.items():
        _, P, E = zip(*rows)
        ax.plot(P, E, color=COLORS[name], lw=1, ls="-.", marker=".", ms=3)
        ax.scatter(P[0], E[0], s=55, facecolor="none", edgecolor=COLORS[name], lw=1, label=f"{name}, largest stable dt (ringed)")
    oracle = sorted({(r["dt"], r["oracle_points"], r["oracle_error"]) for r in runs})
    ax.plot([o[1] for o in oracle], [o[2] for o in oracle], color="#555", lw=1, ls="--", marker="x", ms=5,
            label="backward map, exact derivatives (oracle)")
    for dt, color in DT_COLORS.items():
        sel = {(r["total"], r["error"]) for r in runs if abs(r["dt"] - dt) < 1e-9}
        ax.scatter(*zip(*sel), s=26, color=color, edgecolor="white", lw=.4, zorder=4,
                   label=f"backward map, pass-1 guess, dt = {dt} ({dt / 0.0076:.1f}x RK4 limit)")
    ax.axhline(3.3e-3, color="#999", lw=.6, ls=":")
    ax.text(9000, 3.45e-3, "FD2 spatial floor", ha="right", fontsize=7, color="#777")
    ax.set(xscale="log", yscale="log", xlabel="points evaluated (map + pass 1)", ylabel="error at $z^*$",
           title="KS, 3x IC, $n_x$ = 50, $z^*$ = (0.51, 0.25)")
    ax.grid(lw=.4, color="#e4e3df")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"ks_apriori.{ext}", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
