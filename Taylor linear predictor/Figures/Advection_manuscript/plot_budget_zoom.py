"""Full advection refinement curves and an enlarged view of each policy budget."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from plot_advection import (SCHEMES, NAMES, PALETTE, SEEDS, MARKERS, SEED_COLORS,
                          QUERIES, get_results, grid, save)


def at_budget(records, points):
    # Point counts need not grow with n (a finer grid can allow a larger stable dt, or small cones coincide):
    # sort by cost and keep the lower error at equal cost.
    best = {}
    for c, e in records:
        best[c] = min(e, best.get(c, np.inf))
    costs, errors = np.array(sorted(best.items())).T
    if not costs[0] <= points <= costs[-1]:       # outside the grids' range: no classical curve to compare with
        return np.nan
    return np.exp(np.interp(np.log(points), np.log(costs), np.log(errors)))


def main():
    rows, classical = get_results()
    fig, axes = plt.subplots(2, 3, figsize=(8.3, 4.8), sharex="row", sharey="row",
                             layout="constrained")
    examples = ((12,7), (25,17), (38,25))
    budgets = [rows[s,*q][0] for q in examples for s in SEEDS]
    lo, hi = min(budgets)*.78, max(budgets)*1.28
    visible = [rows[s,*q][1] for q in examples for s in SEEDS]
    for q in examples:
        for method in SCHEMES:
            records = classical[q][method]
            visible.extend(e for n,e in records if lo <= n <= hi)
            visible.extend(v for v in (at_budget(records,n) for n in (lo,hi)) if np.isfinite(v))
    bottom, top = min(visible)*.77, max(visible)*1.28
    for col,q in enumerate(examples):
        full, zoom = axes[:,col]
        for ax in (full,zoom):
            for method,label,c,m,ls in zip(SCHEMES,NAMES,PALETTE,"PXDv",("-","--","-.",":")):
                n,e = np.asarray(classical[q][method]).T
                ax.plot(n,e,color=c,marker=m,ms=3,lw=1.15,ls=ls,label=label)
            for seed,m,c in zip(SEEDS,MARKERS,SEED_COLORS):
                ax.scatter(*rows[seed,*q],s=47,marker=m,c=c,edgecolors="white",lw=.65,
                           zorder=5,label=f"RL seed {seed}")
            ax.set(xscale="log",yscale="log")
            grid(ax)
        full.set_title(rf"$z^*=({q[0]}, {q[1]})$",loc="left")
        full.add_patch(Rectangle((lo,bottom),hi-lo,top-bottom,fill=False,
                                 edgecolor="#566574",lw=.8,linestyle="--"))
        zoom.set(xlim=(lo,hi),ylim=(bottom,top))
    axes[0,0].set_ylabel("Full range\nAbsolute query error")
    axes[1,0].set_ylabel("Budget detail\nAbsolute query error")
    axes[1,0].xaxis.set_major_locator(LogLocator(base=10,subs=[1,2,5]))
    axes[1,0].xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:,.0f}"))
    axes[1,0].xaxis.set_minor_formatter(NullFormatter())
    axes[1,1].set_xlabel("Total point evaluations")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=4)
    save(fig,"06_cost_accuracy_zoom")
    wins = 0
    for q in QUERIES:
        for seed in SEEDS:
            n,e = rows[seed,*q]
            wins += e < np.nanmin([at_budget(classical[q][m],n) for m in SCHEMES])
    print(f"Below all four interpolated curves: {wins}/27")
    for q in examples:
        print(q,[round(rows[s,*q][1]/np.nanmin([at_budget(classical[q][m],rows[s,*q][0])
                                        for m in SCHEMES]),2) for s in SEEDS])


if __name__=="__main__":
    main()
