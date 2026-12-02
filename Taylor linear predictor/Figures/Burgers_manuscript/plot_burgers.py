"""Rebuild all publication figures from the accompanying numerical data."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEEDS = (1, 3, 5)
MARKERS = ("o", "s", "^")
SEED_COLORS = ("#161616", "#D93429", "#783DB9")
SCHEMES = ("FTCS", "LW", "RK2+FD2", "RK4+FD2")
NAMES = ("FTCS", "Lax–Wendroff", "RK2 + FD2", "RK4 + FD2")
PALETTE = ("#1376B8", "#DD8400", "#008568", "#84868D")
SHAPES = ("#0069BB", "#D84C00", "#008758", "#893CAF")
INK = "#233442"
DX, DT = 1/49, .5/137
Z = (25, 50)
QUERIES = [(i,j) for j in (25,50,75) for i in (12,25,38)]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "axes.labelcolor": INK, "text.color": INK,
    "axes.titlecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#8D9AA3", "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .65, "xtick.major.size": 3,
    "ytick.major.size": 3, "legend.frameon": False, "legend.fontsize": 7,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
})


def save(fig, name):
    for ext in ("pdf", "png"):
        target = HERE / f"{name}.{ext}"
        temporary = target.with_suffix(f".{ext}.tmp")
        fig.savefig(temporary, format=ext, dpi=450, bbox_inches="tight", pad_inches=.055)
        temporary.replace(target)
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=7, fontweight="semibold")


def grid(ax):
    ax.grid(which="major", lw=.45, color="#DCE3E6")
    ax.set_axisbelow(True)


def get_results():
    with (DATA / "query_metrics.csv").open() as f:
        rows = {(int(r["seed"]),int(r["ix"]),int(r["it"])):
                (int(r["total"]),float(r["error"])) for r in csv.DictReader(f)}
    cl = json.loads((DATA / "classical.json").read_text())
    return rows, {tuple(map(int,k.split(","))):v for k,v in cl.items()}


def refinement(rows,cl):
    examples = ((12,25), (25,50), (38,75))
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.1), sharex=True, sharey=True,
                             layout="constrained")
    for ax, query, letter in zip(axes, examples, "abc"):
        for k, (name, label, color, marker) in enumerate(zip(SCHEMES, NAMES, PALETTE, ("P","X","D","v"))):
            pts, err = zip(*cl[query][name])
            ax.plot(pts, err, marker=marker, ms=3, lw=1.15, color=color, label=label,
                    ls=("-", "--", "-.", ":")[k])
            ax.scatter(pts[4], err[4], s=40, facecolors="none", edgecolors=color, lw=.75)
        for seed, marker, color in zip(SEEDS, MARKERS, SEED_COLORS):
            ax.scatter(*rows[seed,*query], marker=marker, s=43, color=color,
                       edgecolors="white", lw=.6, zorder=4, label=f"RL seed {seed}")
        ax.set(xscale="log", yscale="log")
        panel(ax, letter, rf"$z^*=({query[0]},{query[1]})$")
        grid(ax)
    axes[0].set_ylabel("Absolute query error")
    axes[1].set_xlabel("Total point evaluations")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=4, columnspacing=1.4)
    save(fig,"00_cost_accuracy")


def performance(rows, cl):
    # Display the measured n_x=50 baseline values, all at the exact query nodes.
    fig, axes = plt.subplots(3,3,figsize=(7.15,5.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.985,bottom=.11,top=.88,hspace=.31,wspace=.15)
    for ax, (ix,it) in zip(axes.flat,QUERIES):
        for method, color, marker in zip(SCHEMES,PALETTE,("P","X","D","v")):
            ax.scatter(*cl[ix,it][method][4],s=30,c=color,marker=marker,lw=.55,
                       edgecolors="white",zorder=3,label=NAMES[SCHEMES.index(method)])
        for seed,marker,color in zip(SEEDS,MARKERS,SEED_COLORS):
            ax.scatter(*rows[seed,ix,it],s=34,c=color,marker=marker,lw=.65,
                       edgecolors="white",zorder=4,label=f"RL seed {seed}")
        ax.set(xscale="log",yscale="log")
        ax.set_title(rf"$x^*={ix*DX:.3f},\;t^*={it*DT:.3f}$",loc="left",fontsize=8)
        grid(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.54,1.0),ncols=4,
               columnspacing=1.4,handletextpad=.25)
    fig.supxlabel("Total point evaluations",fontsize=9,y=.03)
    fig.supylabel("Absolute query error",fontsize=9,x=.01)
    save(fig,"01_error_vs_points")

    fig, axes = plt.subplots(1,2,figsize=(7.05,3.1),sharey=True,layout="constrained")
    for j,ax in enumerate(axes):
        for m,method in enumerate(SCHEMES):
            for k,(seed,mark,color) in enumerate(zip(SEEDS,MARKERS,SEED_COLORS)):
                ratios = [rows[seed,*q][j] / cl[q][method][4][j] for q in QUERIES]
                y = m + (k-1)*.17
                ax.scatter(ratios, [y]*len(ratios),s=8,c=color,alpha=.24,linewidths=0)
                ax.scatter(np.exp(np.mean(np.log(ratios))),y,s=30,marker=mark,
                           color=color,edgecolor="white",lw=.45,zorder=3)
        ax.axvline(1,color=INK,ls="--",lw=.8)
        ax.set(xscale="log",yticks=range(len(SCHEMES)),yticklabels=NAMES,xlabel="RL / classical scheme")
        ax.grid(axis="x",lw=.45,color="#DCE3E6")
        panel(ax,"ab"[j],("Point count","Absolute error")[j])
    axes[0].invert_yaxis()
    handles=[Line2D([],[],marker=m,color=c,ls="",ms=5,label=f"Seed {s}")
             for s,m,c in zip(SEEDS,MARKERS,SEED_COLORS)]
    axes[0].legend(handles=handles,ncols=3,loc="upper left",bbox_to_anchor=(0,-.2))
    save(fig,"02_paired_comparisons")


def mesh_figure(maps, seed):
    fig,axs = plt.subplots(1,2,figsize=(7.1,3.2),sharex=True,sharey=True,layout="constrained")
    pair = (maps["fixed"], maps[seed])
    norm = Normalize(min(m["u"].min() for m in maps.values()), max(m["u"].max() for m in maps.values()))
    for ax,m,title,letter in zip(axs,pair,("Fixed five-point stencil",f"Learned stencils · seed {seed}"),"ab"):
        xy = m["nodes"]*[DX,DT]
        links=LineCollection(xy[m["edges"]],colors="#607782",linewidths=.28,alpha=.24)
        ax.add_collection(links)
        sc=ax.scatter(*xy.T,c=m["u"],s=3.3,cmap="plasma",norm=norm,linewidths=0)
        ax.scatter(Z[0]*DX,Z[1]*DT,s=69,marker="*",color="white",edgecolor=INK,lw=.9,zorder=5)
        ax.set(xlim=(-.018,1.018),ylim=(-.005,Z[1]*DT*1.07),xlabel="$x$")
        panel(ax,letter,title)
        ax.text(.02,.97,f'{int(m["n_computed"]):,} map points',transform=ax.transAxes,va="top",fontsize=7)
    axs[0].set_ylabel("$t$")
    fig.colorbar(sc,ax=axs,label=r"Solution value $u$",shrink=.84,pad=.025,aspect=26)
    save(fig, "03_space_time_maps" if seed == 1 else f"03_space_time_maps_seed{seed}")


def draw_choices(fig, cell, maps, seed, ratios=(1.03, 1), column=False, title=None):
    """Choice map (panel a) and diagrams of the four most frequent shapes (2x2, or one column), inside one gridspec cell."""
    menu=np.load(DATA / "menu.npy")
    ids=maps[seed]["actions"]
    counter=Counter(int(i) for i in ids if i>=0)
    common=counter.most_common(4)
    outer=cell.subgridspec(1,2,width_ratios=ratios)
    ax=fig.add_subplot(outer[0]); forms=outer[1].subgridspec(4,1) if column else outer[1].subgridspec(2,2)
    xy=maps[seed]["nodes"][:len(ids)]*[DX,DT]
    ax.scatter(*xy.T,s=4,c="#BAC6CC",linewidths=0)
    ax.scatter(*xy[ids<0].T,s=5,c="#697783",marker="x",lw=.5)
    for k,((idx,count),color) in enumerate(zip(common,SHAPES)):
        ax.scatter(*xy[ids==idx].T,c=color,s=6.0,linewidths=0)
        bx=fig.add_subplot(forms[k,0] if column else forms[k//2,k%2]); offsets=menu[idx]
        candidates=np.array([(i,j) for i in range(-3,4) for j in (-3,-2,-1)])
        bx.scatter(*candidates.T,c="#C9D3D8",s=8,linewidths=0)
        bx.add_collection(LineCollection([[o,(0,0)] for o in offsets],colors=color,lw=1,alpha=.7))
        bx.scatter(*offsets.T,c=color,s=22,zorder=3,linewidths=0)
        bx.scatter(0,0,marker="*",s=40,color=INK)
        bx.set(xlim=(-3.5,3.5),ylim=(-3.4,.4),aspect="equal",xticks=[-3,0,3],yticks=[-3,-2,-1,0])
        bx.set_title(f"Shape {k+1}   {count/sum(counter.values()):.1%}",loc="left",fontsize=7 if column else 8,color=color)
        if column: bx.tick_params(labelsize=6); bx.set_yticks([-3,0]); bx.set_xticks([-3,0,3] if k==3 else [])
        if k==3 or (k==2 and not column): bx.set_xlabel(r"$\Delta i$")
        if column or k%2==0: bx.set_ylabel(r"$\Delta n$",labelpad=1 if column else None)
    ax.set(xlabel="$x$",ylabel="$t$",xlim=(-.015,1.015),ylim=(-.003,Z[1]*DT*1.05))
    panel(ax,"a",title or f"Stencil choices · seed {seed}")
    ax.legend(handles=[Line2D([],[],marker="o",ls="",color="#BAC6CC",label="Other choices",ms=4),
                       Line2D([],[],marker="x",ls="",color="#697783",label="Forced",ms=4)],
              loc="upper right",handletextpad=.25)


def stencil_figure(maps, seed):
    fig=plt.figure(figsize=(7.05,3.65),layout="constrained")
    draw_choices(fig, fig.add_gridspec(1,1)[0], maps, seed)
    save(fig, "04_stencil_choices" if seed == 1 else f"04_stencil_choices_seed{seed}")


def influence_profile(d):
    """Per computed time level: t, |beta|-weighted mean x and weighted standard deviation in x."""
    n=int(d["n_computed"]); xy=d["nodes"][:n]
    weights=np.abs(d["beta"][:n]); centres=[]; widths=[]; times=[]
    for it in np.unique(xy[:,1]):
        which=xy[:,1]==it; w=weights[which]; x=xy[which,0]*DX
        if w.sum()==0: continue
        centre=np.average(x,weights=w)
        centres.append(centre); widths.append(np.sqrt(np.average((x-centre)**2,weights=w)))
        times.append(it*DT)
    return times,centres,widths


def physical_figure(maps):
    char=np.loadtxt(DATA/"characteristic.csv",delimiter=",",skiprows=1)
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.15),sharey=True,layout="constrained")
    for key,color in zip(("fixed",*SEEDS),("#757D82",*SEED_COLORS)):
        times,centres,widths=influence_profile(maps[key])
        for ax,vals in zip(axes,(centres,widths)):
            ax.plot(vals,times,color=color,lw=1.25,alpha=.95,
                    linestyle={"fixed": ":", 1:"-", 3:"--", 5:"-."}[key],
                    label="Fixed five-point" if key=="fixed" else f"Seed {key}")
    axes[0].plot(char[:,1],char[:,0],color="#007F83",ls="--",lw=1.15,label="Characteristic")
    axes[0].set(xlabel="Position, $x$",ylabel="Time, $t$")
    axes[1].set_xlabel("Weighted standard deviation in $x$")
    for ax,letter,title in zip(axes,"ab",("Centre of influence","Width of influence")):
        panel(ax,letter,title); grid(ax)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=5)
    save(fig,"05_characteristic_and_spread")


if __name__=="__main__":
    rows,cl=get_results()
    refinement(rows,cl)
    performance(rows,cl)
    maps={s:np.load(DATA/f"seed{s}_map.npz") for s in SEEDS}
    maps["fixed"]=np.load(DATA/"fixed_map.npz")
    for seed in SEEDS:
        mesh_figure(maps, seed)
        stencil_figure(maps, seed)
    physical_figure(maps)
