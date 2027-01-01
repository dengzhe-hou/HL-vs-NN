"""Figures of the paper from numbers.json and results.json: official, gapdev, steps, curve. Parts without results stay empty."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from make_tables import D, P, M, S, FIVE, STEPS, pct
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelsize": 7, "axes.titlesize": 7.5})
MC = dict(zip(M, (("#1b76d2", "o"), ("#dc8969", "^"), ("#483e8c", "s"))))
POLICY = {"R1": ("#555555", "o"), "A": ("#483e8c", "s"), "B": ("#1b9e77", "^"), "C": ("#b8860b", "D"), "D": ("#c0398b", "v")}
DASHED = (0, (4, 2))
W = 6.3  # inches, the text width, so that font sizes print as set


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(here / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def gap(sec, a, b):
    x, y = pct(a, sec), pct(b, sec)
    return None if x is None or y is None else x - y


def letters(ax):
    for a, s in zip(ax, "abcdef"):
        a.annotate(s, (0, 1), xytext=(-5, 5), xycoords="axes fraction", textcoords="offset points", fontsize=8.5, fontweight="bold", ha="right")


def pending(a):
    a.text(0.5, 0.5, "results pending", transform=a.transAxes, ha="center", color="red")
    a.set_yticks([])


def margins(a, vals):
    lo, hi = min(vals), max(vals)
    e = max(0.12 * (hi - lo), 0.3)
    a.set_ylim(lo - e, hi + e)
    if lo - e < 0 < hi + e:
        a.axhline(0, color="#999999", lw=0.6)


# Official gap by coding model
fig, ax = plt.subplots(1, 5, figsize=(W, 1.75))
MK = ("o", "^", "D")
for a, (d, name) in zip(ax, FIVE):
    g = [[gap("official", f"{d}/{m}/nn/{s}", f"{d}/{m}/non_nn/{s}") for m in M] for s in S]
    p0 = gap("official", f"{d}/P0/nn/1", f"{d}/P0/non_nn/1")
    a.set_title(name.replace(" v2", ""))
    a.set_xlim(-0.3, 2.3), a.set_xticks(range(3), ["6", "6.2", "6.3"])
    if p0 is None or any(None in x for x in g):
        pending(a)
        continue
    for x, mk in zip(g, MK):
        a.plot(range(3), x, marker=mk, ms=3, lw=0.7, color="#1b76d2", alpha=0.8)
    a.plot(range(3), [sum(x) / 3 for x in zip(*g)], lw=2, color="#483e8c")
    a.axhline(p0, color="black", lw=0.8, ls=DASHED)
    margins(a, [p0, *(v for x in g for v in x if v == v)])
letters(ax)
ax[0].set_ylabel("Official gap (pp)")
fig.supxlabel("Coding model (gpt-*-astra)", fontsize=7, y=0.115)
fig.legend(handles=[Line2D([], [], marker=k, ms=3, lw=0.7, color="#1b76d2", label=f"Search {s}") for s, k in zip(S, MK)]
           + [Line2D([], [], lw=2, color="#483e8c", label="Mean"), Line2D([], [], lw=0.8, ls=DASHED, color="black", label="Starting programs")],
           loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.31, wspace=0.36)
save(fig, "official")

# Development gap by policy
fig, ax = plt.subplots(1, 3, figsize=(W, 1.75), sharey=True)
for a, (b, title) in zip(ax, (("C10-V100", "CIFAR-10, V100"), ("C10-A100", "CIFAR-10, A100"), ("C100-A100", "CIFAR-100, A100"))):
    run = [p for p in POLICY if any(g["batch"] == b and g["policy"] == p for g in D["gaps"])]
    a.axhline(D["p0_gaps"][b]["gap_pp"], color="black", lw=0.8, ls=DASHED)
    for g in D["gaps"]:
        if g["batch"] == b:
            c, k = POLICY[g["policy"]]
            a.plot(M.index(g["model"]) + 0.14 * (run.index(g["policy"]) - (len(run) - 1) / 2), g["gap_pp"], k, ms=4, mfc=c, mec="none")
    a.set_title(title)
    a.set_xlim(-0.5, 2.5), a.set_xticks(range(3), ["6", "6.2", "6.3"])
ax[0].set_ylim(0, 55)
ax[0].set_ylabel("Delivered gap (pp)")
letters(ax)
fig.supxlabel("Coding model (gpt-*-astra)", fontsize=7, y=0.12)
fig.legend(handles=[Line2D([], [], color=c, marker=k, ls="", ms=4, label=p if p == "R1" else "R1+" + p) for p, (c, k) in POLICY.items()]
           + [Line2D([], [], lw=0.8, ls=DASHED, color="black", label="Starting programs")],
           loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(left=0.07, right=0.995, top=0.89, bottom=0.32, wspace=0.08)
save(fig, "gapdev")

# Stepwise changes
fig, ax = plt.subplots(1, 2, figsize=(W, 1.87), sharey=True)
A = P["ablation"]
for a, k, lab in zip(ax, ("full", "previous"), ("From the complete program (pp)", "From the row above (pp)")):
    a.axvline(0, color="#999999", lw=0.6)
    for i, (s, _) in enumerate(STEPS):
        x = A["steps/" + s][k]
        a.plot(x["ci"], [i, i], color="#483e8c", lw=1)
        a.plot(x["diff"], i, "o", ms=3, color="#483e8c")
    a.set_xlabel(lab)
ax[0].set_yticks(range(len(STEPS)), [f"{i}. {n}".replace(r"$4\times4$", "4×4") for i, (_, n) in enumerate(STEPS, 1)])
ax[0].set_ylim(len(STEPS) - 0.5, -0.5)
letters(ax)
fig.subplots_adjust(left=0.36, right=0.99, top=0.894, bottom=0.201, wspace=0.08)  # room for the axis titles
save(fig, "steps")

# Gap by amount of data
fig, ax = plt.subplots(1, 5, figsize=(W, 1.65))
Q = (1, 10, 100)
for a, (d, name) in zip(ax, FIVE):
    a.set_title(name.replace(" v2", ""))
    a.set_xscale("log"), a.set_xlim(0.7, 143), a.set_xticks(Q, ["1", "10", "100"]), a.minorticks_off()
    p0 = [gap("curve", f"{d}/P0/nn/{q}", f"{d}/P0/non_nn/{q}") for q in Q]
    g = {m: [[gap("curve", f"{d}/{m}/nn/{s}/{q}", f"{d}/{m}/non_nn/{s}/{q}") for s in S] for q in Q] for m in M}
    if None in p0 or all(None in v for x in g.values() for v in x):
        pending(a)
        continue
    a.plot(Q, p0, lw=0.8, ls=DASHED, color="black")
    for i, m in enumerate(M):
        c, k = MC[m]
        q = [x * 1.12 ** (i - 1) for x in Q]
        g[m] = [[float("nan")] * 3 if None in v else v for v in g[m]]  # a point that is scored later stays empty
        a.plot(q, [sum(v) / 3 for v in g[m]], marker=k, ms=3, lw=1, color=c)
        for x, v in zip(q, g[m]):
            a.plot([x, x], [min(v), max(v)], lw=0.8, color=c)
    margins(a, [v for v in p0 + [w for x in g.values() for y in x for w in y] if v == v])
letters(ax)
ax[0].set_ylabel("Official gap (pp)")
fig.supxlabel("Share of the fitting set (%)", fontsize=7, y=0.12)
fig.legend(handles=[Line2D([], [], marker=k, ms=3, lw=1, color=c, label=m) for m, (c, k) in MC.items()]
           + [Line2D([], [], lw=0.8, ls=DASHED, color="black", label="Starting programs")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.035))
fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.33, wspace=0.36)
save(fig, "curve")
