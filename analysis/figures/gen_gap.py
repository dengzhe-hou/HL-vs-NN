"""Figure 1: every valid candidate and every delivered gap, from numbers.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
D = json.loads((here.parent / "numbers.json").read_text())
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelsize": 7.5,
                     "axes.titlesize": 7.5})
MODELS = ["gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"]
BATCHES = [("C10-V100", "CIFAR-10, V100 (R1 and A only)"), ("C10-A100", "CIFAR-10, A100"),
           ("C100-A100", "CIFAR-100, A100")]
ROUTE = {"nn": ("#1b76d2", "o", "Neural"), "non_nn": ("#dc8969", "^", "Non-neural")}
POLICY = {"R1": ("#555555", "o"), "A": ("#483e8c", "s"), "B": ("#1b9e77", "^"),
          "C": ("#b8860b", "D"), "D": ("#c0398b", "v")}
OFF = dict(zip(POLICY, (-0.28, -0.14, 0, 0.14, 0.28)))

# 6.3 in = 160 mm, the text width of the manuscript, so font sizes print as set.
fig, ax = plt.subplots(2, 3, figsize=(6.3, 4.1), sharey="row")
for j, (b, title) in enumerate(BATCHES):
    top, bot = ax[0, j], ax[1, j]
    shift = sum(OFF[g] for g in OFF if any(r["batch"] == b and r["group"] == g for r in D["rows"]))
    shift /= len({r["group"] for r in D["rows"] if r["batch"] == b})  # centre the groups that were run on the tick
    for route, (c, m, _) in ROUTE.items():
        top.axhline(D["p0"][b][route]["select"] / 50, color=c, lw=0.9, ls=(0, (4, 2)))
        for r in D["rows"]:
            if r["batch"] == b and r["route"] == route and r["valid"]:
                x = MODELS.index(r["model"]) + OFF[r["group"]] - shift + (r["index"] - 1.5) * 0.025
                top.plot(x, r["select"] / 50, m, ms=2.6, mfc=c, mec="none", alpha=0.75)
                if r["constant"]:
                    top.annotate("constant class 0", (x, r["select"] / 50), xytext=(5, 0), textcoords="offset points",
                                 va="center", fontsize=6.5)
    bot.axhline(D["p0_gaps"][b]["gap_pp"], color="black", lw=0.9, ls=(0, (4, 2)))
    for g in D["gaps"]:
        if g["batch"] == b:
            c, m = POLICY[g["policy"]]
            bot.plot(MODELS.index(g["model"]) + OFF[g["policy"]] - shift, g["gap_pp"], m, ms=4, mfc=c, mec="none")
    top.set_title(title)
    for a in (top, bot):
        a.set_xlim(-0.5, 2.5)
        a.set_xticks(range(3), ["6", "6.2", "6.3"])
    bot.set_xlabel("Coding model (gpt-*-astra)")
    for a, s in ((top, "abc"[j]), (bot, "def"[j])):
        a.text(-0.10, 1.04, s, transform=a.transAxes, fontsize=8.5, fontweight="bold")
ax[0, 0].set_ylim(0, 100)
ax[0, 0].set_ylabel("Select accuracy (%)")
ax[1, 0].set_ylim(0, 55)
ax[1, 0].set_ylabel("Delivered gap,\nneural minus non-neural (pp)")
h1 = [Line2D([], [], color=c, marker=m, ls="", ms=3.5, label=l) for c, m, l in ROUTE.values()]
h1.append(Line2D([], [], color="#777777", lw=0.9, ls=(0, (4, 2)), label="Starting program P0"))
h2 = [Line2D([], [], color=c, marker=m, ls="", ms=4, label=p if p == "R1" else "R1+" + p) for p, (c, m) in POLICY.items()]
fig.subplots_adjust(left=0.095, right=0.99, top=0.88, bottom=0.145, hspace=0.32, wspace=0.09)
fig.legend(handles=h1, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.54, 1.0))
h2.insert(0, Line2D([], [], ls="", label="Delivery policy"))
fig.legend(handles=h2, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.005))
for ext in ("svg", "pdf", "png"):
    fig.savefig(here / f"gap.{ext}", dpi=600)
