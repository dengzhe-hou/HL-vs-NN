"""Print every derived statistic quoted in the text, from numbers.json.

Also writes tables/values.tex, which main.tex reads through \\val{...}, and lists every sentence whose wording
no longer agrees with the data. Exits with an error if there is one.
"""
import json
from math import ceil, log
from pathlib import Path
D = json.loads((Path(__file__).resolve().parent / "numbers.json").read_text())
M = ["gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"]
gap = {(g["batch"], g["policy"], g["model"]): g for g in D["gaps"]}
dl = {(d["batch"], d["model"], d["route"], d["policy"]): d for d in D["delivery"]}
pairs = sorted({k[:2] for k in gap})
rng = lambda v, s=1, n=2: f"{min(v)/s:.{n}f} to {max(v)/s:.{n}f}"
print("D1 gaps", len(gap), "positive", sum(g["gap_pp"] > 0 for g in gap.values()), rng([g["gap_pp"] for g in gap.values()]))
seq = {p: [gap[(*p, m)]["gap_pp"] for m in M] for p in pairs}
print("D2 pairings", len(pairs), "6.3<6", sum(s[2] < s[0] for s in seq.values()), rng([s[0] - s[2] for s in seq.values()]))
print("D3 fell at both steps", [p for p, s in seq.items() if s[0] > s[1] > s[2]])
print("D4 A100 6.2 to 6.3 grew", sum(s[2] > s[1] for p, s in seq.items() if p[0] != "C10-V100"), "of", sum(p[0] != "C10-V100" for p in pairs))
for r in ("nn", "non_nn"):
    for c in ("C10-", "C100"):
        v = [(gap[(*p, M[2])][r] - gap[(*p, M[0])][r]) / 50 for p in pairs if p[0].startswith(c)]
        print("D5 gain 6 to 6.3", r, c, rng(v))
for x in ("B", "D"):
    s = [dl[b, m, r, "A"]["select"] - dl[b, m, r, x]["select"] for b in ("C10-A100", "C100-A100") for m in M for r in ("nn", "non_nn")]
    print("D6 A minus", x, "win/tie/loss", sum(i > 0 for i in s), sum(i == 0 for i in s), sum(i < 0 for i in s))
sec = [d for d in dl.values() if d["policy"] != "R1"]
print("D7 second-round choices", len(sec), "kept R1", sum(d["label"].startswith("r1") for d in sec))
print("D8 non-neural only correct", rng([g["non_nn_only"] for g in gap.values()], n=0))
print("D9 same label under A", {k[0] + " " + k[2]: g["agree"] / 50 for k, g in gap.items() if k[1] == "A"})
print("D10 max non-neural fit", max(r["fit_seconds"] for r in D["rows"] if r["valid"] and r["route"] == "non_nn"))
A = [d for d in dl.values() if d["batch"] != "C10-V100"]
f = lambda r, m, k, S=A: [d[k] for d in S if d["route"] == r and d["model"] in m]
print("D11 fit 6.3 neural A100", rng(f("nn", M[2:], "fit_seconds"), n=0))
for m in M:
    print("D12 state GB non-neural", m, rng(f("non_nn", [m], "state_bytes"), 1e9, 3))
print("D12 state MB neural", rng(f("nn", M, "state_bytes"), 1e6, 1))
for r in ("nn", "non_nn"):
    print("D13 first pass ms 6.3", r, rng(f(r, M[2:], "select_first_pass_ms", list(dl.values()))))

# Values used in main.tex
N = 5000
SHORT = {"C10-V100": "v", "C10-A100": "a", "C100-A100": "c"}
P3 = [("six", M[0]), ("sixtwo", M[1]), ("sixthree", M[2])]
MEASURES = {"pp": lambda a, b: 100 * (a - b) / N, "ratio": lambda a, b: (N - b) / (N - a),
            "logodds": lambda a, b: log(a / (N - a)) - log(b / (N - b))}
val = {}


def put(k, v, n=None):
    val[k] = v if n is None else f"{v:,.{n}f}"


def span(k, v, s=1, n=2):
    put(k + "-min", min(v) / s, n), put(k + "-max", max(v) / s, n)


put("candidates", len(D["rows"]), 0), put("valid", sum(r["valid"] for r in D["rows"]), 0)
put("comparisons", len(gap)), put("pairings", len(pairs))
span("gap", [g["gap_pp"] for g in gap.values()])
for b, s in SHORT.items():
    put(f"p0gap-{s}", D["p0_gaps"][b]["gap_pp"], 2)
    for k, m in P3:
        g = gap[b, "A", m]
        put(f"gap-{s}-{k}", g["gap_pp"], 2), put(f"same-{s}-{k}", g["agree"] / 50, 2)
        for x in ("ratio", "logodds"):
            put(f"{x}-{s}-{k}", MEASURES[x](g["nn"], g["non_nn"]), 2)
    put(f"valid-{s}", D["validity"][b]["valid"]), put(f"total-{s}", D["validity"][b]["total"])
span("drop", [s[0] - s[2] for s in seq.values()])
both = sum(s[0] > s[1] > s[2] for s in seq.values())
up2 = sum(s[2] > s[1] for p, s in seq.items() if p[0] != "C10-V100")
put("bothsteps", both), put("upsecond", up2), put("apairings", sum(p[0] != "C10-V100" for p in pairs))
for r, t in (("nn", "nn"), ("non_nn", "non")):
    for c, u in (("C10-", "cten"), ("C100", "chundred")):
        span(f"gain-{t}-{u}", [(gap[(*p, M[2])][r] - gap[(*p, M[0])][r]) / 50 for p in pairs if p[0].startswith(c)])
for c, u in (("C10-", "cten"), ("C100", "chundred")):
    put(f"best-non-{u}", max(g["non_nn"] for k, g in gap.items() if k[0].startswith(c)) / 50, 2)
wtl = {}
for x in ("B", "D"):
    s = [(b, dl[b, m, r, "A"]["select"] - dl[b, m, r, x]["select"]) for b in ("C10-A100", "C100-A100") for m in M for r in ("nn", "non_nn")]
    wtl[x] = s
    put(f"a{x.lower()}-win", sum(i > 0 for _, i in s)), put(f"a{x.lower()}-tie", sum(i == 0 for _, i in s)), put(f"a{x.lower()}-loss", sum(i < 0 for _, i in s))
put("second-total", len(sec)), put("second-kept", sum(d["label"].startswith("r1") for d in sec))
span("nononly", [g["non_nn_only"] for g in gap.values()], n=0)
put("nonfit-max", ceil(max(r["fit_seconds"] for r in D["rows"] if r["valid"] and r["route"] == "non_nn")), 0)
span("nnfit", f("nn", M[2:], "fit_seconds"), n=0)
span("gb-sixtwo", f("non_nn", [M[1]], "state_bytes"), 1e9, 1), span("gb-sixthree", f("non_nn", [M[2]], "state_bytes"), 1e9, 1)
put("gb-six-max", max(f("non_nn", [M[0]], "state_bytes")) / 1e9, 2)
span("mb-nn", f("nn", M, "state_bytes"), 1e6, 1)
for r, t in (("nn", "nn"), ("non_nn", "non")):
    span(f"ms-{t}", f(r, M[2:], "select_first_pass_ms", list(dl.values())), n=1)
    for b in ("C10-A100", "C100-A100"):
        put(f"ms-six-{t}-{SHORT[b]}", dl[b, M[0], r, "A"]["select_first_pass_ms"], 3)

# Three measures of the same comparison, all signed so that a lower value means a lower neural advantage
m3 = {p: {x: [h(gap[(*p, m)]["nn"], gap[(*p, m)]["non_nn"]) for m in M] for x, h in MEASURES.items()} for p in pairs}
down = {x: sorted(p for p in pairs if m3[p][x][2] < m3[p][x][0]) for x in MEASURES}
other = sorted(p for p in pairs if p not in down["ratio"])
for x in MEASURES:
    put(f"down-{x}", len(down[x]))
    print("D14", x, "decreased", len(down[x]), "of", len(pairs), "not decreased", [p for p in pairs if p not in down[x]])
put("up-ratio", len(other))
put("ratiorise-c-b", m3["C100-A100", "B"]["ratio"][2] - m3["C100-A100", "B"]["ratio"][0], 3)
put("gap-a-d-six", gap["C10-A100", "D", M[0]]["gap_pp"], 2)
e = {(m, r): N - gap["C100-A100", "A", m][r] for m in M for r in ("nn", "non_nn")}
for r, t in (("nn", "nn"), ("non_nn", "non")):
    put(f"errcut-{t}", 100 * (1 - e[M[2], r] / e[M[0], r]), 1)
print("D15 CIFAR-100 policy A, share of errors removed 6 to 6.3", val["errcut-nn"], val["errcut-non"])
# Single-layer and stacked non-neural programs
non = [r for r in D["rows"] if r["valid"] and r["route"] == "non_nn"]
unread = [f'{r["batch"]}/{r["model"]}/{r["label"]}' for r in non if r.get("layers") is None]
count = {(b, m, c): sum((r["batch"], r["model"], r["layers"]) == (b, m, c) for r in non) for b in SHORT for m in M for c in ("single", "stacked")}
put("non-valid", len(non))
for c in ("single", "stacked"):
    put(f"{c}-all", sum(v for k, v in count.items() if k[2] == c))
    for k, m in P3:
        put(f"{c}-{k}", sum(count[b, m, c] for b in SHORT))
for k, m in P3:
    put(f"non-valid-{k}", sum(r["model"] == m for r in non))


def single_gap(b, g, m):
    """Neural delivery as before, best single-layer non-neural program from the same pool. None if there is none."""
    pool = [r for r in non if (r["batch"], r["model"], r["layers"]) == (b, m, "single") and r["group"] in ("R1", g)]
    return (gap[b, g, m]["nn"] - max(r["select"] for r in pool)) / 50 if pool else None


sg = {(*p, m): single_gap(*p, m) for p in pairs for m in M}
for p in pairs:
    print("D16 single-layer gaps", *p, [None if sg[(*p, m)] is None else round(sg[(*p, m)], 2) for m in M])
print("D16 counts", {k: v for k, v in count.items()}, "unclassified", len(unread), unread[:5])
for s, b in (("a", "C10-A100"), ("v", "C10-V100")):
    put(f"single-step-{s}", abs(sg[b, "A", M[1]] - sg[b, "A", M[0]]) if sg[b, "A", M[1]] is not None else "?", 2)
D100 = sg["C100-A100", "D", M[1]]
put("single-c-d-six", sg["C100-A100", "D", M[0]], 2), put("single-c-d-sixtwo", D100 if D100 is not None else "?", 2 if D100 is not None else None)
ab = D["ablation"]
sgn = lambda x, n=2: f"{x:.{n}f}".replace("-", "$-$")
for k in ("full", "first", "linear", "raw256", "original", "delivered"):
    for q in ("select", "feedback"):
        c = ab[k][q]
        put(f"ab-{k}-{q}", c["correct"], 0), put(f"ab-{k}-{q}-diff", sgn(c["diff"]))
        put(f"ab-{k}-{q}-ci", f"{sgn(c['ci'][0])} to {sgn(c['ci'][1])}")
        print("D17", k, q, c)
pg = ab["pruned_gap"]
put("ab-gap", sgn(pg["gap"])), put("ab-gap-ci", f"{sgn(pg['ci'][0])} to {sgn(pg['ci'][1])}")
put("ab-change", sgn(pg["change"])), put("ab-change-ci", f"{sgn(pg['change_ci'][0])} to {sgn(pg['change_ci'][1])}")
put("ab-changed", ab["delivered"]["select"]["changed"])
print("D17 pruned gap", pg)
(Path(__file__).resolve().parent / "tables").mkdir(exist_ok=True)
(Path(__file__).resolve().parent / "tables/values.tex").write_text(
    "".join(rf"\expandafter\def\csname val@{k}\endcsname{{{v}}}" + "\n" for k, v in val.items()))

# Wording in main.tex that the numbers must support. Edit the sentence if one of these fails.
A3 = {b: seq[b, "A"] for b in SHORT}
rows = {(r["batch"], r["model"], r["route"], r["label"]): r for r in D["rows"]}
WORDS = {
    "neural ahead in every comparison": all(g["gap_pp"] > 0 for g in gap.values()),
    "every gap below the starting gap": all(g["gap_pp"] < D["p0_gaps"][k[0]]["gap_pp"] for k, g in gap.items()),
    "points decreased in all pairings": len(down["pp"]) == len(pairs),
    "log odds decreased in all pairings": len(down["logodds"]) == len(pairs),
    "error ratio increased for CIFAR-100 under A and C, and by less than 0.005 under B": other == [("C100-A100", p) for p in "ABC"] and float(val["ratiorise-c-b"]) < 0.005,
    "3.2 V100 advantage increased at the first step": all(s[1] > s[0] for p, s in seq.items() if p[0] == "C10-V100"),
    "3.2 A100 advantage decreased at the first step": all(s[1] < s[0] for p, s in seq.items() if p[0] != "C10-V100"),
    "3.2 one of eight V100 6.2 non-neural candidates valid": D["validity"]["C10-V100"]["by_cell"][f"{M[1]}/non_nn"] == "1/8",
    "3.3 neural CIFAR-10 above 94%": all(gap[k]["nn"] > 4700 for k in gap if k[0] != "C100-A100" and k[2] == M[0]),
    "3.4 A beat D only on CIFAR-100": all(b == "C100-A100" for b, i in wtl["D"] if i > 0),
    "2.2 CIFAR-100, gpt-6.3 non-neural, R1 delivers 3,303 and the parent r1_1 has 3,301": dl["C100-A100", M[2], "non_nn", "R1"]["select"] == 3303
        and D["parents"][f"C100-A100/{M[2]}/non_nn"] == "r1_1" and rows["C100-A100", M[2], "non_nn", "r1_1"]["select"] == 3301,
    "7 V100 gpt-6 neural, all four A revisions below the parent": max(r["select"] for k, r in rows.items() if k[:3] == ("C10-V100", M[0], "nn") and r["group"] == "A")
        < rows["C10-V100", M[0], "nn", D["parents"][f"C10-V100/{M[0]}/nn"]]["select"],
    "7 constant program lowers its group mean from 3,734 to 2,656": [round(g["mean"]) for g in D["groups"]
        if (g["batch"], g["model"], g["route"], g["group"]) == ("C10-A100", M[0], "non_nn", "C")] == [2656],
}
WORDS |= {
    "3.6 every valid non-neural program classified": not unread,
    "3.6 all gpt-6 programs single-layer, no gpt-6.3 program single-layer": not any(count[b, M[0], "stacked"] or count[b, M[2], "single"] for b in SHORT),
    "3.6 CIFAR-10 A100 under A, delivered 6.2 program is single-layer": dl["C10-A100", M[1], "non_nn", "A"]["layers"] == "single",
    "3.6 single-layer step 6 to 6.2 under A, decrease on A100 and increase on V100":
        sg["C10-A100", "A", M[1]] < sg["C10-A100", "A", M[0]] and sg["C10-V100", "A", M[1]] > sg["C10-V100", "A", M[0]],
    "3.6 CIFAR-100, single-layer 6.2 programs only in group D": [g for g in "R1 A B C D".split() if sg["C100-A100", g, M[1]] is not None] == ["D"],
}
WORDS["3.7 every ablation interval includes zero"] = all(ab[k][q]["ci"][0] < 0 < ab[k][q]["ci"][1] for k in ("first", "linear", "raw256", "original") for q in ("select", "feedback"))
stale = [k for k, ok in WORDS.items() if not ok]
print("WORDING", "all supported" if not stale else "TO REWRITE:\n  " + "\n  ".join(stale))
raise SystemExit(bool(stale))
