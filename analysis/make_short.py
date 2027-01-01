"""Compact tables of the paper, tables/short_*.tex, from numbers.json and results.json. The long tables of make_tables.py belong to the supplement."""
from make_tables import (D, P, M, B, G, R, S, FIVE, DOM, GAP, DASH, MEAS, NON, NONE, gap, dev, official, pct, signed, single_gap, write, both, dev_sec)


SH = [m.replace("-astra", "") for m in M]
TODO = r"\textcolor{red}{TBD}"  # as wide as a number, so that the layout is final


def show(v, bold=False):
    if v is None:
        return TODO
    s = signed(v)
    return rf"\textbf{{{s}}}" if bold and v == v else s


def mean(v):
    return None if None in v else sum(v) / len(v)


def sub(a, b):
    return None if a is None or b is None else a - b


def cells(d, who, r, sec="official"):
    return [pct(f"{d}/{who}/{r}/{s}", sec) for s in S]


def gaps(d, who, sec="official"):
    return [sub(a, b) for a, b in zip(cells(d, who, "nn", sec), cells(d, who, "non_nn", sec))]


def cross(v):  # an accuracy of a failed program
    return r"$\times$" if v is not None and v != v else show(v)


# Main comparison
L = [r"\setlength{\tabcolsep}{4.5pt}\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{3}{c}{Mean of three searches} & \multicolumn{4}{c}{Change of the gap, 6 to 6.3} \\ \cmidrule(lr){4-6}\cmidrule(l){7-10}",
     "Dataset & & P0 & " + " & ".join(SH) + r" & 1 & 2 & 3 & Mean \\"]
for d, name in FIVE:
    L.append(r"\midrule")
    for r in R:
        L.append(f"{name if r == 'nn' else ''} & {R[r]} & " + " & ".join(show(mean(cells(d, w, r))) for w in ["P0", *M]) + r" & & & & \\")
    c = [sub(a, b) for a, b in zip(gaps(d, M[2]), gaps(d, M[0]))]
    L.append(" & Gap & " + " & ".join(show(mean(gaps(d, w)), True) for w in ["P0", *M]) + " & "
             + " & ".join(show(x) for x in c) + f" & {show(mean(c), True)} " + r"\\")
write("short_main.tex", L + [r"\bottomrule", r"\end{tabular}"])

# Image development on three scales, and with single-layer programs only
L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", "Experiment & Measure & " + " & ".join(SH) + r" & Change \\"]
for b, name in B:
    L.append(r"\midrule")
    for i, (label, h) in enumerate(MEAS):
        v = [sum(h(*q) for q in p) / len(p) for p in dev(b, "A")]
        x = v[2] - v[0]
        L.append(f"{name if i == 0 else ''} & {label} & " + " & ".join(map(signed, v)) + " & "
                 + (signed(x) if i == 0 else f"{x:.3f}".replace("-", "$-$")) + r" \\")
    L.append(" & Points, single-layer only & " + " & ".join(single_gap(b, m, "A") for m in M) + rf" & {NONE} \\")
    assert single_gap(b, M[2], "A") == NONE
write("short_dev.tex", L + [r"\bottomrule", r"\end{tabular}"])

# Tuning control
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Neural} & \multicolumn{3}{c}{Non-neural} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}",
     r"Dataset & P0 & Tuned & 6.3 & P0 & Tuned & 6.3 \\", r"\midrule"]
for d, name in FIVE:
    L.append(name + " & " + " & ".join(show(mean(cells(d, w, r))) for r in R for w in ("P0", "tuner", M[2])) + r" \\")
write("short_tuning.tex", L + [r"\bottomrule", r"\end{tabular}"])

# Gap by policy on the own test set, on SVHN and in the supplementary group with 40,000 SVHN images
P.setdefault("svhn40k", {})
SETS = [("sealed", "Own test set", G), ("svhn", "SVHN, full training set", G), ("svhn40k", "SVHN, 40,000", G[:2])]
short = lambda g: g if g == "R1" else "+" + g
L = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}l" + "r" * 12 + "@{}}", r"\toprule",
     r" & \multicolumn{5}{c}{Own test set} & \multicolumn{5}{c}{SVHN, full training set} & \multicolumn{2}{c}{SVHN, 40,000} \\ \cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(l){12-13}",
     "Model & " + " & ".join(short(g) for _, _, gs in SETS for g in gs) + r" \\"]
for src in ("CIFAR-10", "CIFAR-100"):
    L += [r"\midrule", rf"\multicolumn{{13}}{{@{{}}l}}{{\textit{{Programs developed on {src}}}}} \\"]
    for m, s in zip(M, SH):
        L.append(s + " & " + " & ".join(show(sub(*(pct(f"{src}/{m}/{r}/{g}", sec) for r in R))) for sec, _, gs in SETS for g in gs) + r" \\")
write("short_policy.tex", L + [r"\bottomrule", r"\end{tabular}"])

# Every search
L = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}ll" + "r" * 9 + "@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{Neural} & \multicolumn{3}{c}{Non-neural} & \multicolumn{3}{c}{Gap} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
     r"Dataset & Program & 1 & 2 & 3 & 1 & 2 & 3 & 1 & 2 & 3 \\"]
for d, name in FIVE:
    L.append(r"\midrule")
    for who, s in zip(M, SH):
        v = [" & ".join(map(cross, cells(d, who, r))) for r in R] + [" & ".join(map(show, gaps(d, who)))]
        L.append(f"{name if who == M[0] else ''} & {s} & " + " & ".join(v) + r" \\")
write("short_searches.tex", L + [r"\bottomrule", r"\end{tabular}"])

# The three measures on the official tests
L = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}l" + "r" * 12 + "l@{}}", r"\toprule",
     r" & \multicolumn{4}{c}{Points} & \multicolumn{4}{c}{Error ratio} & \multicolumn{4}{c}{Log odds} & Other \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
     "Dataset & " + " & ".join([*SH, "Change"] * 3).replace("gpt-", "") + r" & direction \\", r"\midrule"]
for d, name in FIVE:
    row, change = [], []
    for i, (_, h) in enumerate(MEAS):
        v = [None if p is None else sum(h(*q) for q in p) / len(p) for p in official(d)]
        x = sub(v[2], v[0])
        change.append(x)
        row += [show(a) for a in v] + [TODO if x is None else DASH if x != x else signed(x) if i == 0 else f"{x:.3f}".replace("-", "$-$")]
    other = [k for k, x in zip(("ratio", "log odds"), change[1:]) if x is not None and x * change[0] < 0]
    row.append(TODO if None in change else DASH if any(x != x for x in change) else ", ".join(other) or "none")
    L.append(name.replace("Speech Commands v2", "Speech") + " & " + " & ".join(row) + r" \\")
write("short_measures.tex", L + [r"\bottomrule", r"\end{tabular}"])

# The two intervals of the mean gaps and of the mean change
L = [r"\setlength{\tabcolsep}{3.5pt}\begin{tabular}{@{}ll" + "r" * 6 + "@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{Official test} & \multicolumn{3}{c}{Development, select set} \\ \cmidrule(lr){3-5}\cmidrule(l){6-8}",
     r"Dataset & Over & Gap, 6 & Gap, 6.3 & Change & Gap, 6 & Gap, 6.3 & Change \\", r"\midrule"]
for i, (d, name) in enumerate(FIVE):
    x = [both(sec, d, k) for sec in ("official", dev_sec(d)) for k in (M[0], M[2], "change")]
    for j, (k, label) in enumerate((("data", "examples"), ("search", "searches"))):
        L.append(f"{name.replace('Speech Commands v2', 'Speech') if j == 0 else ''} & {label} & " + " & ".join(c[k].replace(r"\TODO{}", TODO) for c in x)
                 + r" \\" + (r" \addlinespace[1pt]" if j and i < 4 else ""))
write("short_intervals.tex", L + [r"\bottomrule", r"\end{tabular}"])
