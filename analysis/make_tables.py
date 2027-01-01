"""Write the LaTeX tables under tables/ from numbers.json. No number is typed by hand."""
import json
from math import log
from pathlib import Path
from intervals import t_interval
from main_rule import conclusion, words
here = Path(__file__).resolve().parent
D = json.loads((here / "numbers.json").read_text())
out = here / "tables"
out.mkdir(exist_ok=True)
M = ["gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"]
B = [("C10-V100", "CIFAR-10, V100"), ("C10-A100", "CIFAR-10, A100"), ("C100-A100", "CIFAR-100, A100")]
G = ["R1", "A", "B", "C", "D"]
POLICY = {g: g if g == "R1" else "R1+" + g for g in G}
R = {"nn": "Neural", "non_nn": "Non-neural"}
GAP = r"Neural $-$ non-neural"  # the gap always has this sign
gap = {(g["batch"], g["model"], g["policy"]): g for g in D["gaps"]}
dl = {(g["batch"], g["model"], g["route"], g["policy"]): g for g in D["delivery"]}
grp = {(g["batch"], g["model"], g["route"], g["group"]): g for g in D["groups"]}
DASH = "--"


def write(name, lines):
    (out / name).write_text("\n".join(lines) + "\n")


# Main table
L = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r" & & Valid & \multicolumn{5}{c}{Delivery policy} \\ \cmidrule(l){4-8}",
     r"Coding model & Route & candidates & R1 & R1+A & R1+B & R1+C & R1+D \\"]
for b, name in B:
    n = D["p0"][b]
    L += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{name}.}} Starting programs: neural {n['nn']['select']/50:.2f}, "
          rf"non-neural {n['non_nn']['select']/50:.2f}, gap {D['p0_gaps'][b]['gap_pp']:.2f}}} \\ \addlinespace[2pt]"]
    for m in M:
        for r in R:
            v = D["validity"][b]["by_cell"][f"{m}/{r}"]
            L.append(f"{m if r == 'nn' else ''} & {R[r]} & {v} & " + " & ".join(
                f"{gap[b, m, g][r]/50:.2f}" if (b, m, g) in gap else DASH for g in G) + r" \\")
        L.append(" & " + GAP + " & & " + " & ".join(
            rf"\textbf{{{gap[b, m, g]['gap_pp']:.2f}}}" if (b, m, g) in gap else DASH for g in G)
            + r" \\" + (r" \addlinespace[3pt]" if m != M[-1] else ""))
L += [r"\bottomrule", r"\end{tabular}"]
write("main.tex", L)

# Cost of policy-A deliveries and full costs
def cost_rows(pols):
    rows = []
    for b, name in B:
        rows += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{name}}}}} \\"]
        for r in R:
            p = D["p0"][b][r]
            sb = p["state_bytes"]
            rows.append(f"P0 & {R[r]} & & {p['select']/50:.2f} & {p['fit_seconds']:.1f} & {p['select_first_pass_ms']:.3f} & "
                        + (DASH if sb is None else state(sb)) + f" & {p['gpu_peak_mib']:.0f} & {p['source_lines']} " + r"\\")
        for m in M:
            for r in R:
                seen = {}
                for g in pols:
                    if (b, m, r, g) in dl:
                        seen.setdefault(dl[b, m, r, g]["label"], []).append(g)
                for lab, gs in seen.items():
                    d = dl[b, m, r, gs[0]]
                    sb = d["state_bytes"]
                    s = DASH if sb is None else state(sb)
                    if b == "C100-A100" and r == "nn" and (m == M[2] or (m == M[1] and lab == "b_1")):
                        s = r"$\geq$" + s
                    rows.append(f"{m} & {R[r]} & {', '.join([g for g in gs if g == 'R1'] + (['R1+' + ','.join(g for g in gs if g != 'R1')] if gs != ['R1'] else []))} & {d['select']/50:.2f} & {d['fit_seconds']:.1f} & "
                                f"{d['select_first_pass_ms']:.3f} & {s} & {d['gpu_peak_mib']:.0f} & {d['source_lines']} " + r"\\")
    return rows


def state(x):
    return f"{x/1e6:.1f}" if x >= 1e6 else f"{x/1e6:.2f}"


head = [r"\toprule", r"Program & Route & Policy & Acc. & Fit (s) & Pass (ms) & State (MB) & GPU (MiB) & Lines \\"]
L = [r"\begin{longtable}{@{}lllrrrrrr@{}}",
     r"\caption{Cost of every delivered program. Acc.\ is select accuracy in percent. Fit is wall-clock fitting time. "
     r"Pass is the first pass over all 5{,}000 select images divided by 5{,}000, not a single-image latency. State is the size of "
     r"arrays held after fitting; $\geq$ marks lower bounds caused by a counting defect for multi-member networks, "
     r"and dashes mark runs without a record. R1+A,C means that policies R1+A and R1+C delivered the same program. GPU is the peak memory allocated by PyTorch. Lines counts source lines.}"
     r"\label{tab:costfull}\\", *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
write("costfull.tex", [r"{\setlength{\tabcolsep}{3.4pt}"] + L + cost_rows(G) + [r"\end{longtable}}"])

# All candidates
head = [r"\toprule", r"Coding model & Route & Group & \multicolumn{4}{c}{Candidates 0 to 3} & Valid & Mean valid \\"]
L = [r"\begin{longtable}{@{}lllrrrrrr@{}}",
     r"\caption{Correct predictions out of 5{,}000 select images for all 288 candidates. "
     r"A cross marks a candidate that was still invalid after two repairs. The mean covers valid candidates only.}"
     r"\label{tab:all}\\", *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for b, name in B:
    L += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{name}}}}} \\*"]
    for m in M:
        for r in R:
            for g in G:
                if (b, m, r, g) not in grp:
                    continue
                c = sorted((x for x in D["rows"] if (x["batch"], x["model"], x["route"], x["group"]) == (b, m, r, g)),
                           key=lambda x: x["index"])
                q = grp[b, m, r, g]
                L.append(f"{m if g == 'R1' and r == 'nn' else ''} & {R[r] if g == 'R1' else ''} & {g} & "
                         + " & ".join(str(x["select"]) if x["valid"] else r"$\times$" for x in c)
                         + f" & {q['valid']}/4 & " + (DASH if q["mean"] is None else f"{q['mean']:.2f}") + r" \\")
L.append(r"\end{longtable}")
write("all.tex", L)

# Overlap
head = [r"\toprule", r"Coding model & Policy & Both & Neural only & Non-neural only & Neither & Same label (\%) \\"]
L = [r"\begin{longtable}{@{}llrrrrr@{}}",
     r"\caption{Overlap between the two delivered programs on the same 5{,}000 select images. Entries count images "
     r"classified correctly by both, one or neither program. Same label includes shared errors.}\label{tab:overlap}\\",
     *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for b, name in B:
    L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{name}}}}} \\*"]
    def row(a, g, x):
        return f"{a} & {g} & {x['both']} & {x['nn_only']} & {x['non_nn_only']} & {x['neither']} & {x['agree']/50:.2f} " + r"\\"
    L.append(row("P0", "", D["p0_gaps"][b]))
    for m in M:
        for g in G:
            if (b, m, g) in gap:
                L.append(row(m if g == "R1" else "", POLICY[g], gap[b, m, g]))
L.append(r"\end{longtable}")
write("overlap.tex", L)

# Cost of the policy-A deliveries, for the main text
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r"Coding model & Route & Acc.\ (\%) & Fit (s) & Pass (ms) & State (MB) & GPU (MiB) \\"]
for row in cost_rows(["A"]):
    if row.startswith(r"\multicolumn"):
        L.append(row.replace("{9}", "{7}"))
    elif row == r"\midrule":
        L.append(row)
    else:
        c = [x.strip() for x in row[:-2].split("&")]
        L.append(" & ".join(c[:2] + c[3:8]) + r" \\")
write("cost.tex", L + [r"\bottomrule", r"\end{tabular}"])

# Pending stages are read from results.json. A missing cell prints a red TODO.
P = json.loads((here / "results.json").read_text())
TODO = r"\TODO{}"


def acc(sec, key):
    c = P[sec].get(key)
    if c is None:
        return TODO
    return r"$\times$" if c.get("failed") else f"{100*c['correct']/c['n']:.2f}"


def signed(v):
    if v != v:
        return DASH
    return f"{v:.2f}".replace("-", "$-$")


def gap_cell(sec, a, b):
    x, y = P[sec].get(a), P[sec].get(b)
    if x is None or y is None:
        return TODO
    if x.get("failed") or y.get("failed"):
        return DASH
    return rf"\textbf{{{signed(100*x['correct']/x['n'] - 100*y['correct']/y['n'])}}}"


def ci(sec, key):
    c = P[sec].get(key)
    return TODO if c is None else DASH if c.get("failed") else rf"{{\scriptsize [{signed(c['low'])}, {signed(c['high'])}]}}"


for sec, target in (("sealed", "{} test"), ("svhn", "SVHN test")):
    L = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{5}{c}{Delivery policy} \\ \cmidrule(l){3-7}",
         r"Coding model & Route & R1 & R1+A & R1+B & R1+C & R1+D \\"]
    for src in ("CIFAR-10", "CIFAR-100"):
        L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{src} programs, {target.format(src)}.}} "
              rf"P0 neural {acc(sec, src + '/P0/nn')}, non-neural {acc(sec, src + '/P0/non_nn')}}} \\ \addlinespace[2pt]"]
        for m in M:
            for r in R:
                L.append(f"{m if r == 'nn' else ''} & {R[r]} & " + " & ".join(acc(sec, f"{src}/{m}/{r}/{g}") for g in G) + r" \\")
            L.append(" & " + GAP + " & " + " & ".join(gap_cell(sec, f"{src}/{m}/nn/{g}", f"{src}/{m}/non_nn/{g}") for g in G) + r" \\")
            L.append(" & Interval & " + " & ".join(ci(sec, f"{src}/{m}/ci/{g}") for g in G) + r" \\")
    write(sec + ".tex", L + [r"\bottomrule", r"\end{tabular}"])

DOM = [("tabular", "Table, Covertype"), ("text", "Text, AG News"), ("speech", "Speech, Speech Commands v2")]


def field(c, k, f):
    return TODO if c is None else DASH if c.get(k) is None else format(c[k], f)


L = [r"\begin{tabular}{@{}lllrrr@{}}", r"\toprule", r"Domain & Program & Route & Acc.\ (\%) & Fit (s) & Pass (ms) \\"]
for d, name in DOM:
    L.append(r"\midrule")
    for who, r in (("P0", "nn"), ("P0", "non_nn"), (M[2], "non_nn")):
        k = f"{d}/{who}/{r}"
        c = P["domains_pilot"].get(k)
        L.append(f"{name if r == 'nn' else ''} & {who} & {R[r]} & {acc('domains_pilot', k)} & "
                 f"{field(c, 'fit_seconds', '.1f')} & {field(c, 'pass_ms', '.3f')} " + r"\\")
write("pilot.tex", L + [r"\bottomrule", r"\end{tabular}"])

S = (1, 2, 3)


def spread(vals):
    if any(v is None for v in vals):
        return TODO
    if any(v != v for v in vals):
        return DASH
    return f"{signed(min(vals))} to {signed(max(vals))}"


def pct(k, sec="domains"):
    c = P[sec].get(k)
    return None if c is None else float("nan") if c.get("failed") else 100 * c["correct"] / c["n"]


L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{Search} & \\ \cmidrule(lr){3-5}", r"Coding model & Route & 1 & 2 & 3 & Range \\"]
for d, name in DOM:
    L += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{name}}}}} \\ \addlinespace[2pt]"]
    for m in M:
        v = {r: [pct(f"{d}/{m}/{r}/{s}") for s in S] for r in R}
        for r in R:
            L.append(f"{m if r == 'nn' else ''} & {R[r]} & " + " & ".join(acc("domains", f"{d}/{m}/{r}/{s}") for s in S)
                     + f" & {spread(v[r])} " + r"\\")
        g = [None if a is None or b is None else a - b for a, b in zip(v["nn"], v["non_nn"])]
        L.append(" & " + GAP + " & " + " & ".join(gap_cell("domains", f"{d}/{m}/nn/{s}", f"{d}/{m}/non_nn/{s}") for s in S)
                 + f" & {spread(g)} " + r"\\")
write("domains.tex", L + [r"\bottomrule", r"\end{tabular}"])

# Official tests of all five datasets, three searches each, and the data-size curves.
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r" & & & \multicolumn{2}{c}{Feedback set} & \multicolumn{2}{c}{Select set} \\ \cmidrule(lr){4-5}\cmidrule(l){6-7}",
     r"Program & GPU & Fit (s) & Correct & Acc.\ (\%) & Correct & Acc.\ (\%) \\"]
for x in P.get("speech_a100", []):
    s, name = x["program"].split("/")[:2]
    L.append(r"\midrule")
    for i, gpu in enumerate(("H100", "A100")):
        v = x[gpu]
        L.append(("" if i else f"Search {s[1:]}, " + name.replace("_", r"\_").replace("r1", "R1").replace("a", "A")) + f" & {gpu} & {v['fit']:,.0f} & "
                 + " & ".join(f"{v[q]:,} & {100 * v[q] / v['n'][q]:.2f}" for q in ("feedback", "select")) + r" \\")
    L.append(r" & \textit{Difference} & & " + " & ".join(f"{signed(x['A100'][q] - x['H100'][q]).replace('.00', '')} & {signed(100 * (x['A100'][q] - x['H100'][q]) / x['A100']['n'][q])}" for q in ("feedback", "select")) + r" \\")
write("speech_a100.tex", L + [r"\bottomrule", r"\end{tabular}"])

P.setdefault("image_rounds", {})
L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", r" & & \multicolumn{3}{c}{Search} & \\ \cmidrule(lr){3-5}", r"Coding model & Route & 1 & 2 & 3 & Range \\"]
for d in ("CIFAR-10", "CIFAR-100"):
    L += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{d}}}}} \\ \addlinespace[2pt]"]
    for m in M:
        for r in R:
            L.append(f"{m if r == 'nn' else ''} & {R[r]} & " + " & ".join(acc("image_rounds", f"{d}/{m}/{r}/{s}") for s in S)
                     + f" & {spread([pct(f'{d}/{m}/{r}/{s}', 'image_rounds') for s in S])} " + r"\\")
        L.append(" & " + GAP + " & " + " & ".join(gap_cell("image_rounds", f"{d}/{m}/nn/{s}", f"{d}/{m}/non_nn/{s}") for s in S) + " & " + r"\\")
write("rounds.tex", L + [r"\bottomrule", r"\end{tabular}"])

FIVE = [("CIFAR-10", "CIFAR-10"), ("CIFAR-100", "CIFAR-100")] + [(d, n.split(", ")[1]) for d, n in DOM]
TUNER = "Tuning control"


def block(sec, first, cols, last):
    """Rows for one dataset: P0, the tuning control and the three models, each with both routes and the gap."""
    rows = []
    for who in ["P0", TUNER, *M]:
        key = {TUNER: "tuner"}.get(who, who)
        k = {r: [f"{first}/{key}/{r}/{c}" for c in cols] for r in R}
        for r in R:
            rows.append(f"{who if r == 'nn' else ''} & {R[r]} & " + " & ".join(acc(sec, x) for x in k[r])
                        + (f" & {spread([pct(x, sec) for x in k[r]])}" if last else "") + r" \\*")
        g = [None if None in (pct(a, sec), pct(b, sec)) else pct(a, sec) - pct(b, sec) for a, b in zip(k["nn"], k["non_nn"])]
        rows.append(" & " + GAP + " & " + " & ".join(gap_cell(sec, a, b) for a, b in zip(k["nn"], k["non_nn"]))
                    + (f" & {spread(g)}" if last else "") + r" \\")
    return rows


head = [r"\toprule", r" & & \multicolumn{3}{c}{Search} & \\ \cmidrule(lr){3-5}", r"Program source & Route & 1 & 2 & 3 & Range \\"]
L = [r"\begin{longtable}{@{}llrrrr@{}}",
     r"\caption{Official test accuracy in percent for each of three independent searches. The gap is neural minus non-neural in percentage points, and a negative value means that the non-neural program leads. "
     r"Range gives the lowest and highest of the three values and can include differences between GPU models outside the image datasets. \TODO{pending}}"
     r"\label{tab:official}\\", *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for d, name in FIVE:
    L += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{name}}}}} \\*"] + block("official", d, S, True)
write("official.tex", L + [r"\end{longtable}"])

L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Change in search} & \\ \cmidrule(lr){2-4}", r"Dataset & 1 & 2 & 3 & Mean \\", r"\midrule"]
for d, name in FIVE:
    c = []
    for s in S:
        v = [pct(f"{d}/{m}/{r}/{s}", "official") for m in (M[2], M[0]) for r in ("nn", "non_nn")]
        c.append(None if None in v else v[0] - v[1] - (v[2] - v[3]))
    cells = [TODO if x is None else signed(x) for x in [*c, None if None in c else sum(c) / 3]]
    L.append(" & ".join([name, *cells]) + r" \\")
write("change.tex", L + [r"\bottomrule", r"\end{tabular}"])

head = [r"\toprule", r"Program source & Route & 1\% & 10\% & 100\% \\"]
def curve_block(d):
    rows = []
    for who in ["P0", *M]:
        g = []
        for r in R:
            v = [[pct(f"{d}/{who}/{r}/{q}" if who == "P0" else f"{d}/{who}/{r}/{s}/{q}", "curve") for s in ((1,) if who == "P0" else S)] for q in (1, 10, 100)]
            g.append(v)
            rows.append(f"{who if r == 'nn' else ''} & {R[r]} & " + " & ".join(TODO if None in x else signed(sum(x) / len(x)) for x in v) + r" \\*")
        diffs = [None if None in a + b else [x - y for x, y in zip(a, b)] for a, b in zip(*g)]
        rows.append(" & " + GAP + " & " + " & ".join(TODO if x is None else rf"\textbf{{{signed(sum(x) / len(x))}}}" for x in diffs) + r" \\" + ("" if who == "P0" else "*"))
        if who != "P0":
            rows.append(" & Range of the gap & " + " & ".join(spread([None] if x is None else x) for x in diffs) + r" \\")
    return rows
L = [r"\begin{longtable}{@{}llrrr@{}}",
     r"\caption{Official test accuracy by amount of training data, in percent. The gap is neural minus non-neural in percentage points, and a negative value means that the non-neural program leads. "
     r"Values of the coding models are means of three searches, and the last line of each gives the lowest and highest gap. A dash means that a fit failed. The columns give the share of the fitting set that is used. \TODO{pending}}\label{tab:curve}\\",
     *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for d, name in FIVE:
    L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{name}}}}} \\*"] + curve_block(d)
write("curve.tex", L + [r"\end{longtable}"])

# The same comparison on three scales. x and y are the shares of correct answers of the neural and non-neural program.
MEAS = [("Points", lambda x, y: 100 * (x - y)), ("Error ratio", lambda x, y: (1 - y) / (1 - x)),
        ("Log odds", lambda x, y: log(x / (1 - x)) - log(y / (1 - y)))]


def measure_rows(first, pairs3):
    """pairs3: for each model a list of (x, y), one per search, or None if a result is missing."""
    rows = []
    for i, (label, h) in enumerate(MEAS):
        v = [None if p is None else sum(h(*q) for q in p) / len(p) for p in pairs3]
        d = None if None in (v[0], v[2]) else v[2] - v[0]
        word = TODO if d is None else "decreased" if d < 0 else "increased" if d > 0 else "unchanged" if d == 0 else "failed fit"
        rows.append(f"{first if i == 0 else ''} & {label} & " + " & ".join(TODO if x is None else signed(x) for x in v)
                    + " & " + (TODO if d is None else signed(d) if i == 0 else DASH if d != d else f"{d:.3f}".replace("-", "$-$"))
                    + rf" & {word} \\" + ("*" if i < 2 else r" \addlinespace[2pt]"))
    return rows


def dev(b, g):
    return [[(gap[b, m, g]["nn"] / 5000, gap[b, m, g]["non_nn"] / 5000)] for m in M]


def official(d):
    out = []
    for m in M:
        p = [(pct(f"{d}/{m}/nn/{s}", "official"), pct(f"{d}/{m}/non_nn/{s}", "official")) for s in S]
        out.append(None if any(None in q for q in p) else [(a / 100, b / 100) for a, b in p])
    return out


# The conclusion on each dataset, written by the rule of the author
IV = P.get("intervals", {})
P.setdefault("domains_r1", {})


def triple(d, m, s):
    c = [P["official"].get(f"{d}/{m}/{r}/{s}") for r in ("nn", "non_nn")]
    return None if None in c else "failed" if any("failed" in x for x in c) else (c[0]["correct"], c[1]["correct"], c[0]["n"])


L, wait = [], []
for d, name in FIVE:
    ci = IV.get("official", {}).get(d, {})
    t = conclusion(name, *([triple(d, m, s) for s in S] for m in (M[0], M[2])),
                   {k: ci.get(q + "/mean") for k, q in (("old", M[0]), ("new", M[2]), ("change", "change"))})
    L += [t] if t else []
    wait += [] if t else [name]
write("conclusions.tex", L + ([rf"\TODO{{Conclusion for {words(wait)}, written by the rule when all three searches are scored.}}"] if wait else []))

# Both intervals for every gap and change
def box(x):
    return TODO if x is None else f"[{signed(x[0])}, {signed(x[1])}]"


def both(sec, d, k):
    """Values of the three searches, their intervals over examples, the mean and its two intervals. k is a model or "change"."""
    def one(m, s):
        a, b = pct(f"{d}/{m}/nn/{s}", sec), pct(f"{d}/{m}/non_nn/{s}", sec)
        return None if None in (a, b) else a - b
    v = [one(k, s) if k != "change" else None if None in (one(M[0], s), one(M[2], s)) else one(M[2], s) - one(M[0], s) for s in S]
    ci = IV.get({"official": "official", "domains_r1": "select_r1"}.get(sec, "select"), {}).get(d, {})
    lost = any(x is not None and x != x for x in v)
    cell = lambda x, q: DASH if x is not None and x != x else box(ci.get(q))
    mean = None if None in v else sum(v) / 3
    return dict(v=v, ci=[cell(x, f"{k}/{s}") for x, s in zip(v, S)], mean=TODO if mean is None else signed(mean),
                data=DASH if lost else box(ci.get(f"{k}/mean")), search=DASH if lost else TODO if mean is None else box(t_interval(v)))


def interval_rows(sec, d):
    rows = []
    for k in (*M, "change"):
        x = both(sec, d, k)
        rows.append(f"{k.capitalize() if k == 'change' else k} & " + " & ".join(TODO if v is None else signed(v) for v in x["v"]) + f" & {x['mean']} & {x['data']} & {x['search']} " + r"\\*")
        rows.append(" & " + " & ".join(rf"\scriptsize {c}" for c in x["ci"]) + r" & & & \\" + ("" if k == "change" else "*"))
    return rows


dev_sec = lambda d: "image_rounds" if d.startswith("CIFAR") else "domains"
head = [r"\toprule", r" & \multicolumn{3}{c}{Search} & \multicolumn{3}{c}{Mean of three searches} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Gap & 1 & 2 & 3 & Mean & Over examples & Over searches \\"]
L = [r"\begin{longtable}{@{}lrrrrrr@{}}",
     r"\caption{Intervals of the gaps and of the change from \model{gpt-6-astra} to \model{gpt-6.3-astra} under policy R1+A, neural minus non-neural in percentage points. "
     r"Brackets give 95\% intervals. Below each search and under ``over examples'' they come from resampling the test or select examples. "
     r"Under ``over searches'' they come from the $t$ distribution over the three searches. The select examples also served to choose the programs. \TODO{pending}}\label{tab:intervals}\\",
     *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for title, pick in (("Official test", lambda d: "official"), ("Development, select set", dev_sec)):
    for d, name in FIVE:
        L.append(r"\midrule" + "\n" + rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}, {name}}}}} \\*")
        L += interval_rows(pick(d), d)
write("intervals.tex", L + [r"\end{longtable}"])
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", *head, r"\midrule"] + interval_rows("domains_r1", "speech")
write("speech_r1.tex", [x.replace(r"\\*", r"\\") for x in L] + [r"\bottomrule", r"\end{tabular}"])

COLS = r" & Measure & gpt-6-astra & gpt-6.2-astra & gpt-6.3-astra & Change & Direction \\"
L = [r"\begin{tabular}{@{}llrrrrl@{}}", r"\toprule", "Data" + COLS, r"\midrule",
     r"\multicolumn{7}{@{}l}{\textit{Development, select set}} \\ \addlinespace[2pt]"]
for b, name in B:
    L += measure_rows(name, dev(b, "A"))
L += [r"\midrule", r"\multicolumn{7}{@{}l}{\textit{Official test sets, mean of three searches}} \\ \addlinespace[2pt]"]
for d, name in FIVE:
    L += measure_rows(name, official(d))
write("measures.tex", L + [r"\bottomrule", r"\end{tabular}"])

head = [r"\toprule", "Policy" + COLS]
L = [r"\begin{longtable}{@{}llrrrrl@{}}",
     r"\caption{Three measures of the neural advantage for every pairing of an experiment with a policy, from the select set. "
     r"The columns are explained in Table~\ref{tab:measures}.}\label{tab:measuresall}\\",
     *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for b, name in B:
    L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{name}}}}} \\*"]
    for g in G:
        if (b, M[0], g) in gap:
            L += measure_rows(g if g == "R1" else "R1+" + g, dev(b, g))
write("measuresall.tex", L + [r"\end{longtable}"])

# Single-layer and stacked non-neural programs
NON = [r for r in D["rows"] if r["valid"] and r["route"] == "non_nn"]
NONE = r"\textit{none}"


def single_gap(b, m, g):
    p = [r["select"] for r in NON if (r["batch"], r["model"], r["layers"]) == (b, m, "single") and r["group"] in ("R1", g)]
    return f"{(gap[b, m, g]['nn'] - max(p)) / 50:.2f}" if p else NONE


L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{Valid non-neural programs} & \multicolumn{2}{c}{Gap under policy R1+A} \\ \cmidrule(lr){3-5}\cmidrule(l){6-7}",
     r"Experiment & Coding model & All & Single-layer & Stacked & All & Single-layer only \\"]
for b, name in B:
    L.append(r"\midrule")
    for m in M:
        c = [r["layers"] for r in NON if (r["batch"], r["model"]) == (b, m)]
        L.append(f"{name if m == M[0] else ''} & {m} & {len(c)} & {c.count('single')} & {c.count('stacked')} & "
                 f"{gap[b, m, 'A']['gap_pp']:.2f} & {single_gap(b, m, 'A')} " + r"\\")
write("layers.tex", L + [r"\bottomrule", r"\end{tabular}"])

head = [r"\toprule", r" & \multicolumn{3}{c}{All non-neural programs} & \multicolumn{3}{c}{Single-layer only} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}",
        "Policy & " + " & ".join(m.replace("-astra", "") for m in M * 2) + r" \\"]
L = [r"\begin{longtable}{@{}lrrrrrr@{}}",
     r"\caption{Gap when the non-neural program may be any valid program and when it must be single-layer, neural minus non-neural in percentage points on the select set. "
     r"The neural program is the same in both cases. \textit{None} means that the policy had no valid single-layer program to choose from, so the gap cannot be computed.}\label{tab:layersall}\\",
     *head, r"\endfirsthead", *head, r"\endhead", r"\bottomrule", r"\endfoot"]
for b, name in B:
    L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{name}}}}} \\*"]
    for g in G:
        if (b, M[0], g) in gap:
            L.append((g if g == "R1" else "R1+" + g) + " & " + " & ".join(f"{gap[b, m, g]['gap_pp']:.2f}" for m in M)
                     + " & " + " & ".join(single_gap(b, m, g) for m in M) + r" \\")
write("layersall.tex", L + [r"\end{longtable}"])

# Ablations. Later results go to results.json under "ablation", in the same form as in numbers.json.
AB, LATER = D["ablation"], P.get("ablation", {})


def ab_row(label, c, ref=False):
    cells = []
    for q in ("select", "feedback"):
        x = None if c is None else c.get(q)
        cells += [TODO, TODO] if x is None else [f"{x['correct']:,}", "reference" if ref else
                  f"{signed(x['diff'])} [{signed(x['ci'][0])}, {signed(x['ci'][1])}]"]
    return f"{label} & " + " & ".join(cells) + r" \\"


L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{Select set} & \multicolumn{2}{c}{Feedback set} \\ \cmidrule(lr){2-3}\cmidrule(l){4-5}",
     r"Program & Correct & Difference & Correct & Difference \\", r"\midrule",
     r"\multicolumn{5}{@{}l}{\textit{CIFAR-10, V100}} \\ \addlinespace[2pt]",
     ab_row("Complete program, run again", AB["full"], True),
     ab_row("Without stacked branches", AB["first"]),
     ab_row("Without the nonlinear kernel", AB["linear"]),
     ab_row("Smaller patch dictionaries", AB["raw256"]),
     ab_row("One view per image", AB["original"])]
for b, name in B[1:]:
    L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{name}}}}} \\ \addlinespace[2pt]",
          ab_row("Complete program, run again", LATER.get(b + "/full"), True), ab_row("Without stacked branches", LATER.get(b + "/first"))]
write("ablation.tex", L + [r"\bottomrule", r"\end{tabular}"])

STEPS = [("first", "Remove stacked branches"), ("original", "One view per image"), ("linear", "Remove the nonlinear kernel"),
         ("raw4", r"Remove the $4\times4$ patch branch"), ("scales", "Remove two descriptor scales"),
         ("raw256", "Smaller patch dictionaries"), ("components", "Fewer mixture components"),
         ("dims", "Fewer descriptor dimensions"), ("fisher", "Fisher vectors only for descriptors"),
         ("pooling", "Restore the older program's spatial pooling"), ("white", "Restore the older program's whitening"), ("ridge", "Choose the ridge penalty on held-out data")]


def step_cell(x):
    return TODO if x is None else f"{signed(x['diff'])} [{signed(x['ci'][0])}, {signed(x['ci'][1])}]"


L = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}rlrrr@{}}", r"\toprule", r"Step & Change, added to all earlier ones & Correct & From complete & From previous step \\", r"\midrule"]
c = LATER.get("steps/full")
L.append(f"0 & Complete program, run again & {TODO if c is None else format(c['correct'], ',')} & reference & " + r"\\")
for i, (k, name) in enumerate(STEPS, 1):
    c = LATER.get("steps/" + k) or {}
    L.append(f"{i} & {name} & {format(c['correct'], ',') if c else TODO} & {step_cell(c.get('full'))} & {step_cell(c.get('previous'))} " + r"\\")
write("steps.tex", L + [r"\bottomrule", r"\end{tabular}"])
