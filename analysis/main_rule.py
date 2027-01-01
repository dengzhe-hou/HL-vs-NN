"""The author's rule for the main conclusion on one dataset, fixed on January 1, 2027, before any official score was opened.

It looks only at the mean gaps of three searches for gpt-6-astra and gpt-6.3-astra. The gap is neural minus non-neural in percentage points.
1. Both means are less than 1 point away from zero: the two routes are close to a tie.
2. Otherwise, if the neural program leads for gpt-6-astra: its advantage decreased if the change is negative, and did not decrease if not.
3. Otherwise, if the non-neural program leads for gpt-6-astra: its advantage decreased if the change is positive, and did not decrease if not.
Exact fractions are used, so a mean gap of exactly 1 point is not a tie. Intervals never change the verdict.
"""
from fractions import Fraction
from math import log
from intervals import t_interval

LINE = 1
ORD = ("first", "second", "third")
OLD, NEW = r"\model{gpt-6-astra}", r"\model{gpt-6.3-astra}"
MEASURES = {"error ratio": lambda x, y: (1 - y) / (1 - x), "log odds": lambda x, y: log(x / (1 - x)) - log(y / (1 - y))}


def s2(v):
    return f"{float(v):.2f}".replace("-", "$-$")


def words(x):
    x = list(x)
    return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]


def gap(c):  # c = (correct neural, correct non-neural, test examples)
    return Fraction(100 * (c[0] - c[1]), c[2])


def verdict(old, new):
    """(leader for gpt-6-astra, decreased) from the two mean gaps, or None for a tie."""
    if abs(old) < LINE and abs(new) < LINE:
        return None
    if old == 0:
        raise ValueError("the rule does not cover a mean gap of exactly zero for gpt-6-astra with a lead of one point or more for gpt-6.3-astra")
    return ("neural", new < old) if old > 0 else ("non-neural", new > old)


def conclusion(name, old, new, ci=None):
    """Sentences for one dataset. old and new hold one entry per search: (nn, non_nn, n), "failed" or None if it is not there yet.

    ci gives the resampling intervals of the means, {"old": (lo, hi), "new": ..., "change": ...}. Returns None while a search is missing."""
    if None in old or None in new or len(old) != 3 or len(new) != 3:
        return None
    bad = [ORD[i] for i in range(3) if "failed" in (old[i], new[i])]
    if bad:
        return f"On {name}, a program has no score in the {words(bad)} search{'es' if len(bad) > 1 else ''}, so we draw no conclusion."
    g = {"old": [gap(c) for c in old], "new": [gap(c) for c in new]}
    g["change"] = [b - a for a, b in zip(g["old"], g["new"])]
    m = {k: sum(v) / 3 for k, v in g.items()}
    v = verdict(m["old"], m["new"])
    t = f"On {name}, the mean gap went from {s2(m['old'])} to {s2(m['new'])} points, so "
    t = [t + ("the two routes were close to a tie." if v is None else f"the advantage of the {v[0]} route {'decreased' if v[1] else 'did not decrease'}.")]
    ts = {k: t_interval(x) for k, x in g.items()}
    box = lambda x: f"[{s2(x[0])}, {s2(x[1])}]"
    t.append(f"The change was {s2(m['change'])} points, {box(ci['change'])} over examples and {box(ts['change'])} over searches.")
    label = {"change": "the change", "old": f"the gap of {OLD}", "new": f"the gap of {NEW}"}
    for kind, x in (("examples", ci), ("searches", ts)):
        zero = [label[k] for k in label if x[k][0] <= 0 <= x[k][1]]
        if zero:
            t.append(f"The interval over {kind} includes zero for {words(zero)}.")
    odd = [ORD[i] for i, x in enumerate(g["change"]) if x * m["change"] < 0]
    if odd:
        t.append(f"The change had the opposite sign in the {words(odd)} search{'es' if len(odd) > 1 else ''}.")
    other = []
    for k, h in MEASURES.items():
        d = sum(h(b[0] / b[2], b[1] / b[2]) - h(a[0] / a[2], a[1] / a[2]) for a, b in zip(old, new))
        if d * m["change"] < 0:
            other.append(k)
    if other:
        t.append(f"The {words(other)} changed in the other direction.")
    return " ".join(t)
