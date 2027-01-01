"""Invented numbers only. python test_main_rule.py"""
from fractions import Fraction as Fr
import numpy as np
from intervals import dataset, resample, t_interval
from main_rule import conclusion, verdict

N = 10000
CI = {k: (1, 2) for k in ("old", "new", "change")}


def say(old, new, ci=CI):  # gaps in hundredths of a point, one per search
    return conclusion("X", *([(8000 + g, 8000, N) for g in x] for x in (old, new)), ci)


T, NL, NN = "close to a tie", "advantage of the neural route", "advantage of the non-neural route"
for old, new, want, no in [
    ((50, 60, 70), (-90, -80, -70), [T], [NL, NN, "advantage"]),                       # 1 tie, also when the sign changes
    ((500, 600, 700), (300, 300, 300), [NL, "route decreased"], [T]),          # 2 neural lead, negative change
    ((500, 600, 700), (-300, -300, -300), [NL, "route decreased"], [T]),       # 2 the lead passes to the other route
    ((500, 600, 700), (700, 700, 700), [NL, "did not decrease"], [T]),                 # 2 positive change
    ((500, 600, 700), (600, 600, 600), [NL, "did not decrease"], [T]),                 # 2 no change
    ((-500, -600, -700), (-300, -300, -300), [NN, "route decreased"], [T]),    # 3 non-neural lead, positive change
    ((-500, -600, -700), (-900, -900, -900), [NN, "did not decrease"], [T]),           # 3 negative change
    ((-500, -600, -700), (-600, -600, -600), [NN, "did not decrease"], [T]),           # 3 no change
    ((100, 100, 100), (50, 50, 50), [NL, "route decreased"], [T]),             # exactly 1 is not a tie
    ((99, 100, 101), (0, 0, 0), [NL, "route decreased"], [T]),                 # exactly 1 as a mean
    ((50, 50, 50), (100, 100, 100), [NL, "did not decrease"], [T]),
    ((-100, -100, -100), (-50, -50, -50), [NN, "route decreased"], [T]),
    ((-50, -50, -50), (-100, -100, -100), [NN, "did not decrease"], [T]),
    ((99, 100, 100), (-99, -100, -100), [T], [NL, NN]),                                # just below 1, although it prints as 1.00
]:
    t = say(old, new)
    assert all(w in t for w in want) and not any(w in t for w in no), (old, new, t)
assert verdict(Fr(1), Fr(0)) == ("neural", True) and verdict(Fr(0), Fr(0)) is None
try:
    verdict(Fr(0), Fr(2))
    raise SystemExit("a gap of zero should be refused")
except ValueError:
    pass
ok = [(8100, 8000, N)] * 3
assert conclusion("X", [*ok[:2], None], ok) is None
t = conclusion("X", [ok[0], "failed", ok[0]], ok)
assert "second search, so we draw no conclusion" in t and "advantage" not in t and "tie" not in t
t = say((500, 600, 700), (300, 300, 750))
assert "opposite sign in the third search" in t
t = say((500, 600, 700), (300, 300, 300), {**CI, "change": (-3, 0), "new": (-1, 1)})
assert "over examples includes zero for the change and the gap of \\model{gpt-6.3-astra}." in t
assert not any(w in say(a, b).lower() for a in ((50,) * 3, (500, 600, 700), (-500,) * 3) for b in ((50,) * 3, (900,) * 3) for w in ("significan", "stead", "stable", "stabl"))

# intervals checked by hand, from the development changes of CIFAR-10, CIFAR-100 and Covertype
for x, lo, hi, tol in (((-8.72, -7.36, -4.88), -11.82, -2.15, .011), ((-6.78, -13.24, -4.84), -19.2, 2.6, .06), ((1.75, 2.38, 2.54), 1.19, 3.26, .011)):
    a, b = t_interval(x)
    assert abs(a - lo) < tol and abs(b - hi) < tol, (x, a, b)
# the same draws as the frozen function of the image tests
rng = np.random.default_rng(5)
a, b = rng.random(4000) < .8, rng.random(4000) < .7
d = a.astype(np.int8) - b.astype(np.int8)
s = np.random.Generator(np.random.PCG64(0)).multinomial(4000, np.bincount(d + 1, minlength=3) / 4000, size=10000)
assert np.allclose(resample(d), np.percentile((s[:, 2] - s[:, 0]) * 100.0 / 4000, [2.5, 97.5]))
# against plain resampling of examples with all twelve programs kept together
M = ("o", "n")
hit = {(m, r, k): rng.random(2000) < p for m, pn, pq in (("o", .9, .6), ("n", .92, .8)) for r, p in (("nn", pn), ("non_nn", pq)) for k in (1, 2, 3)}
ci = dataset(hit, M)
g = np.stack([[hit[m, "nn", k].astype(float) - hit[m, "non_nn", k] for k in (1, 2, 3)] for m in M])
boot = np.array([(g[:, :, i].mean(2)) for i in (rng.integers(0, 2000, 2000) for _ in range(4000))]) * 100
for key, v in (("o/2", boot[:, 0, 1]), ("change/3", boot[:, 1, 2] - boot[:, 0, 2]), ("n/mean", boot[:, 1].mean(1)), ("change/mean", (boot[:, 1] - boot[:, 0]).mean(1))):
    assert np.abs(np.percentile(v, [2.5, 97.5]) - ci[key]).max() < .25, (key, ci[key])
del hit["n", "nn", 3]
assert {"change/3", "change/mean", "n/mean"}.isdisjoint(dataset(hit, M)) and "o/mean" in dataset(hit, M)
print("rule and intervals: all checks passed")
