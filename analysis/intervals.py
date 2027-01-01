"""The two 95% intervals of the main comparison, chosen by the author before any official score was opened.

resample    resamples the test examples. Every program is scored on the same resampled examples, and a mean over searches
            is taken for each example first. Generator, seed, number of resamples and percentiles are those frozen for the image tests.
t_interval  uses the three values of the three searches, t distribution with two degrees of freedom.
"""
import numpy as np

T2 = 4.303


def resample(v, searches=1):
    """v: for each example an integer difference, summed over the searches. Returns the interval of the mean in points."""
    values, counts = np.unique(np.asarray(v, dtype=int), return_counts=True)
    n = len(v)
    draws = np.random.Generator(np.random.PCG64(0)).multinomial(n, counts / n, size=10000)
    lo, hi = np.percentile(draws @ values * 100.0 / (n * searches), [2.5, 97.5])
    return float(lo), float(hi)


def t_interval(x):
    x = [float(v) for v in x]
    assert len(x) == 3
    half = T2 * np.std(x, ddof=1) / 3 ** 0.5
    return float(np.mean(x) - half), float(np.mean(x) + half)


def dataset(hit, models):
    """hit[model, route, search] is a boolean array over the same examples, or absent. The first model is the oldest, the last the newest.

    Keys of the result: model/search, model/mean, change/search, change/mean."""
    out, gaps = {}, {}
    for s in (1, 2, 3):
        for m in models:
            if (m, "nn", s) in hit and (m, "non_nn", s) in hit:
                gaps[m, s] = hit[m, "nn", s].astype(int) - hit[m, "non_nn", s]
        if (models[0], s) in gaps and (models[-1], s) in gaps:
            gaps["change", s] = gaps[models[-1], s] - gaps[models[0], s]
    for (k, s), v in gaps.items():
        out[f"{k}/{s}"] = resample(v)
    for k in (*models, "change"):
        if all((k, s) in gaps for s in (1, 2, 3)):
            out[f"{k}/mean"] = resample(sum(gaps[k, s] for s in (1, 2, 3)), 3)
    return out
