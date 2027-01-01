"""Recompute every development number for images from the published per-image predictions.

Run from any folder: python analysis/recount.py. Writes numbers.json next to itself.
"""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"]
ROUTES = ["nn", "non_nn"]
N = 5000
preds = {}
with open(ROOT / "programs/candidates.csv") as f:
    index = [r for r in csv.DictReader(f) if r["experiment"] in ("C10-V100", "C10-A100", "C100-A100")]
# Number of stacked coding levels of each valid non-neural program, classified by reading the source.
LAYERS = {(r["experiment"], r["model"], r["route"], f'{r["group"].lower()}_{r["index"]}'): r["layers"] or None for r in index}


def read(p):
    return json.loads(Path(p).read_text())


def measure(folder, key):
    out = {}
    for part in ("feedback", "select"):
        with np.load(folder / f"{part}.npz") as z:
            y, p, s, o, h = (z[k] for k in ("y_true", "y_pred", "single", "order", "shuffled"))
        assert len(y) == N and np.array_equal(p, s) and np.array_equal(p[o], h)
        m = read(folder / "metrics.json")[part]
        out[part] = int((y == p).sum())
        assert out[part] == m["correct"]
        out[part + "_first_pass_ms"] = m["predict_seconds"] * 1000 / N
        if part == "select":
            preds[key] = (y, p)
            out.update(fit_seconds=m["fit_seconds"], state_bytes=m.get("state_bytes"),
                       gpu_peak_mib=m.get("cuda_peak_allocated_bytes", 0) / 2**20,
                       constant=bool(len(np.unique(p)) == 1))
    src = folder / "candidate.py"
    if src.exists():
        out["source_lines"] = len(src.read_text().splitlines())
        if key[2] == "non_nn" and key[1] != "P0":
            out["layers"] = LAYERS[key]
    return out


rows = []
for x in index:
    r = dict(batch=x["experiment"], model=x["model"], route=x["route"], group=x["group"], index=int(x["index"]),
             label=f'{x["group"].lower()}_{x["index"]}', valid=x["valid"] == "1", attempts=int(x["attempts"]))
    if r["valid"]:
        r.update(measure(ROOT / x["path"], (r["batch"], r["model"], r["route"], r["label"])))
    rows.append(r)

P0 = {b: {r: ROOT / "programs" / b / "P0" / r for r in ROUTES} for b in ("C10-V100", "C10-A100", "C100-A100")}
p0 = {b: {r: measure(p, (b, "P0", r, "p0")) for r, p in d.items()} for b, d in P0.items()}


def overlap(a, b):
    (y, n), (yy, f) = preds[a], preds[b]
    assert np.array_equal(y, yy)
    nc, fc = n == y, f == y
    return dict(both=int((nc & fc).sum()), nn_only=int((nc & ~fc).sum()),
                non_nn_only=int((~nc & fc).sum()), neither=int((~nc & ~fc).sum()),
                agree=int((n == f).sum()))


groups, delivery, parents, gaps = [], [], {}, []
for batch in P0:
    pols = ["R1", "A"] if batch == "C10-V100" else ["R1", "A", "B", "C", "D"]
    for model in MODELS:
        won = {}
        for route in ROUTES:
            cell = [r for r in rows if (r["batch"], r["model"], r["route"]) == (batch, model, route)]
            r1 = [r for r in cell if r["valid"] and r["group"] == "R1"]
            parents[f"{batch}/{model}/{route}"] = min(r1, key=lambda r: (-r["feedback"], r["index"]))["label"]
            for g in pols:
                own = [r["select"] for r in cell if r["valid"] and r["group"] == g]
                groups.append(dict(batch=batch, model=model, route=route, group=g, valid=len(own),
                                   mean=float(np.mean(own)) if own else None,
                                   min=min(own, default=None), max=max(own, default=None)))
                pool = [r for r in cell if r["valid"] and r["group"] in ("R1", g)]
                w = min(pool, key=lambda r: (-r["select"], r["group"] != "R1", r["index"]))
                won[route, g] = w
                delivery.append(dict(policy=g, pool=len(pool), **w))
        for g in pols:
            a, b = won["nn", g], won["non_nn", g]
            gaps.append(dict(batch=batch, model=model, policy=g, nn=a["select"], non_nn=b["select"],
                             gap=a["select"] - b["select"], gap_pp=(a["select"] - b["select"]) / 50,
                             **overlap((batch, model, "nn", a["label"]), (batch, model, "non_nn", b["label"]))))
p0_gaps = {b: dict(gap_pp=(d["nn"]["select"] - d["non_nn"]["select"]) / 50,
                   **overlap((b, "P0", "nn", "p0"), (b, "P0", "non_nn", "p0"))) for b, d in p0.items()}
validity = {b: dict(total=sum(r["batch"] == b for r in rows),
                    valid=sum(r["batch"] == b and r["valid"] for r in rows),
                    by_attempts=dict(Counter(str(r["attempts"]) for r in rows if r["batch"] == b and r["valid"])),
                    by_cell={f"{m}/{t}": f'{sum(r["valid"] for r in rows if (r["batch"], r["model"], r["route"]) == (b, m, t))}/'
                                          f'{sum((r["batch"], r["model"], r["route"]) == (b, m, t) for r in rows)}'
                             for m in MODELS for t in ROUTES}) for b in P0}

# Ablation of one delivered program, CIFAR-10 on the V100, gpt-6.3-astra, a_3. Differences are paired by image.
def interval(d, scale):
    """95% bootstrap interval of the mean of small integer differences, in points, from 200,000 resamples."""
    v, c = np.unique(d, return_counts=True)
    s = np.random.default_rng(0).multinomial(len(d), c / len(d), size=200000) @ v * scale / len(d)
    return [float(x) for x in np.percentile(s, [2.5, 97.5])]


def hits(job, part):
    with np.load(job / f"{part}.npz") as z:
        assert np.array_equal(z["single"], z["y_pred"]) and np.array_equal(z["y_pred"][z["order"]], z["shuffled"])
        return z["y_true"], z["y_pred"]


ABL = ROOT / "programs/ablation/separate"
JOBS = {k: ABL / k for k in ("full", "first", "linear", "raw256", "original")}
JOBS["delivered"] = next(ROOT / r["path"] for r in index if (r["experiment"], r["model"], r["route"], r["group"], r["index"])
                         == ("C10-V100", MODELS[2], "non_nn", "A", "3"))
ablation = {}
for part in ("select", "feedback"):
    y0, full = hits(JOBS["full"], part)
    for k, job in JOBS.items():
        y, p = hits(job, part)
        assert np.array_equal(y, y0)
        d = (p == y).astype(int) - (full == y)
        ablation.setdefault(k, {})[part] = dict(correct=int((p == y).sum()), diff=100 * float(d.mean()), ci=interval(d, 100),
                                                changed=int((p != full).sum()), gain=int((d > 0).sum()), loss=int((d < 0).sum()))
yy, first = hits(JOBS["first"], "select")
hit = {}
for m in (MODELS[0], MODELS[2]):
    for r in ROUTES:
        w = next(x for x in delivery if (x["batch"], x["model"], x["route"], x["policy"]) == ("C10-V100", m, r, "A"))
        y, p = preds["C10-V100", m, r, w["label"]]
        assert np.array_equal(y, yy)
        hit[m, r] = (p == y).astype(int)
g_new = hit[MODELS[2], "nn"] - (first == yy)
g_old = hit[MODELS[0], "nn"] - hit[MODELS[0], "non_nn"]
ablation["pruned_gap"] = dict(gap=100 * float(g_new.mean()), ci=interval(g_new, 100),
                              change=100 * float((g_new - g_old).mean()), change_ci=interval(g_new - g_old, 100))
out = dict(ablation=ablation, rows=rows, p0=p0, p0_gaps=p0_gaps, groups=groups, delivery=delivery, parents=parents,
           gaps=gaps, validity=validity)
(Path(__file__).parent / "numbers.json").write_text(json.dumps(out, indent=1))
# which select images each delivered A100 program gets right under policy R1+A, for the intervals of the first search
np.savez_compressed(Path(__file__).parent / "dev_hits.npz", **{
    f'{w["batch"]}/{w["model"]}/{w["route"]}/{k}': v for w in delivery if w["policy"] == "A" and w["batch"] != "C10-V100"
    for k, v in zip(("y", "hit"), (lambda y, p: (y, p == y))(*preds[w["batch"], w["model"], w["route"], w["label"]]))})
for g in gaps:
    print(g["batch"], g["model"], g["policy"], g["nn"], g["non_nn"], f'{g["gap_pp"]:.2f}', g["both"], g["nn_only"], g["non_nn_only"], g["neither"], g["agree"])
print({b: round(d["gap_pp"], 2) for b, d in p0_gaps.items()}, json.dumps(validity), parents)
