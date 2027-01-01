"""Recount the pilot, the finished searches beyond images and the program changes from the published predictions.

Run after recount.py. Writes results.json, which make_tables.py reads. Official tests are not part of this package yet,
so their cells stay marked as TODO in the tables.
"""
import csv
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
ROOT = here.parent
SECTIONS = ("ablation", "curve", "domains", "domains_pilot", "official", "sealed", "svhn")
P = {k: {} for k in SECTIONS}


def count(path, part="select"):
    m = json.loads((path / "metrics.json").read_text())[part]
    with np.load(path / f"{part}.npz") as z:
        y, p = z["y_true"], z["y_pred"]
        assert np.array_equal(p, z["single"]) and np.array_equal(p[z["order"]], z["shuffled"])
    assert (int((y == p).sum()), len(y)) == (m["correct"], m["total"])
    return m, y == p


def cell(m, ok):
    return dict(correct=int(ok.sum()), n=len(ok), fit_seconds=m["fit_seconds"], pass_ms=m["first_pass_ms"])


other = list(csv.DictReader(open(ROOT / "programs/other_runs.csv")))
for x in other:
    if x["name"].endswith("/pilot") or x["kind"] == "pilot":
        who = "P0" if x["kind"] == "start" else "gpt-6.3-astra"
        P["domains_pilot"][f'{x["name"].split("/")[0]}/{who}/{x["route"]}'] = cell(*count(ROOT / x["path"]))
    elif x["kind"] == "start" and "/" in x["name"]:
        c = cell(*count(ROOT / x["path"]))
        print("starting program", x["name"], x["route"], x["gpu"], f'{100 * c["correct"] / c["n"]:.2f}', f'{c["fit_seconds"]:.1f} s')

# Delivery under policy A: best select score, ties go to R1 and then to the lower index.
groups = {}
for x in csv.DictReader(open(ROOT / "programs/candidates.csv")):
    if x["experiment"] in ("tabular", "text", "speech") and x["valid"] == "1":
        m, ok = count(ROOT / x["path"])
        key = f'{x["experiment"]}/{x["model"]}/{x["route"]}/{x["search"]}'
        groups.setdefault(key, []).append((-int(ok.sum()), x["group"] != "R1", int(x["index"]), len(ok)))
for key, v in groups.items():
    best = min(v)
    P["domains"][key] = dict(correct=-best[0], n=best[3])


def pair(a, b):  # difference in points and 95% interval from 10,000 resamples
    v = a.astype(int) - b.astype(int)
    n = np.array([(v == 1).sum(), (v == -1).sum(), (v == 0).sum()])
    s = np.random.default_rng(0).multinomial(len(v), n / len(v), size=10000)
    return 100 * v.mean(), np.percentile(100 * (s[:, 0] - s[:, 1]) / len(v), [2.5, 97.5])


for kind, name in (("steps", "steps"), ("c10_a100", "C10-A100"), ("c100_a100", "C100-A100")):
    f = ROOT / f"programs/ablation/{kind}.csv"
    if not f.exists():
        continue
    rows = list(csv.DictReader(f.open()))
    hit = {(x["part"], x["step"]): count(ROOT / "programs/ablation" / kind / x["step"], x["part"])[1] for x in rows}
    last = {}
    for x in rows:
        q, h = x["part"], hit[x["part"], x["step"]]
        out = {"correct": int(h.sum())}
        for k, ref in (("full", hit[q, "full"]), ("prev", last.get(q, hit[q, "full"]))):
            diff, ci = pair(h, ref)
            theirs = [float(x[k + "_low"]), float(x[k + "_high"])]
            assert abs(diff - float(x[k + "_pp"])) < 1e-9 and np.abs(ci - theirs).max() < .07
            out[k] = {"diff": diff, "ci": theirs}
        if x.get("old_pp"):  # against the program delivered by gpt-6-astra
            out["old"] = {"diff": float(x["old_pp"]), "ci": [float(x["old_low"]), float(x["old_high"])]}
        last[q] = h
        if kind == "steps":
            P["ablation"][("steps/" if q == "select" else "steps-feedback/") + x["step"]] = {**out, "previous": out["prev"]}
        elif x["step"] in ("full", "first"):
            P["ablation"].setdefault(f'{name}/{x["step"]}', {})[q] = {"correct": out["correct"], **out["full"]}
        print(name, q, x["step"], out["correct"], "against complete", round(out["full"]["diff"], 2), "against previous", round(out["prev"]["diff"], 2))
(here / "results.json").write_text(json.dumps(P, indent=1))
for k, v in P["domains"].items():
    print(k, v["correct"], v["n"], f'{100 * v["correct"] / v["n"]:.2f}')
for k, v in P["domains_pilot"].items():
    print("pilot", k, f'{100 * v["correct"] / v["n"]:.2f}')
