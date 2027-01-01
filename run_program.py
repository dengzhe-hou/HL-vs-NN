"""Fit one program and score it with the evaluation code used in the paper.

Examples, from the package root:
  python run_program.py --dataset cifar10 --route non_nn --program programs/C10-A100/P0/non_nn/candidate.py --out out/p0
  python run_program.py --dataset text --route nn --program programs/text/pilot/P0/nn/candidate.py --out out/ag --part test --share 10

--part dev scores the feedback and select sets. --part test scores the official test set.
Programs run in this process. The source checks are not a sandbox, so run only code you trust.
"""
import argparse
import csv
import gzip
import io
import json
import pickle
import sys
import tarfile
import time
import wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "evaluate"))
DATA = ROOT / "data"
CIFAR = {"cifar10": ("cifar-10-python.tar.gz", [f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)], "cifar-10-batches-py/test_batch", "labels"),
         "cifar100": ("cifar-100-python.tar.gz", ["cifar-100-python/train"], "cifar-100-python/test", "fine_labels")}


def cifar(name, test):
    tar, train, held, key = CIFAR[name]
    x, y = [], []
    with tarfile.open(DATA / "raw" / tar, "r:gz") as f:
        for member in [held] if test else train:
            d = pickle.load(f.extractfile(member), encoding="latin1")
            x.append(d["data"])
            y.extend(d[key])
    return np.concatenate(x).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(y)


def training(ds):
    if ds in CIFAR:
        return cifar(ds, False)
    x = np.load(DATA / f"{ds}.npy", allow_pickle=ds == "text", mmap_mode=None if ds == "text" else "r")
    return x, np.load(DATA / f"{ds}_y.npy")


def official_test(ds):
    if ds in CIFAR:
        a, b = cifar(ds, True)
    elif ds == "tabular":
        with gzip.open(DATA / "covtype.data.gz") as f:
            rows = np.loadtxt(f, skiprows=15120, delimiter=",", dtype=np.int32)
        a, b = rows[:, :-1].astype("f"), rows[:, -1] - 1
    elif ds == "text":
        with (DATA / "test.csv").open() as f:
            rows = list(csv.reader(f))
        a, b = np.array([r[1] + " " + r[2] for r in rows], object), np.array([int(r[0]) - 1 for r in rows])
    else:
        names = (DATA / "testing_list.txt").read_text().splitlines()
        labels = json.loads((DATA / "labels.json").read_text())
        lookup = {n: j for j, n in enumerate(names)}
        b = np.array([labels.index(n.split("/")[0]) for n in names])
        a = np.zeros((len(names), 16000), dtype=np.int16)
        with tarfile.open(DATA / "speech.tar.gz", "r|gz") as f:
            for entry in f:
                n = entry.name.removeprefix("./")
                if n in lookup:
                    with wave.open(io.BytesIO(f.extractfile(entry).read())) as w:
                        v = np.frombuffer(w.readframes(w.getnframes()), "<i2")
                    a[lookup.pop(n), :len(v)] = v
        assert not lookup, "missing test recordings"
    assert len(a) == len(b) == dict(cifar10=10000, cifar100=10000, tabular=565892, text=7600, speech=11005)[ds]
    return a, b


def limit_memory(torch):
    """The memory cap of the A100 runs: at most 40 GiB, with max(4 GiB, 10%) of the card left free."""
    if not torch.cuda.is_available():
        return "cpu"
    free, total = torch.cuda.mem_get_info()
    cap = min(40 * 2**30, free - max(4 * 2**30, total // 10))
    setter = torch.cuda.set_per_process_memory_fraction
    setter(cap / total)

    def tighter_only(fraction, device=None):
        return setter(min(fraction, cap / total), device)
    torch.cuda.set_per_process_memory_fraction = tighter_only
    torch.cuda.memory.set_per_process_memory_fraction = tighter_only
    return torch.cuda.get_device_name()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=[*CIFAR, "tabular", "text", "speech"], required=True)
    p.add_argument("--route", choices=["nn", "non_nn"], required=True)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["dev", "test"], default="dev")
    p.add_argument("--share", type=int, choices=[1, 10, 100], default=100, help="percent of the fitting set")
    p.add_argument("--fit-seconds", type=int, default=4200)
    a = p.parse_args()
    ds = a.dataset
    read = lambda name: json.loads((DATA / "splits" / f"{name}.json").read_text())
    ids = read(ds)
    ids = ids.get("indices", ids)
    fit = ids["fit"] if a.share == 100 else read(f"{ds}_{a.share}")["fit"]
    import torch
    torch.set_num_threads(1)
    if ds in CIFAR:
        from image_measure import evaluate
    else:
        from domain_measure import evaluate
    a.out.mkdir(parents=True)
    device = limit_memory(torch)
    (a.out / "config.json").write_text(json.dumps(dict(dataset=ds, route=a.route, program=str(a.program), part=a.part, share=a.share,
                                                      device=device, torch=torch.__version__, numpy=np.__version__, seed=0)))
    x, y = training(ds)
    start = time.monotonic()
    source = a.program.read_text()
    if a.part == "dev":
        m = evaluate(source, a.route, (x[fit], y[fit]), (x[ids["feedback"]], y[ids["feedback"]]), 0, a.out,
                     select=(x[ids["select"]], y[ids["select"]]), fit_seconds=a.fit_seconds)
    else:
        extra = {"single_indices": np.array(read("tabular_test_single")["indices"])} if ds == "tabular" else {}
        m = {"test": evaluate(source, a.route, (x[fit], y[fit]), official_test(ds), 0, a.out, part="test", fit_seconds=a.fit_seconds, **extra)}
    for part, v in m.items():
        print(part, v["correct"], v["total"], f'{100 * v["correct"] / v["total"]:.2f}%', f'fit {v["fit_seconds"]:.1f} s')
    print(f"{time.monotonic() - start:.0f} s in total")


if __name__ == "__main__":
    main()
