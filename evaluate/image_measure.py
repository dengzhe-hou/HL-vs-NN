import json
import resource
import signal
from contextlib import contextmanager
import time
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

import image_audit


@contextmanager
def deadline(seconds):
    if seconds is None:
        yield
        return
    def expired(*_):
        raise TimeoutError("Fit wall time exceeded")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class SlowSinglePrediction(TimeoutError):
    pass


def single_predictions(X, predict, sync, part):
    rows = []
    start = time.perf_counter()
    for row in X:
        rows.append(predict(row[None]))
        if part == "feedback" and len(rows) == 100:
            sync()
            elapsed = time.perf_counter() - start
            if elapsed > 30.0:
                raise SlowSinglePrediction(f"100 images: {elapsed:.4f}s, {10*elapsed:.3f} ms/image, "
                                           f"10000 projected: {100*elapsed:.2f}s")
    return np.concatenate(rows)


def feedback_diagnostics(job):
    folder = Path("runs") / str(job) / "feedback"
    metrics = json.loads((folder/"eval_metrics.json").read_text())
    if metrics["part"] != "feedback" or not metrics["single_ok"] or not metrics["shuffle_ok"]:
        raise ValueError("Invalid feedback")
    with np.load(folder/"predictions.npz") as data:
        y, pred = data["y_true"], data["y_pred"]
    assert y.shape == pred.shape == (5000,) and np.bincount(y).tolist() == [500]*10
    correct = int((y == pred).sum())
    assert (correct,5000) == (metrics["correct"],metrics["total"])
    errors = Counter((int(a),int(b)) for a,b in zip(y,pred) if a != b)
    return dict(correct=correct, total=5000, accuracy=correct/5000,
                recall=[float((pred[y==c]==c).mean()) for c in range(10)],
                confusions=[dict(true_class=a,pred_class=b,count=n)
                            for (a,b),n in sorted(errors.items(),key=lambda x:(-x[1],x[0]))[:15]])


class Classifier(Protocol):
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, seed: int): ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def evaluate(source, route, train, evaluation, seed, out, top_k=10, *, part="synthetic", model_kwargs=None, select=None, fit_seconds=None, audit=None):
    if audit is None:audit=vars(image_audit)
    guarded=audit["guarded"]
    audit["check_source"](source, route)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidate = out / "candidate.py"
    if (out / "feedback").exists() or (out / "predictions.npz").exists() or (candidate.exists() and candidate.read_text() != source):
        raise FileExistsError("Use a fresh directory or the matching generated candidate")
    candidate.write_text(source)
    for X, y in (train, evaluation):
        if X.dtype != np.uint8 or X.shape != (len(y), 32, 32, 3) or y.ndim != 1 or y.dtype.kind not in "iu":
            raise ValueError("Expected uint8 NHWC RGB and integer label vector")
    X, y = evaluation
    classes = np.unique(train[1])
    import torch
    if route == "nn":
        import torch._dynamo
        import torchvision
    else:
        from sklearn.utils.parallel import _get_threadpool_controller
        from sklearn.mixture import GaussianMixture
        _get_threadpool_controller()

    def sync():
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def predict(images):
        result = np.asarray(model.predict(images.copy()))
        if result.shape != (len(images),) or result.dtype.kind not in "iu" or not np.isin(result, classes).all():
            raise ValueError("Expected one known integer class per image")
        return result.copy()

    with guarded(route):
        scope = {"__name__": "candidate"}
        exec(compile(source, "candidate.py", "exec"), scope)
        model: Classifier = scope["Classifier"](**(model_kwargs or {}))
        sync()
        start = time.perf_counter()
        try:
            with deadline(fit_seconds):
                model.fit(*train, seed)
                sync()
            fitted = time.perf_counter()
            if fit_seconds is not None and fitted - start > fit_seconds:
                raise TimeoutError("Fit wall time exceeded")
        except Exception as exc:
            exc.fit_elapsed = time.perf_counter() - start
            raise
    (out / "fit.json").write_text(json.dumps(dict(fit_seconds=fitted-start, fit_limit_seconds=fit_seconds)))

    seen=set()
    keep=[]
    stores=set()
    def size(x):
        if id(x) in seen:return 0
        seen.add(id(x))
        keep.append(x)
        if isinstance(x,np.ndarray) or torch.is_tensor(x):
            if isinstance(x,np.ndarray):
                key=("cpu",x.ctypes.data,int(x.nbytes))
            else:
                key=(str(x.device),x.untyped_storage().data_ptr()+x.storage_offset()*x.element_size(),x.numel()*x.element_size())
            if key in stores:return 0
            stores.add(key)
            return key[2]
        if isinstance(x,torch.nn.Module):return size(list(x.parameters())+list(x.buffers()))
        if isinstance(x,dict):return sum(size(v) for v in x.values())
        if isinstance(x,(tuple,list,set)):return sum(size(v) for v in x)
        if hasattr(x,"__dict__") and not isinstance(x,type):return size(vars(x))
        return 0
    state_bytes=size(model)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    active={"cudnn.allow_tf32":torch.backends.cudnn.allow_tf32,
            "cuda.matmul.allow_tf32":torch.backends.cuda.matmul.allow_tf32,
            "cudnn.deterministic":torch.backends.cudnn.deterministic,
            "cudnn.benchmark":torch.backends.cudnn.benchmark}
    config_path=out/"config.json"
    config=json.loads(config_path.read_text())
    config["inference"]=active
    config_path.write_text(json.dumps(config,indent=2))
    assert list(active.values())==[False,False,True,False]
    def score(pair, folder, name):
        X, y = pair
        folder.mkdir(exist_ok=True)
        with guarded(route):
            before = time.perf_counter()
            pred = predict(X)
            sync()
            inferred = time.perf_counter()
        np.savez(folder / "first_pass.npz", y_true=y, y_pred=pred, index=np.arange(len(y)))
        with guarded(route):
            single_start = time.perf_counter()
            singles = single_predictions(X, predict, sync, name)
            sync()
            single_ms=(time.perf_counter()-single_start)*1000/len(y)
            order = np.random.default_rng(seed).permutation(len(y))
            shuffled = predict(X[order])
        np.savez(folder / "predictions.npz", y_true=y, y_pred=pred, single=singles,
                 order=order, shuffled=shuffled)
        errors = Counter((int(a), int(b)) for a, b in zip(y, pred) if a != b)
        metrics = dict(state_bytes=state_bytes,single_ms=single_ms,first_pass_ms=(inferred-before)*1000/len(X),has_tobytes=".tobytes(" in source,cache_hint=any(k in source.lower() for k in (".tobytes(", "cache", "memoiz")),part=name, model_kwargs=model_kwargs or {}, route=route, seed=seed, correct=int((pred == y).sum()), total=len(y),
                       fit_limit_seconds=fit_seconds, fit_seconds=fitted-start, predict_seconds=inferred-before,
                       process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       single_ok=bool(np.array_equal(pred, singles)),
                       shuffle_ok=bool(np.array_equal(pred[order], shuffled)),
                       errors=[dict(true=a, predicted=b, count=n)
                               for (a, b), n in errors.most_common(top_k)])
        if torch.cuda.is_initialized():
            metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        (folder / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))
        if not metrics["single_ok"] or not metrics["shuffle_ok"]:
            raise ValueError("Cross-sample inference check failed")
        return metrics

    if select is None:
        return score(evaluation, out, part)
    return {"feedback": score(evaluation, out / "feedback", "feedback"),
            "select": score(select, out / "select", "select")}
