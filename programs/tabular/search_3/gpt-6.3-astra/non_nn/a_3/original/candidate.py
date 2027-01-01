import math
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


_C = 7
_EYE = np.eye(_C, dtype=np.float64)


def _normalize(p):
    p = np.maximum(p, 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def _power(p, exponent):
    return _normalize(np.maximum(p, 1e-10) ** exponent)


def _softmax(p, scale):
    z = p * scale
    z -= z.max(axis=1, keepdims=True)
    return _normalize(np.exp(z))


def _features(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    wild = X[:, 10:14].argmax(axis=1)
    soil = X[:, 14:54].argmax(axis=1)
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    sn = np.sin(ar)
    cs = np.cos(ar)
    dx = sn * np.sin(sr)
    dy = cs * np.sin(sr)
    gx = sn * np.tan(sr)
    gy = cs * np.tan(sr)
    water = e - v
    dh = np.hypot(h, v)
    grad = v / (h + 30.0)
    angle = np.arctan2(v, h + 1.0)
    shade = (m + n + t) / 3.0
    contrast = m - t
    span = np.maximum.reduce([m, n, t]) - np.minimum.reduce([m, n, t])
    fall = h * np.tan(sr)
    lo = np.minimum(r, f)
    hi = np.maximum(r, f)

    compact = np.column_stack((
        X[:, :10], water, dh, np.abs(v), grad,
        r + f, r - f, np.abs(r - f),
        h + r, h + f, sn, cs, dx, dy,
        shade, contrast, wild, soil, X[:, 10:]
    ))

    engineered = np.column_stack((
        water, dh, np.abs(v), grad, angle,
        e + v, e - 0.5 * v, e - 1.5 * v,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        water - 0.05 * h, water + 0.05 * h,
        e - 0.1 * r, e + 0.1 * r,
        e - 0.1 * f, e + 0.1 * f,
        r + f, r - f, np.abs(r - f),
        r + h, r - h, np.abs(r - h),
        f + h, f - h, np.abs(f - h),
        r + f + h, r + f - h,
        lo, hi, np.minimum(lo, h),
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        r / (f + 100.0), h / (r + 100.0), h / (f + 100.0),
        np.log1p(h), np.log1p(r), np.log1p(f),
        sn, cs, dx, dy, np.cos(sr),
        (a + 180.0) % 360.0, (a + 90.0) % 360.0,
        np.abs(a - 180.0), s * sn, s * cs,
        shade, contrast, span, m + t, n - m, n - t,
        2.0 * n - m - t, m / (n + 1.0), t / (n + 1.0),
        s * h, s * v, v - fall, v + fall,
        np.abs(v - fall), v / (fall + 10.0),
        e - fall, e + fall,
        e + 65.0 * dx, e - 65.0 * dx,
        e + 65.0 * dy, e - 65.0 * dy,
        e + 0.035 * (r - f), e - 0.035 * (r - f),
        e + 0.035 * (r + f), e - 0.035 * (r + f),
        water + 0.05 * r, water - 0.05 * r,
        water + 0.05 * f, water - 0.05 * f,
        h * dx, h * dy, gx, gy
    ))

    extended = np.column_stack((
        X[:, :10], engineered, wild, soil, X[:, 10:]
    ))

    terrain = np.column_stack((
        e, h, v, r, f, water, dh, grad,
        s, a, m, n, t, dx, dy, sn, cs,
        r + f, r - f, r + h, f + h,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        contrast, shade, wild, soil
    ))

    spatial = np.column_stack((
        e, r, f, h, v, water, e - 0.5 * v,
        r + f, r - f, h + r, h - r, h + f, h - f,
        e + 0.075 * r, e - 0.075 * r,
        e + 0.075 * f, e - 0.075 * f,
        e + 0.15 * h, e - 0.15 * h,
        water + 0.075 * f, water - 0.075 * f,
        water + 0.075 * r, water - 0.075 * r,
        dx, dy, s, n, m, t, wild, soil, X[:, 10:]
    ))

    categorical = np.column_stack((
        X[:, :10], engineered, wild, soil
    ))

    context = np.column_stack((
        e, h, v, r, f, s, water, wild, soil,
        dx, dy, gx, gy, m, n, t, sn, cs, grad
    ))

    return tuple(np.ascontiguousarray(z, dtype=np.float32) for z in
                 (compact, extended, terrain, spatial, categorical, context))


def _metrics(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    w = X[:, 10:14]
    soil = X[:, 14:54]
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    dx = np.sin(ar) * np.sin(sr)
    dy = np.cos(ar) * np.sin(sr)
    water = e - v
    dh = np.hypot(h, v)

    geo = np.column_stack((
        e / 34.0, water / 55.0,
        h / 145.0, r / 210.0, f / 210.0,
        v / 75.0, w * 15.0
    ))

    spatial = np.column_stack((
        e / 45.0, water / 85.0,
        h / 180.0, r / 260.0, f / 260.0,
        dx / 0.30, dy / 0.30,
        s / 22.0, w * 12.0, soil * 1.55
    ))

    local = np.column_stack((
        e / 68.0, water / 100.0,
        h / 240.0, v / 68.0, r / 420.0, f / 420.0,
        dx / 0.17, dy / 0.17,
        m / 75.0, n / 70.0, t / 95.0,
        w * 8.0, soil * 1.25
    ))

    ecological = np.column_stack((
        e / 80.0, water / 130.0,
        np.log1p(h / 60.0) / 1.6,
        v / 55.0, r / 780.0, f / 780.0,
        dx / 0.21, dy / 0.21,
        s / 20.0, w * 5.0, soil * 2.0
    ))

    ridge = np.column_stack((
        e / 155.0, water / 240.0,
        h / 370.0, v / 85.0,
        r / 1050.0, f / 1050.0,
        dx / 0.31, dy / 0.31,
        s / 25.0, m / 100.0, n / 100.0, t / 130.0,
        np.log1p(dh / 60.0) / 2.0,
        w * 1.8, soil * 0.95
    ))

    pinpoint = np.column_stack((
        e / 22.0, water / 32.0,
        r / 125.0, f / 125.0, h / 105.0,
        dx / 0.42, dy / 0.42, w * 20.0,
        soil * 0.48
    ))

    return tuple(np.ascontiguousarray(z) for z in
                 (geo, spatial, local, ecological, ridge, pinpoint))


class _PackedForest:
    def __init__(self, model):
        trees = [t.tree_ for t in model.estimators_]
        sizes = np.array([t.node_count for t in trees], dtype=np.int64)
        offsets = np.cumsum(sizes) - sizes
        total = int(sizes.sum())
        self.roots = offsets.astype(np.int32)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.leaf = np.empty(total, dtype=np.int32)
        self.depth = max(t.max_depth for t in trees)
        self.values = np.empty((sum(t.n_leaves for t in trees), _C),
                               dtype=np.float32)

        pos = 0
        for tree, off in zip(trees, offsets):
            off = int(off)
            sl = slice(off, off + tree.node_count)
            idx = np.flatnonzero(tree.children_left < 0)
            leaf = idx + off
            self.left[sl] = tree.children_left + off
            self.right[sl] = tree.children_right + off
            self.left[leaf] = leaf
            self.right[leaf] = leaf
            self.feature[sl] = np.maximum(tree.feature, 0)
            self.threshold[sl] = tree.threshold
            self.leaf[leaf] = np.arange(pos, pos + len(idx), dtype=np.int32)
            val = tree.value[idx, 0, :]
            self.values[pos:pos + len(idx)] = val / val.sum(axis=1, keepdims=True)
            pos += len(idx)

    def predict_proba(self, X):
        out = np.empty((len(X), _C), dtype=np.float64)
        for start in range(0, len(X), 96):
            z = X[start:start + 96]
            row = np.arange(len(z))[:, None]
            nodes = np.broadcast_to(self.roots, (len(z), len(self.roots)))
            for _ in range(self.depth):
                go = z[row, self.feature[nodes]] <= self.threshold[nodes]
                nxt = np.where(go, self.left[nodes], self.right[nodes])
                if np.array_equal(nxt, nodes):
                    break
                nodes = nxt
            out[start:start + len(z)] = self.values[self.leaf[nodes]].mean(
                axis=1, dtype=np.float64
            )
        return out


class _PackedBoost:
    def __init__(self, model):
        trees = [p for stage in model._predictors for p in stage]
        self.nc = len(model._predictors[0])
        self.bias = np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1)
        sizes = np.array([len(t.nodes) for t in trees], dtype=np.int64)
        offsets = np.cumsum(sizes) - sizes
        self.roots = offsets.astype(np.int32)
        total = int(sizes.sum())
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.value = np.empty(total, dtype=np.float64)
        self.depth = 0

        for tree, off in zip(trees, offsets):
            off = int(off)
            nodes = tree.nodes
            sl = slice(off, off + len(nodes))
            self.left[sl] = nodes["left"] + off
            self.right[sl] = nodes["right"] + off
            self.feature[sl] = nodes["feature_idx"]
            self.threshold[sl] = nodes["num_threshold"]
            self.value[sl] = nodes["value"]
            leaf = np.flatnonzero(nodes["is_leaf"]) + off
            self.left[leaf] = leaf
            self.right[leaf] = leaf
            self.feature[leaf] = 0
            self.depth = max(self.depth, int(nodes["depth"].max()))

    def predict_proba(self, X):
        scores = np.empty((len(X), self.nc), dtype=np.float64)
        chunk = max(16, min(256, 120000 // len(self.roots)))
        for start in range(0, len(X), chunk):
            z = X[start:start + chunk]
            row = np.arange(len(z))[:, None]
            nodes = np.broadcast_to(self.roots, (len(z), len(self.roots)))
            for _ in range(self.depth):
                go = z[row, self.feature[nodes]] <= self.threshold[nodes]
                nxt = np.where(go, self.left[nodes], self.right[nodes])
                if np.array_equal(nxt, nodes):
                    break
                nodes = nxt
            vals = self.value[nodes].reshape(len(z), -1, self.nc)
            scores[start:start + len(z)] = vals.sum(axis=1) + self.bias
        if self.nc == 1:
            p = 1.0 / (1.0 + np.exp(-np.clip(scores[:, 0], -50, 50)))
            return np.column_stack((1.0 - p, p))
        return _softmax(scores, 1.0)


def _kernel(d, kind):
    np.maximum(d, 0.0, out=d)
    np.sqrt(d, out=d)
    if kind == 0:
        return 0.65 * np.exp(-0.82 * d) + 0.35 * np.exp(-0.16 * d * d)
    if kind == 1:
        return (1.0 + 1.12 * d) * np.exp(-1.12 * d)
    if kind == 2:
        return 0.72 * np.exp(-0.65 * d) + 0.28 * np.exp(-0.095 * d * d)
    return (1.0 + 0.72 * d) * np.exp(-0.72 * d)


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        target = _EYE[y].copy()
        self.mean = target.mean(axis=0)
        target -= self.mean
        target = np.column_stack((target, np.ones(len(y))))
        penalty = (0.055, 0.105, 0.045, 0.075)[self.kind]

        if torch.cuda.is_available():
            z = torch.as_tensor(self.X, device="cuda", dtype=torch.float64)
            norm = (z * z).sum(dim=1)
            K = torch.mm(z, z.T)
            K.mul_(-2.0).add_(norm[:, None]).add_(norm[None, :])
            K.clamp_min_(0.0).sqrt_()

            if self.kind in (0, 2):
                a, b, c = ((0.82, 0.16, 0.65) if self.kind == 0
                           else (0.65, 0.095, 0.72))
                other = K.square().mul_(-b).exp_().mul_(1.0 - c)
                K.mul_(-a).exp_().mul_(c).add_(other)
            else:
                a = 1.12 if self.kind == 1 else 0.72
                K.mul_(a)
                other = K.clone().neg_().exp_()
                K.add_(1.0).mul_(other)
            del other

            K.diagonal().fill_(1.0 + penalty)
            rhs = torch.as_tensor(target, device="cuda", dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            del K
            coef = torch.cholesky_solve(rhs, L)
            self.coef = np.ascontiguousarray(coef.cpu().numpy())
            del z, norm, L, rhs, coef
        else:
            from scipy.linalg import cho_factor, cho_solve
            K = _kernel(cdist(self.X, self.X, "sqeuclidean"), self.kind)
            K.flat[::len(K) + 1] += penalty
            factor = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
            self.coef = cho_solve(factor, target, check_finite=False)
        return self

    def predict(self, X):
        out = np.empty((len(X), _C + 1), dtype=np.float64)
        for start in range(0, len(X), 160):
            z = X[start:start + 160]
            d = cdist(z, self.X, "sqeuclidean")
            k = _kernel(d, self.kind)
            out[start:start + len(z)] = np.einsum(
                "ij,jk->ik", k, self.coef, optimize=False
            )
        out[:, :_C] += self.mean
        return out


_FORESTS = (
    (0, "extra", "gini", 0.24, False),
    (1, "extra", "entropy", 0.22, False),
    (2, "extra", "gini", 0.38, False),
    (3, "extra", "entropy", 0.32, False),
    (1, "random", "gini", 0.20, True),
    (0, "random", "entropy", 0.32, True),
    (3, "random", "gini", 0.30, True),
)

_KERNEL_METRICS = (4, 1, 2, 5)
_NEIGHBOR_METRICS = (0, 1, 2, 3, 5)
_NF = len(_FORESTS)
_NB = 2
_NK = len(_KERNEL_METRICS)
_NBASE = _NF + _NB + _NK


def _fit_forest(spec, X, y, seed, final):
    _, family, criterion, mf, bootstrap = spec
    extra = family == "extra"
    cls = ExtraTreesClassifier if extra else RandomForestClassifier
    ntrees = (780 if extra else 550) if final else (300 if extra else 220)
    model = cls(
        n_estimators=ntrees,
        criterion=criterion,
        max_features=mf,
        bootstrap=bootstrap,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=1,
    )
    return model.fit(X, y)


def _fit_boost(X, y, seed, kind):
    if kind == 0:
        model = HistGradientBoostingClassifier(
            learning_rate=0.085, max_iter=265,
            max_leaf_nodes=31, min_samples_leaf=12,
            l2_regularization=0.45, max_features=0.78,
            early_stopping=False, categorical_features=None,
            random_state=seed,
        )
    else:
        model = HistGradientBoostingClassifier(
            learning_rate=0.072, max_iter=270,
            max_leaf_nodes=51, min_samples_leaf=9,
            l2_regularization=0.85, max_features=0.68,
            early_stopping=False, categorical_features=None,
            random_state=seed,
        )
    return model.fit(X, y)


class _Raster:
    def fit(self, X):
        values = np.concatenate((X[:, 3], X[:, 5], X[:, 9])).astype(np.int32)
        self.limit = max(8000, int(values.max()) + 500)
        axis = np.arange(self.limit // 30 + 3, dtype=np.int32)
        u, v = np.triu_indices(len(axis))
        radius = 30.0 * np.hypot(u, v)
        valid = radius <= self.limit + 1
        u, v, radius = u[valid], v[valid], radius[valid]

        rounded = np.rint(radius).astype(np.int32)
        floored = np.floor(radius).astype(np.int32)
        use_floor = np.isin(values, floored).sum() > np.isin(values, rounded).sum()
        origin = floored if use_floor else rounded
        valid = origin <= self.limit
        u, v, origin = u[valid], v[valid], origin[valid]

        shifts = [(i, j) for i in range(1, 11) for j in range(i + 1)
                  if (i, j) != (10, 10)]
        shifts.sort(key=lambda z: z[0] ** 2 + z[1] ** 2)
        self.shift = np.asarray(shifts, dtype=np.float64) * 30.0
        self.radius = np.hypot(self.shift[:, 0], self.shift[:, 1])
        self.width = 430
        self.table = np.zeros((self.limit + 1, 2 * self.width + 1), dtype=np.uint64)

        for k, (i, j) in enumerate(shifts):
            bit = np.uint64(1 << k)
            variants = set()
            for x, y in ((i, j), (j, i)):
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        variants.add((sx * x, sy * y))
            for x, y in variants:
                rr = 30.0 * np.hypot(u + x, v + y)
                dest = (np.floor(rr) if use_floor else np.rint(rr)).astype(np.int32)
                delta = dest - origin
                ok = np.abs(delta) <= self.width
                np.bitwise_or.at(
                    self.table,
                    (origin[ok], delta[ok] + self.width),
                    bit
                )

        self.allowed = np.zeros(self.width + 2, dtype=np.uint64)
        for i in range(len(self.allowed)):
            mask = 0
            for k, radius in enumerate(self.radius):
                if radius + 1.1 >= i:
                    mask |= 1 << k
            self.allowed[i] = np.uint64(mask)
        return self

    def _lookup(self, a, b):
        a = a.astype(np.int32)
        b = b.astype(np.int32)
        d = b - a
        ok = (a >= 0) & (a <= self.limit) & (np.abs(d) <= self.width)
        return np.where(
            ok,
            self.table[np.clip(a, 0, self.limit),
                       np.clip(d, -self.width, self.width) + self.width],
            np.uint64(0)
        )

    def _first(self, mask):
        low = mask & (~mask + np.uint64(1))
        index = np.frexp(low.astype(np.float64))[1] - 1
        return np.where(mask != 0, self.radius[np.maximum(index, 0)], 500.0), index

    def features(self, q, b):
        road = self._lookup(q[:, 3], b[:, 3])
        fire = self._lookup(q[:, 4], b[:, 4])
        hydro = self._lookup(q[:, 1], b[:, 1])
        lower = np.maximum.reduce((
            np.abs(q[:, 3] - b[:, 3]),
            np.abs(q[:, 4] - b[:, 4]),
            np.abs(q[:, 1] - b[:, 1])
        )).astype(np.int32)
        allowed = self.allowed[np.minimum(lower, self.width + 1)]
        both = road & fire & allowed
        triple = both & hydro
        rh = road & hydro & allowed
        fh = fire & hydro & allowed
        d, index = self._first(both)
        d3, _ = self._first(triple)
        dr, _ = self._first(rh)
        df, _ = self._first(fh)

        ij = self.shift[np.maximum(index, 0)]
        gx = 0.5 * (q[:, 11] + b[:, 11])
        gy = 0.5 * (q[:, 12] + b[:, 12])
        dz = np.abs(q[:, 0] - b[:, 0])
        err = np.full(len(q), 1000.0, dtype=np.float64)
        for i, j in ((0, 1), (1, 0)):
            x = gx * ij[:, i]
            y = gy * ij[:, j]
            err = np.minimum(err, np.abs(dz - np.abs(x + y)))
            err = np.minimum(err, np.abs(dz - np.abs(x - y)))
        err = np.where(both != 0, err, 150.0)
        return (
            d, d3, dr, df, err,
            d - np.minimum(lower, 500),
            err / (4.0 + 0.05 * d),
            (both != 0).astype(np.float64),
            (triple != 0).astype(np.float64)
        )


def _knn_summary(d, y, classes, k=40):
    rows = np.arange(len(d))[:, None]
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    ds = d[rows, idx]
    order = np.lexsort((idx, ds), axis=1)
    idx = idx[rows, order]
    ds = np.sqrt(ds[rows, order] + 1e-12)
    labels = _EYE[y[idx]]
    scale = np.maximum(ds[:, 7:8], 1e-6)

    def vote(w):
        return np.einsum("ij,ijk->ik", w, labels[:, :w.shape[1]],
                         optimize=False) / w.sum(axis=1, keepdims=True)

    w1 = 1.0 / (ds + 0.10 * scale + 1e-6) ** 2
    w2 = np.exp(-1.35 * ds / scale)
    w3 = 1.0 / (ds[:, :5] + 0.15 * scale + 1e-6)
    w4 = 1.0 / (ds[:, :12] + 0.08 * scale + 1e-6) ** 3

    out = np.empty((len(d), _C, 12), dtype=np.float32)
    out[:, :, 0] = labels[:, 0]
    out[:, :, 1] = vote(w3)
    out[:, :, 2] = vote(w1)
    out[:, :, 3] = vote(w2)
    out[:, :, 4] = labels[:, :16].mean(axis=1)
    out[:, :, 8] = vote(w4)
    out[:, :, 9] = labels.mean(axis=1)

    for c, ids in enumerate(classes):
        dc = d[:, ids]
        small = np.partition(dc, 7, axis=1)[:, :8]
        small.sort(axis=1)
        small = np.sqrt(small + 1e-12)
        near = small[:, 0]
        third = small[:, 2]
        out[:, c, 5] = np.log1p(near)
        out[:, c, 6] = np.log(
            (near + 0.1 * scale[:, 0] + 1e-6) /
            (ds[:, 0] + 0.1 * scale[:, 0] + 1e-6)
        )
        out[:, c, 7] = np.log((third + 1e-6) / (scale[:, 0] + 1e-6))
        out[:, c, 10] = np.log1p(small[:, 7])
        out[:, c, 11] = np.log(
            (small[:, 1] + 1e-5) / (near + 1e-5)
        )

    density = np.column_stack((
        ds[:, 0], ds[:, 2], ds[:, 7], ds[:, 15], ds[:, -1],
        ds[:, 0] / scale[:, 0],
        ds[:, 2] / (ds[:, 15] + 1e-6)
    ))
    return out, density, idx, ds


def _pair_design(q, b, distances, scales, rank, density, labels, raster):
    diff = q - b
    ad = np.abs(diff)
    de = diff[:, 0]
    dh = diff[:, 1]
    dv = diff[:, 2]
    dr = diff[:, 3]
    df = diff[:, 4]
    dw = diff[:, 6]
    same_soil = q[:, 8] == b[:, 8]
    same_wild = q[:, 7] == b[:, 7]

    spatial = np.hypot(dr, df)
    lower = np.maximum.reduce([np.abs(dr), np.abs(df), np.abs(dh)])
    tilt = np.hypot(diff[:, 9], diff[:, 10])
    direction = q[:, 16] * b[:, 16] + q[:, 17] * b[:, 17]
    slope = 0.5 * (q[:, 5] + b[:, 5])
    gradient = np.tan(np.deg2rad(slope))

    parts = [
        labels, rank, same_soil, same_wild,
        q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4], q[:, 5],
        q[:, 7], q[:, 8], b[:, 8],
        de, dh, dv, dr, df, dw,
        ad[:, 0], ad[:, 1], ad[:, 2], ad[:, 3], ad[:, 4],
        ad[:, 5], ad[:, 6], ad[:, 9], ad[:, 10],
        ad[:, 13], ad[:, 14], ad[:, 15], ad[:, 18],
        spatial, lower, tilt, direction, slope,
        np.abs(dr + df), np.abs(dr - df),
        np.abs(dh + dr), np.abs(dh - dr),
        np.abs(dh + df), np.abs(dh - df),
        np.abs(de) / (30.0 + lower),
        np.abs(dw) / (30.0 + lower),
        np.abs(de) - gradient * lower,
        np.abs(de) / (5.0 + gradient * lower),
        np.abs(de - 0.5 * dv),
        np.abs(de + 0.5 * dv),
        np.abs(de) + 0.15 * lower,
        (dw == 0), (de == 0), (dr == 0), (df == 0), (dh == 0),
        np.minimum(q[:, 1], b[:, 1]),
        np.maximum(q[:, 1], b[:, 1]),
    ]
    for j in range(distances.shape[1]):
        parts.append(distances[:, j])
        parts.append(distances[:, j] / (scales[:, j] + 1e-6))
        parts.append(scales[:, j])
    parts.extend((density[:, 0], density[:, 1], density[:, 2]))
    parts.extend(raster.features(q, b))
    return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


def _pair_summary(prob, labels, distances, raster_d):
    lab = _EYE[labels]
    weights = np.maximum(prob, 1e-5)
    out = np.empty((len(prob), _C, 13), dtype=np.float32)

    def vote(w):
        return np.einsum("ij,ijk->ik", w, lab, optimize=False) / (
            w.sum(axis=1, keepdims=True) + 1e-12
        )

    out[:, :, 0] = vote(weights)
    out[:, :, 1] = vote(weights ** 3)
    out[:, :, 2] = vote(weights ** 6)
    out[:, :, 3] = vote(weights / (distances + 0.15))
    out[:, :, 4] = vote(weights ** 2 / (distances + 0.12) ** 2)
    out[:, :, 5] = vote(weights * np.exp(-raster_d / 140.0))
    out[:, :, 6] = lab[np.arange(len(prob)), np.argmax(prob, axis=1)]

    for c in range(_C):
        mask = labels == c
        p = np.where(mask, prob, 0.0)
        top = np.partition(p, -3, axis=1)[:, -3:]
        top.sort(axis=1)
        cnt = mask.sum(axis=1)
        out[:, c, 7] = top[:, 2]
        out[:, c, 8] = top[:, 1]
        out[:, c, 9] = top.mean(axis=1)
        out[:, c, 10] = p.sum(axis=1) / np.maximum(cnt, 1)
        out[:, c, 11] = cnt
        out[:, c, 12] = np.min(np.where(mask, raster_d, 550.0), axis=1)
    return out


class _Neighborhood:
    def __init__(self, raster):
        self.raster = raster
        self.k = 32

    def _blocks(self, metrics, context, train_mode, summaries):
        for start in range(0, len(context), 192):
            stop = min(start + 192, len(context))
            size = stop - start
            rows = np.arange(size)[:, None]
            mats = []
            knn = []
            densities = []
            best = None
            factors = (1.55, 1.0, 1.08, 1.18, 0.94)

            for j, metric_id in enumerate(_NEIGHBOR_METRICS):
                d = cdist(metrics[metric_id][start:stop],
                          self.metrics[metric_id], "sqeuclidean")
                if train_mode:
                    d[np.arange(size), np.arange(start, stop)] = np.inf

                if summaries:
                    summary, density, _, _ = _knn_summary(
                        d, self.y, self.classes
                    )
                    knn.append(summary)
                else:
                    small = np.partition(d, 39, axis=1)[:, :40]
                    small.sort(axis=1)
                    small = np.sqrt(small + 1e-12)
                    density = small[:, [0, 2, 7, 15, 39]]

                densities.append(density)
                scaled = d * (factors[j] ** 2)
                if best is None:
                    best = scaled
                else:
                    np.minimum(best, scaled, out=best)
                mats.append(d)

            idx = np.argpartition(best, self.k - 1, axis=1)[:, :self.k]
            selected = best[rows, idx]
            order = np.lexsort((idx, selected), axis=1)
            idx = idx[rows, order]
            selected = np.sqrt(selected[rows, order] + 1e-12)

            distances = np.stack(
                [np.sqrt(d[rows, idx] + 1e-12) for d in mats], axis=2
            )
            del mats, best
            scales = np.stack([d[:, 2] for d in densities], axis=1)
            q = np.repeat(context[start:stop], self.k, axis=0).astype(np.float64)
            b = self.context[idx.reshape(-1)].astype(np.float64)
            labels = self.y[idx]
            rank = np.tile(np.arange(self.k), size)
            compact_density = np.column_stack((
                densities[0][:, 0], densities[1][:, 1], densities[4][:, 3]
            ))

            design = _pair_design(
                q, b, distances.reshape(-1, len(_NEIGHBOR_METRICS)),
                np.repeat(scales, self.k, axis=0),
                rank, np.repeat(compact_density, self.k, axis=0),
                labels.reshape(-1), self.raster
            )
            raster_d = design[:, -9].reshape(size, self.k)
            if summaries:
                knn = np.concatenate(knn, axis=2)
                density = np.column_stack(densities).astype(np.float32)
            else:
                knn, density = None, None
            yield start, stop, design, labels, selected, raster_d, knn, density

    def fit(self, metrics, context, y, seed):
        self.metrics = metrics
        self.context = context
        self.y = y.copy()
        self.classes = [np.flatnonzero(y == c) for c in range(_C)]
        data = None
        targets = np.empty(len(y) * self.k, dtype=np.uint8)

        for start, stop, design, labels, _, _, _, _ in self._blocks(
                metrics, context, True, False):
            if data is None:
                data = np.empty((len(y) * self.k, design.shape[1]), dtype=np.float32)
            sl = slice(start * self.k, stop * self.k)
            data[sl] = design
            targets[sl] = (labels == y[start:stop, None]).reshape(-1)

        model = HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=145,
            max_leaf_nodes=19, min_samples_leaf=150,
            l2_regularization=5.0, max_features=0.72,
            max_bins=192, early_stopping=False,
            categorical_features=None, random_state=seed,
        )
        model.fit(data, targets)
        self.model = _PackedBoost(model)
        del model, data, targets
        return self

    def predict(self, metrics, context):
        neighbors = np.empty((len(context), _C, 60), dtype=np.float32)
        pairs = np.empty((len(context), _C, 13), dtype=np.float32)
        density = np.empty((len(context), 35), dtype=np.float32)

        for start, stop, design, labels, selected, raster_d, knn, dens in self._blocks(
                metrics, context, False, True):
            p = self.model.predict_proba(design)[:, 1].reshape(stop - start, self.k)
            neighbors[start:stop] = knn
            pairs[start:stop] = _pair_summary(p, labels, selected, raster_d)
            density[start:stop] = dens
        return neighbors, pairs, density


def _groups(base):
    return (
        base[:, :, :4].mean(axis=2),
        base[:, :, 4:7].mean(axis=2),
        base[:, :, 7:9].mean(axis=2),
        base[:, :, 9:13].mean(axis=2)
    )


def _reference(base):
    extra, random, boost, ridge = _groups(base)
    return _normalize(
        0.41 * _power(extra, 1.45) +
        0.25 * _power(random, 1.45) +
        0.26 * _power(boost, 0.72) +
        0.08 * ridge
    )


def _blend_inputs(base, neighbors, pairs):
    extra, random, boost, ridge = _groups(base)
    parts = []
    for i in range(_NF):
        parts.append(_power(base[:, :, i], 1.5))
    for i in range(_NF, _NF + _NB):
        parts.append(_power(base[:, :, i], 0.70))
    for i in range(_NF + _NB, _NBASE):
        parts.append(base[:, :, i])
    parts.extend((
        _power(extra, 2.0), _power(random, 2.0),
        _power(boost, 0.48), _power(boost, 1.0),
        _reference(base), _power(ridge, 1.3)
    ))
    for j in range(len(_NEIGHBOR_METRICS)):
        parts.append(_power(neighbors[:, :, j * 12 + 2], 1.15))
    for j in (0, 1, 2, 3, 4):
        parts.append(_power(pairs[:, :, j], 1.15))
    return np.stack(parts, axis=2)


def _fit_weights(inputs, y, penalty, prior):
    A = inputs.reshape(-1, inputs.shape[2]).astype(np.float64)
    b = _EYE[y].reshape(-1)
    k = A.shape[1]
    gram = A.T @ A
    rhs = A.T @ b
    gram.flat[::k + 1] += penalty
    rhs += penalty * prior
    active = list(range(k))
    weights = np.zeros(k, dtype=np.float64)

    while active:
        G = gram[np.ix_(active, active)]
        h = rhs[active]
        ones = np.ones(len(active))
        u = np.linalg.solve(G, h)
        v = np.linalg.solve(G, ones)
        sol = u + v * ((1.0 - u.sum()) / v.sum())
        if sol.min() >= -1e-10:
            weights[active] = np.maximum(sol, 0.0)
            break
        active.pop(int(np.argmin(sol)))
    return weights / weights.sum()


def _fit_blend(inputs, y):
    prior = np.zeros(inputs.shape[2], dtype=np.float64)
    prior[:4] = 0.085
    prior[4:7] = 0.065
    prior[7:9] = 0.115
    prior[9:13] = 0.02
    prior[17] = 0.115
    prior[-4] = 0.04
    return _fit_weights(inputs, y, 13.0, prior)


def _apply(inputs, weights):
    return np.einsum("ijk,k->ij", inputs, weights, optimize=False)


def _meta_features(base, neighbors, pairs, context, density, raw):
    count = len(base)
    ref = _reference(base)
    order = np.argsort(-ref, axis=1, kind="stable")
    top = order[:, 0]
    second = order[:, 1]
    cls = np.arange(_C)[None, :]
    rival = np.where(cls == top[:, None], second[:, None], top[:, None])
    features = []

    def add(z):
        features.append(np.asarray(z, dtype=np.float32))

    def global_feature(z):
        add(np.broadcast_to(z[:, None], (count, _C)))

    def relative(p, ratio=False):
        other = np.take_along_axis(p, rival, axis=1)
        add(p)
        add(p - other)
        if ratio:
            add(np.log((p + 0.002) / (other + 0.002)))

    relative(ref, True)
    add(np.take_along_axis(ref, rival, axis=1))
    add(np.argsort(order, axis=1))
    add(np.broadcast_to(cls, (count, _C)))
    add(rival)

    for p in _groups(base):
        relative(p, True)
        add(np.take_along_axis(p, rival, axis=1))

    for i in range(base.shape[2]):
        relative(base[:, :, i])

    for i in range(raw.shape[2]):
        relative(raw[:, :_C, i])
        global_feature(raw[:, _C, i])

    add(base[:, :, :7].std(axis=2))
    add(base[:, :, 7:9].min(axis=2))
    add(base[:, :, 7:9].max(axis=2))
    add(base[:, :, :7].min(axis=2))
    add(base[:, :, :7].max(axis=2))
    add((np.argmax(base, axis=1)[:, None, :] == cls[:, :, None]).mean(axis=2))

    for j in range(len(_NEIGHBOR_METRICS)):
        offset = 12 * j
        for k in range(12):
            p = neighbors[:, :, offset + k]
            add(p)
            if k in (1, 2, 3, 5, 6, 7, 8, 10):
                add(p - np.take_along_axis(p, rival, axis=1))

    local_votes = neighbors[:, :, 2::12]
    relative(local_votes.mean(axis=2))
    add(local_votes.std(axis=2))
    add(local_votes.max(axis=2))
    add(local_votes.min(axis=2))

    for j in range(pairs.shape[2]):
        relative(pairs[:, :, j], j in (0, 1, 4, 7))

    add(pairs[:, :, 7] - pairs[:, :, 8])
    add(pairs[:, :, 7] - ref)
    add(pairs[:, :, 1] - local_votes.mean(axis=2))

    for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18):
        global_feature(context[:, i])

    for i in range(density.shape[1]):
        global_feature(density[:, i])

    global_feature(ref.max(axis=1))
    global_feature(-(ref * np.log(ref + 1e-12)).sum(axis=1))
    global_feature(pairs[:, :, 7].max(axis=1))

    return np.ascontiguousarray(
        np.stack(features, axis=2).reshape(count * _C, -1), dtype=np.float32
    )


def _meta_model(seed, variant):
    if variant == 0:
        return HistGradientBoostingClassifier(
            max_iter=155, learning_rate=0.060,
            max_leaf_nodes=9, min_samples_leaf=70,
            l2_regularization=4.0, max_features=0.64,
            max_bins=192, early_stopping=False,
            categorical_features=None, random_state=seed
        )
    return HistGradientBoostingClassifier(
        max_iter=125, learning_rate=0.067,
        max_leaf_nodes=15, min_samples_leaf=95,
        l2_regularization=6.0, max_features=0.48,
        max_bins=192, early_stopping=False,
        categorical_features=None, random_state=seed
    )


def _meta_prob(model, X):
    p = model.predict_proba(X)[:, 1].reshape(-1, _C)
    return _normalize(p)


def _duel_features(base, neighbors, pairs, context, density, raw):
    ref = _reference(base)
    order = np.argsort(-ref, axis=1, kind="stable")
    top = order[:, :2]
    rows = np.arange(len(base))[:, None]
    parts = []

    def pair(p, ratio=False):
        a = p[rows, top]
        b = a[:, ::-1]
        parts.extend((a, a - b))
        if ratio:
            parts.append(np.log((a + 0.002) / (b + 0.002)))

    def common(p):
        parts.append(np.broadcast_to(p[:, None], (len(base), 2)))

    parts.append(top)
    parts.append(top[:, ::-1])
    pair(ref, True)
    common(ref[np.arange(len(base)), order[:, 2]])
    for p in _groups(base):
        pair(p, True)
    for j in range(base.shape[2]):
        pair(base[:, :, j])
    for j in range(raw.shape[2]):
        pair(raw[:, :_C, j])
        common(raw[:, _C, j])

    for j in range(len(_NEIGHBOR_METRICS)):
        for k in (1, 2, 5, 6, 7, 8, 10):
            pair(neighbors[:, :, 12 * j + k])
        for k in (0, 2, 4, 5):
            common(density[:, 7 * j + k])

    for k in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12):
        pair(pairs[:, :, k])

    for j in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18):
        common(context[:, j])

    return np.ascontiguousarray(
        np.stack(parts, axis=2).reshape(2 * len(base), -1),
        dtype=np.float32
    ), top


def _duel_model(seed, variant):
    return HistGradientBoostingClassifier(
        max_iter=125 if variant == 0 else 105,
        learning_rate=0.055 if variant == 0 else 0.065,
        max_leaf_nodes=7 if variant == 0 else 11,
        min_samples_leaf=80 if variant == 0 else 110,
        l2_regularization=7.0,
        max_features=0.52 if variant == 0 else 0.40,
        max_bins=160,
        early_stopping=False,
        categorical_features=None,
        random_state=seed
    )


def _duel_prob(model, X, top, anchor):
    p = model.predict_proba(X)[:, 1].reshape(-1, 2)
    p = 0.5 * (p + 1.0 - p[:, ::-1])
    result = anchor.copy()
    rows = np.arange(len(top))[:, None]
    mass = result[rows, top].sum(axis=1, keepdims=True)
    result[rows, top] = p * mass
    return result


def _row_indices(ids, width):
    return (ids[:, None] * width + np.arange(width)).reshape(-1)


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        seed = int(seed)
        n = len(X)

        self.forests = []
        self.boosters = []
        self.kernels = []
        self.meta_models = []
        self.duel_models = []

        features = _features(X)
        metrics = _metrics(X)
        context = features[5]
        raster = _Raster().fit(X)

        oof = np.empty((n, _C, _NBASE), dtype=np.float64)
        raw = np.empty((n, _C + 1, _NK), dtype=np.float64)
        neighbors = np.empty((n, _C, 60), dtype=np.float32)
        pairs = np.empty((n, _C, 13), dtype=np.float32)
        density = np.empty((n, 35), dtype=np.float32)

        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        for fold, (tr, va) in enumerate(folds.split(X, y)):
            fold_seed = seed + 1009 * (fold + 1)
            yt = y[tr]

            for i, spec in enumerate(_FORESTS):
                z = features[spec[0]]
                model = _fit_forest(spec, z[tr], yt, fold_seed + 37 * i, False)
                oof[va, :, i] = model.predict_proba(z[va])
                del model

            for kind, feature_id in enumerate((1, 4)):
                z = features[feature_id]
                model = _fit_boost(z[tr], yt, fold_seed + 303 + kind, kind)
                oof[va, :, _NF + kind] = model.predict_proba(z[va])
                del model

            for kind, metric_id in enumerate(_KERNEL_METRICS):
                z = metrics[metric_id]
                model = _KernelRidge(kind).fit(z[tr], yt)
                pred = model.predict(z[va])
                raw[va, :, kind] = pred
                oof[va, :, _NF + _NB + kind] = _softmax(
                    pred[:, :_C], (5.2, 5.2, 5.0, 5.0)[kind]
                )
                del model

            mt = tuple(z[tr] for z in metrics)
            mv = tuple(z[va] for z in metrics)
            neighborhood = _Neighborhood(raster).fit(
                mt, context[tr], yt, fold_seed + 601
            )
            neighbors[va], pairs[va], density[va] = neighborhood.predict(
                mv, context[va]
            )
            del neighborhood, mt, mv

        blend_x = _blend_inputs(oof, neighbors, pairs)
        self.blend_weights = _fit_blend(blend_x, y)
        meta_x = _meta_features(oof, neighbors, pairs, context, density, raw)
        meta_y = (_EYE[y].reshape(-1)).astype(np.int64)

        duel_x, top = _duel_features(
            oof, neighbors, pairs, context, density, raw
        )
        duel_y = (top == y[:, None]).astype(np.int64).reshape(-1)
        eligible = np.any(top == y[:, None], axis=1)

        validation = np.zeros((n, _C, 5), dtype=np.float64)
        meta_folds = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=seed + 4127
        )

        for fold, (tr, va) in enumerate(meta_folds.split(X, y)):
            rows_tr = _row_indices(tr, _C)
            rows_va = _row_indices(va, _C)
            duel_tr = _row_indices(tr[eligible[tr]], 2)
            duel_va = _row_indices(va, 2)
            weights = _fit_blend(blend_x[tr], y[tr])
            blend = _apply(blend_x[va], weights)
            validation[va, :, 0] = blend

            for variant in range(2):
                model = _meta_model(seed + 7001 + fold * 31 + variant, variant)
                model.fit(meta_x[rows_tr], meta_y[rows_tr])
                validation[va, :, 1 + variant] = _meta_prob(
                    model, meta_x[rows_va]
                )
                del model

            anchor = (
                0.35 * blend +
                0.325 * validation[va, :, 1] +
                0.325 * validation[va, :, 2]
            )
            for variant in range(2):
                model = _duel_model(seed + 8101 + fold * 31 + variant, variant)
                model.fit(duel_x[duel_tr], duel_y[duel_tr])
                validation[va, :, 3 + variant] = _duel_prob(
                    model, duel_x[duel_va], top[va], anchor
                )
                del model

        prior = np.array([0.30, 0.22, 0.22, 0.13, 0.13])
        self.final_weights = _fit_weights(validation, y, 20.0, prior)
        self.final_weights = 0.85 * self.final_weights + 0.15 * prior

        duel_rows = _row_indices(np.flatnonzero(eligible), 2)
        for variant in range(2):
            meta_group = []
            duel_group = []
            for rep in range(3):
                model = _meta_model(seed + 12001 + 101 * rep + variant, variant)
                model.fit(meta_x, meta_y)
                meta_group.append(_PackedBoost(model))
                del model

                model = _duel_model(seed + 14001 + 101 * rep + variant, variant)
                model.fit(duel_x[duel_rows], duel_y[duel_rows])
                duel_group.append(_PackedBoost(model))
                del model

            self.meta_models.append(meta_group)
            self.duel_models.append(duel_group)

        del meta_x, meta_y, duel_x, duel_y, blend_x, validation
        del oof, raw, neighbors, pairs, density

        for i, spec in enumerate(_FORESTS):
            z = features[spec[0]]
            model = _fit_forest(spec, z, y, seed + 20011 + 97 * i, True)
            self.forests.append(_PackedForest(model))
            del model

        for kind, feature_id in enumerate((1, 4)):
            model = _fit_boost(features[feature_id], y, seed + 30011 + kind, kind)
            self.boosters.append(_PackedBoost(model))
            del model

        for kind, metric_id in enumerate(_KERNEL_METRICS):
            self.kernels.append(_KernelRidge(kind).fit(metrics[metric_id], y))

        self.neighborhood = _Neighborhood(raster).fit(
            metrics, context, y, seed + 40011
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _predict_block(self, X):
        features = _features(X)
        metrics = _metrics(X)
        context = features[5]
        n = len(X)
        base = np.empty((n, _C, _NBASE), dtype=np.float64)
        raw = np.empty((n, _C + 1, _NK), dtype=np.float64)

        for i, (model, spec) in enumerate(zip(self.forests, _FORESTS)):
            base[:, :, i] = model.predict_proba(features[spec[0]])

        for kind, feature_id in enumerate((1, 4)):
            base[:, :, _NF + kind] = self.boosters[kind].predict_proba(
                features[feature_id]
            )

        for kind, metric_id in enumerate(_KERNEL_METRICS):
            pred = self.kernels[kind].predict(metrics[metric_id])
            raw[:, :, kind] = pred
            base[:, :, _NF + _NB + kind] = _softmax(
                pred[:, :_C], (5.2, 5.2, 5.0, 5.0)[kind]
            )

        neighbors, pairs, density = self.neighborhood.predict(metrics, context)
        blend = _apply(_blend_inputs(base, neighbors, pairs), self.blend_weights)
        meta_x = _meta_features(base, neighbors, pairs, context, density, raw)
        duel_x, top = _duel_features(base, neighbors, pairs, context, density, raw)

        components = np.zeros((n, _C, 5), dtype=np.float64)
        components[:, :, 0] = blend

        for variant, group in enumerate(self.meta_models):
            for model in group:
                components[:, :, 1 + variant] += _meta_prob(model, meta_x)
            components[:, :, 1 + variant] /= len(group)

        anchor = (
            0.35 * blend +
            0.325 * components[:, :, 1] +
            0.325 * components[:, :, 2]
        )

        for variant, group in enumerate(self.duel_models):
            for model in group:
                components[:, :, 3 + variant] += _duel_prob(
                    model, duel_x, top, anchor
                )
            components[:, :, 3 + variant] /= len(group)

        scores = _apply(components, self.final_weights)
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 384):
            result[start:start + 384] = self._predict_block(X[start:start + 384])
        return result
