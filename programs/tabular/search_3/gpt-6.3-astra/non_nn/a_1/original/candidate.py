import math
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


_C = 7
_EYE = np.eye(_C, dtype=np.float64)


def _normalize(x):
    x = np.maximum(x, 1e-12)
    return x / x.sum(axis=1, keepdims=True)


def _power(x, p):
    return _normalize(np.maximum(x, 1e-10) ** p)


def _softmax(x):
    return _normalize(np.exp(x - x.max(axis=1, keepdims=True)))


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
    tx = sn * np.tan(sr)
    ty = cs * np.tan(sr)
    water = e - v
    dh = np.hypot(h, v)
    grad = v / (h + 30.0)
    angle = np.arctan2(v, h + 1.0)
    shade = (m + n + t) / 3.0
    contrast = m - t
    span = np.maximum(np.maximum(m, n), t) - np.minimum(np.minimum(m, n), t)
    rf = np.hypot(r, f)
    low = np.minimum(r, f)
    high = np.maximum(r, f)

    compact = np.column_stack((
        X[:, :10], water, dh, np.abs(v), grad,
        r + f, r - f, np.abs(r - f), h + r, h + f,
        sn, cs, dx, dy, shade, contrast, wild, soil, X[:, 10:]
    ))

    eng = np.column_stack((
        water, dh, np.abs(v), grad, angle,
        e + v, e - 0.5 * v,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        water - 0.05 * h, water + 0.05 * h,
        r + f, r - f, np.abs(r - f),
        r + h, r - h, np.abs(r - h),
        f + h, f - h, np.abs(f - h),
        r + f + h, r + f - h, r - f + h, f - r + h,
        low, high, np.minimum(low, h),
        rf, np.hypot(r, h), np.hypot(f, h),
        r / (f + 100.0), h / (r + 100.0), h / (f + 100.0),
        np.log1p(h), np.log1p(r), np.log1p(f),
        sn, cs, dx, dy, np.cos(sr), tx, ty,
        (a + 180.0) % 360.0, (a + 90.0) % 360.0,
        np.abs(a - 180.0), s * sn, s * cs,
        shade, contrast, span, m + t, n - m, n - t,
        2.0 * n - m - t, m / (n + 1.0), t / (n + 1.0),
        s * h, s * v, v - h * np.tan(sr), v + h * np.tan(sr),
        e - 0.025 * (r + f), e + 0.025 * (r + f),
        e - 0.04 * (r - f), e + 0.04 * (r - f),
        water - 0.04 * r, water + 0.04 * r,
        water - 0.04 * f, water + 0.04 * f,
        r + 2.0 * f, r - 2.0 * f, 2.0 * r + f, 2.0 * r - f
    ))

    extended = np.column_stack((X[:, :10], eng, wild, soil, X[:, 10:]))
    terrain = np.column_stack((
        e, h, v, r, f, water, dh, grad, s, a, m, n, t,
        dx, dy, sn, cs, r + f, r - f, r + h, f + h,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        contrast, shade, wild, soil
    ))
    categorical = np.column_stack((X[:, :10], eng, wild, soil))
    geographic = np.column_stack((
        e, water, r, f, h, v, r + f, r - f,
        r + h, r - h, f + h, f - h,
        r + 2.0 * f, r - 2.0 * f, 2.0 * r + f, 2.0 * r - f,
        e + 0.08 * h, e - 0.08 * h,
        e + 0.035 * r, e - 0.035 * r,
        e + 0.035 * f, e - 0.035 * f,
        dx, dy, s, shade, wild, soil, X[:, 10:]
    ))
    context = np.column_stack((
        e, h, v, r, f, s, water, wild, soil, dx, dy, grad, shade
    ))
    pair = np.column_stack((
        e, h, v, r, f, s, water, wild, soil, dx, dy,
        tx, ty, m, n, t, grad
    ))
    return tuple(
        np.ascontiguousarray(np.round(z, 7), dtype=np.float32)
        for z in (compact, extended, terrain, categorical, geographic,
                  context, pair)
    )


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
        e / 34, water / 55, h / 145, r / 210, f / 210,
        v / 75, w * 15
    ))
    spatial = np.column_stack((
        e / 45, water / 85, h / 180, r / 260, f / 260,
        dx / 0.30, dy / 0.30, s / 22, w * 12, soil * 1.55
    ))
    local = np.column_stack((
        e / 68, water / 100, h / 240, v / 68, r / 420, f / 420,
        dx / 0.17, dy / 0.17, m / 75, n / 70, t / 95,
        w * 8, soil * 1.25
    ))
    ecological = np.column_stack((
        e / 80, water / 130, np.log1p(h / 60) / 1.6,
        v / 55, r / 780, f / 780, dx / 0.21, dy / 0.21,
        s / 20, w * 5, soil * 2
    ))
    ridge = np.column_stack((
        e / 155, water / 240, h / 370, v / 85,
        r / 1050, f / 1050, dx / 0.31, dy / 0.31, s / 25,
        m / 100, n / 100, t / 130, np.log1p(dh / 60) / 2,
        w * 1.8, soil * 0.95
    ))
    fine = np.column_stack((
        e / 36, water / 65, h / 145, r / 165, f / 165,
        dx / 0.42, dy / 0.42, w * 12, soil * 0.58
    ))
    smooth = np.column_stack((
        e / 105, water / 160, h / 300, v / 95, r / 570, f / 570,
        dx / 0.32, dy / 0.32, w * 4.0, soil * 0.65
    ))
    return tuple(
        np.ascontiguousarray(np.round(z, 10))
        for z in (geo, spatial, local, ecological, ridge, fine, smooth)
    )


class _PackedForest:
    def __init__(self, model):
        trees = [est.tree_ for est in model.estimators_]
        sizes = np.array([t.node_count for t in trees], dtype=np.int64)
        offsets = sizes.cumsum() - sizes
        total = int(sizes.sum())
        self.roots = offsets.astype(np.int32)
        self.left = np.empty(total, np.int32)
        self.right = np.empty(total, np.int32)
        self.feature = np.empty(total, np.int16)
        self.threshold = np.empty(total, np.float64)
        self.leaf = np.empty(total, np.int32)
        self.depth = max(t.max_depth for t in trees)
        self.values = np.empty((sum(t.n_leaves for t in trees), _C), np.float32)
        pos = 0
        for tr, off in zip(trees, offsets):
            off = int(off)
            sl = slice(off, off + tr.node_count)
            ids = np.flatnonzero(tr.children_left < 0)
            leaves = ids + off
            self.left[sl] = tr.children_left + off
            self.right[sl] = tr.children_right + off
            self.left[leaves] = leaves
            self.right[leaves] = leaves
            self.feature[sl] = np.maximum(tr.feature, 0)
            self.threshold[sl] = tr.threshold
            self.leaf[leaves] = np.arange(pos, pos + len(ids), dtype=np.int32)
            val = tr.value[ids, 0, :]
            self.values[pos:pos + len(ids)] = val / val.sum(axis=1, keepdims=True)
            pos += len(ids)

    def predict_proba(self, X):
        out = np.empty((len(X), _C), dtype=np.float64)
        for start in range(0, len(X), 96):
            z = X[start:start + 96]
            row = np.arange(len(z))[:, None]
            nodes = np.broadcast_to(self.roots, (len(z), len(self.roots)))
            for _ in range(self.depth):
                left = z[row, self.feature[nodes]] <= self.threshold[nodes]
                nxt = np.where(left, self.left[nodes], self.right[nodes])
                if np.array_equal(nxt, nodes):
                    break
                nodes = nxt
            out[start:start + len(z)] = self.values[self.leaf[nodes]].mean(
                axis=1, dtype=np.float64
            )
        return out


_FORESTS = (
    (0, "extra", "gini", 0.24, 420, 900),
    (1, "extra", "entropy", 0.22, 400, 850),
    (2, "extra", "gini", 0.38, 420, 900),
    (4, "extra", "entropy", 0.32, 400, 850),
    (1, "random", "gini", 0.20, 270, 600),
    (0, "random", "entropy", 0.32, 270, 600),
    (4, "random", "gini", 0.27, 270, 600),
)


def _fit_forest(spec, X, y, seed, final):
    _, family, criterion, mf, small, large = spec
    cls = ExtraTreesClassifier if family == "extra" else RandomForestClassifier
    model = cls(
        n_estimators=large if final else small,
        criterion=criterion,
        max_features=mf,
        bootstrap=family == "random",
        random_state=seed,
        n_jobs=1,
    )
    return model.fit(X, y)


def _fit_booster(X, y, seed, kind):
    cat = None
    if kind == 1:
        cat = np.zeros(X.shape[1], dtype=bool)
        cat[-2:] = True
    model = HistGradientBoostingClassifier(
        learning_rate=(0.085, 0.075, 0.085)[kind],
        max_iter=(265, 245, 270)[kind],
        max_leaf_nodes=(31, 51, 41)[kind],
        min_samples_leaf=(12, 9, 8)[kind],
        l2_regularization=(0.45, 0.8, 0.6)[kind],
        max_features=(0.78, 0.72, 0.82)[kind],
        categorical_features=cat,
        early_stopping=False,
        random_state=seed
    )
    return model.fit(X, y)


def _kernel(d, kind):
    np.maximum(d, 0.0, out=d)
    np.sqrt(d, out=d)
    if kind == 0:
        return 0.65 * np.exp(-0.82 * d) + 0.35 * np.exp(-0.16 * d * d)
    if kind == 1:
        return (1.0 + 1.12 * d) * np.exp(-1.12 * d)
    return 0.55 * np.exp(-0.65 * d) + 0.45 * (1.0 + 1.4 * d) * np.exp(-1.4 * d)


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        targets = _EYE[y].copy()
        self.mean = targets.mean(axis=0)
        targets -= self.mean
        penalty = (0.055, 0.105, 0.075)[self.kind]
        if torch.cuda.is_available():
            z = torch.as_tensor(self.X, dtype=torch.float64, device="cuda")
            norm = (z * z).sum(dim=1)
            K = torch.mm(z, z.T)
            K.mul_(-2).add_(norm[:, None]).add_(norm[None, :])
            K.clamp_min_(0).sqrt_()
            if self.kind == 0:
                other = K.square().mul_(-0.16).exp_().mul_(0.35)
                K.mul_(-0.82).exp_().mul_(0.65).add_(other)
                del other
            elif self.kind == 1:
                K.mul_(1.12)
                other = K.clone().neg_().exp_()
                K.add_(1).mul_(other)
                del other
            else:
                other = K.clone().mul_(-0.65).exp_().mul_(0.55)
                K.mul_(1.4)
                expk = K.clone().neg_().exp_()
                K.add_(1).mul_(expk).mul_(0.45).add_(other)
                del other, expk
            K.diagonal().fill_(1.0 + penalty)
            rhs = torch.as_tensor(targets, device="cuda", dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            del K
            self.coef = np.ascontiguousarray(
                torch.cholesky_solve(rhs, L).cpu().numpy()
            )
            del L, rhs, z, norm
        else:
            K = _kernel(cdist(self.X, self.X, "sqeuclidean"), self.kind)
            K.flat[::len(K) + 1] += penalty
            L = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
            self.coef = cho_solve(L, targets, check_finite=False)
        return self

    def predict(self, X):
        out = np.empty((len(X), _C), dtype=np.float64)
        for start in range(0, len(X), 192):
            z = X[start:start + 192]
            k = _kernel(cdist(z, self.X, "sqeuclidean"), self.kind)
            out[start:start + len(z)] = (
                np.einsum("ij,jk->ik", k, self.coef, optimize=False) + self.mean
            )
        return out


def _nearest(d, k):
    rows = np.arange(len(d))[:, None]
    ids = np.argpartition(d, k - 1, axis=1)[:, :k]
    ds = d[rows, ids]
    order = np.lexsort((ids, ds), axis=1)
    return ids[rows, order], ds[rows, order]


def _neighbors(train, y, query):
    result = np.empty((len(query), _C, 10), dtype=np.float32)
    classes = [np.flatnonzero(y == c) for c in range(_C)]
    density = np.empty((len(query), 5), dtype=np.float32)
    for start in range(0, len(query), 128):
        z = query[start:start + 128]
        d = cdist(z, train, "sqeuclidean")
        idx, ds = _nearest(d, 48)
        ds = np.sqrt(ds + 1e-10)
        lab = _EYE[y[idx]]
        scale = np.maximum(ds[:, 7:8], 1e-5)
        w1 = 1.0 / (ds + 0.10 * scale + 1e-6) ** 2
        w2 = np.exp(-1.35 * ds / scale)
        w3 = 1.0 / (ds[:, :5] + 0.15 * scale + 1e-6)
        w4 = 1.0 / (ds[:, :12] + 0.06 * scale + 1e-6) ** 3
        out = result[start:start + len(z)]
        out[:, :, 0] = lab[:, 0]
        for col, weights in ((1, w3), (2, w1), (3, w2), (8, w4)):
            out[:, :, col] = np.einsum(
                "ij,ijk->ik", weights, lab[:, :weights.shape[1]], optimize=False
            ) / weights.sum(axis=1, keepdims=True)
        out[:, :, 4] = lab[:, :16].mean(axis=1)
        out[:, :, 9] = lab.mean(axis=1)
        for c, ids in enumerate(classes):
            small = np.partition(d[:, ids], 2, axis=1)[:, :3]
            near = np.sqrt(small.min(axis=1) + 1e-10)
            third = np.sqrt(small.max(axis=1) + 1e-10)
            out[:, c, 5] = np.log1p(near)
            out[:, c, 6] = np.log(
                (near + 0.1 * scale[:, 0] + 1e-6) /
                (ds[:, 0] + 0.1 * scale[:, 0] + 1e-6)
            )
            out[:, c, 7] = np.log(
                (third + 1e-6) / (scale[:, 0] + 1e-6)
            )
        density[start:start + len(z)] = np.column_stack((
            np.log1p(ds[:, 0]), np.log1p(ds[:, 3]),
            np.log1p(ds[:, 7]), np.log1p(ds[:, 31]),
            ds[:, 0] / (ds[:, 7] + 1e-6)
        ))
    return result, density


class _RasterGeometry:
    def __init__(self, maximum):
        self.maximum = int(maximum) + 330
        self.radius = 300
        self.width = 2 * self.radius + 1
        offsets = sorted(
            (i * i + j * j, i, j)
            for i in range(1, 11)
            for j in range(i + 1)
            if i * i + j * j <= 100
        )
        self.length = np.array(
            [30.0 * math.sqrt(q) for q, i, j in offsets] + [420.0],
            dtype=np.float32
        )
        self.ox = np.array(
            [30.0 * i for q, i, j in offsets] + [0.0], dtype=np.float32
        )
        self.oy = np.array(
            [30.0 * j for q, i, j in offsets] + [0.0], dtype=np.float32
        )
        self.missing = len(offsets)
        size = (self.maximum + 1) * self.width
        self.table = np.zeros(size, dtype=np.uint64)
        limit = int(math.ceil(self.maximum / 30.0))
        g = np.arange(-limit, limit + 1, dtype=np.int32)
        x, y = np.meshgrid(g, g, indexing="ij")
        x = x.ravel()
        y = y.ravel()
        a = np.rint(30.0 * np.sqrt((x * x + y * y).astype(np.float64))).astype(np.int32)
        use = a <= self.maximum
        x, y, a = x[use], y[use], a[use]
        address = a * self.width + self.radius
        for bit, (_, i, j) in enumerate(offsets):
            b = np.rint(
                30.0 * np.sqrt(((x + i) ** 2 + (y + j) ** 2).astype(np.float64))
            ).astype(np.int32)
            key = address + np.clip(b - a, -self.radius, self.radius)
            self.table[key] |= np.uint64(1 << bit)

    def lookup(self, a, b):
        a = a.astype(np.int32)
        b = b.astype(np.int32)
        delta = b - a
        valid = (np.abs(delta) <= self.radius) & (a <= self.maximum)
        key = np.minimum(a, self.maximum) * self.width
        key += np.clip(delta, -self.radius, self.radius) + self.radius
        return np.where(valid, self.table[key], np.uint64(0))

    def first(self, mask):
        low = mask & (~mask + np.uint64(1))
        exponent = np.frexp(low.astype(np.float64))[1].astype(np.int32) - 1
        return np.where(mask == 0, self.missing, exponent)

    def features(self, q, z):
        road = self.lookup(q[:, 3], z[:, 3])
        fire = self.lookup(q[:, 4], z[:, 4])
        hydro = self.lookup(q[:, 1], z[:, 1])
        rf = road & fire
        fh = fire & hydro
        rh = road & hydro
        all_three = rf & hydro
        two = rf | fh | rh
        ids = [self.first(mask) for mask in (
            fire, road, hydro, rf, fh, rh, all_three, two
        )]
        lengths = [self.length[i] for i in ids]
        best = np.where(all_three != 0, ids[6], ids[7])
        u = self.ox[best]
        v = self.oy[best]
        gx = np.abs(0.5 * (q[:, 11] + z[:, 11]))
        gy = np.abs(0.5 * (q[:, 12] + z[:, 12]))
        de = np.abs(q[:, 0] - z[:, 0])
        residual = np.minimum.reduce((
            np.abs(de - (u * gx + v * gy)),
            np.abs(de - np.abs(u * gx - v * gy)),
            np.abs(de - (v * gx + u * gy)),
            np.abs(de - np.abs(v * gx - u * gy))
        ))
        residual = np.where(two == 0, 100.0, residual)
        return lengths + [
            residual, residual / (self.length[best] + 10.0),
            de / (self.length[best] + 10.0)
        ]


_PAIR_K = 36


def _pair_candidates(train_metrics, query_metrics, exclude=None):
    pieces = []
    for j, k in ((0, 24), (1, 16), (5, 24), (2, 10)):
        d = cdist(query_metrics[j], train_metrics[j], "sqeuclidean")
        if exclude is not None:
            d[np.arange(len(d)), exclude] = np.inf
        ids, ds = _nearest(d, k)
        pieces.append((ids, ds))
    ids = np.concatenate([p[0] for p in pieces], axis=1)
    rows = np.arange(len(ids))[:, None]
    distance = np.full((len(ids), len(train_metrics[0])), np.inf, dtype=np.float64)
    for (idx, ds), weight in zip(pieces, (1.0, 0.93, 0.92, 1.16)):
        scaled = weight * ds / (ds[:, 7:8] + 1e-8)
        distance[rows, idx] = np.minimum(distance[rows, idx], scaled)
    selected, scores = _nearest(distance, _PAIR_K)
    missing = ~np.isfinite(scores)
    if missing.any():
        d = cdist(query_metrics[5], train_metrics[5], "sqeuclidean")
        if exclude is not None:
            d[np.arange(len(d)), exclude] = np.inf
        alt, _ = _nearest(d, _PAIR_K)
        for i in np.flatnonzero(missing.any(axis=1)):
            keep = selected[i, ~missing[i]]
            other = alt[i, ~np.isin(alt[i], keep)]
            selected[i, missing[i]] = other[:missing[i].sum()]
            scores[i, missing[i]] = 10.0
    return selected, scores


def _pair_features(query, train, ids, scores, geometry):
    k = ids.shape[1]
    q = np.repeat(query, k, axis=0)
    z = train[ids.reshape(-1)]
    diff = q - z
    ad = np.abs(diff)
    de, dh, dv, dr, df, ds, dw = ad[:, :7].T
    slope_diff = np.hypot(diff[:, 9], diff[:, 10])
    planar = np.hypot(dr, df)
    lower = np.maximum(np.maximum(dr, df), dh)
    elevation_scale = 0.5 * (
        np.hypot(q[:, 11], q[:, 12]) + np.hypot(z[:, 11], z[:, 12])
    )
    geo = np.sqrt(
        (de / 34.0) ** 2 + (dw / 55.0) ** 2 +
        (dh / 145.0) ** 2 + (dr / 210.0) ** 2 +
        (df / 210.0) ** 2 + (dv / 75.0) ** 2
    )
    same_soil = (q[:, 8] == z[:, 8]).astype(np.float32)
    same_wild = (q[:, 7] == z[:, 7]).astype(np.float32)
    rank = np.tile(np.arange(k, dtype=np.float32), len(query))
    cols = [
        de, dh, dv, dr, df, ds, dw, same_wild, same_soil,
        slope_diff, ad[:, 9], ad[:, 10], ad[:, 13], ad[:, 14],
        ad[:, 15], ad[:, 16], planar, lower, geo,
        np.maximum(dr, df), np.minimum(dr, df),
        np.abs(dr - df), np.hypot(planar, dh),
        np.abs(diff[:, 3] + diff[:, 4]),
        np.abs(diff[:, 3] - diff[:, 4]),
        de / (lower + 30.0), dw / (lower + 30.0),
        de / (elevation_scale * lower + 8.0),
        np.maximum(de - elevation_scale * lower, 0.0),
        np.abs(diff[:, 0] - 0.5 * diff[:, 2]),
        np.abs(diff[:, 0] + diff[:, 2]),
        np.abs(diff[:, 0] - 0.1 * diff[:, 1]),
        np.abs(diff[:, 0] + 0.1 * diff[:, 1]),
        elevation_scale, q[:, 5], z[:, 5],
        np.minimum(q[:, 1], z[:, 1]),
        np.minimum(q[:, 3], z[:, 3]),
        np.minimum(q[:, 4], z[:, 4]),
        np.abs(q[:, 2]), np.abs(z[:, 2]),
        q[:, 0], q[:, 7], q[:, 8], z[:, 8],
        scores.ravel(), rank,
        np.repeat(geo.reshape(-1, k)[:, :8].mean(axis=1), k),
    ]
    cols.extend(geometry.features(q, z))
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


def _pair_training_data(metrics, pair, y, geometry):
    parts = []
    targets = []
    neighbors = []
    owners = []
    for start in range(0, len(y), 128):
        rows = np.arange(start, min(start + 128, len(y)))
        ids, score = _pair_candidates(
            metrics, tuple(z[rows] for z in metrics), rows
        )
        parts.append(_pair_features(pair[rows], pair, ids, score, geometry))
        targets.append((y[rows, None] == y[ids]).ravel().astype(np.int8))
        neighbors.append(ids.ravel().astype(np.int32))
        owners.append(np.repeat(rows, _PAIR_K).astype(np.int32))
    return tuple(np.concatenate(z, axis=0) for z in
                 (parts, targets, owners, neighbors))


def _fit_pair_model(data, train_rows, seed):
    feat, target, owner, neighbor = data
    if train_rows is None:
        x, y = feat, target
    else:
        allowed = np.zeros(int(owner.max()) + 1, dtype=bool)
        allowed[train_rows] = True
        use = allowed[owner] & allowed[neighbor]
        x, y = feat[use], target[use]
    model = HistGradientBoostingClassifier(
        learning_rate=0.085,
        max_iter=155,
        max_leaf_nodes=27,
        min_samples_leaf=115,
        l2_regularization=5.0,
        max_features=0.79,
        max_bins=192,
        early_stopping=False,
        categorical_features=None,
        random_state=seed
    )
    return model.fit(x, y)


def _pair_summary(p, labels, scores):
    n, k = p.shape
    lab = _EYE[labels]
    result = np.zeros((n, _C, 12), dtype=np.float32)
    order = np.argsort(-p, axis=1, kind="stable")
    rows = np.arange(n)[:, None]
    ranked = p[rows, order]
    ranked_lab = lab[rows, order]
    odds = p / np.maximum(1.0 - p, 0.015)

    for j, w in enumerate((
        p ** 3, p ** 8, odds ** 1.5,
        np.exp(10.0 * p), odds / (0.25 + scores),
    )):
        result[:, :, j] = np.einsum(
            "ij,ijk->ik", w, lab, optimize=False
        ) / (w.sum(axis=1, keepdims=True) + 1e-12)

    result[:, :, 5] = ranked_lab[:, 0]
    result[:, :, 6] = ranked_lab[:, :5].mean(axis=1)
    for c in range(_C):
        pc = np.where(labels == c, p, 0.0)
        best = np.partition(pc, k - 3, axis=1)[:, -3:]
        result[:, c, 7] = best.max(axis=1)
        result[:, c, 8] = best.mean(axis=1)
        result[:, c, 9] = pc.sum(axis=1)
        result[:, c, 10] = (pc > 0.75).sum(axis=1)
        result[:, c, 11] = (
            (pc ** 2).sum(axis=1) / ((labels == c).sum(axis=1) + 0.5)
        )

    context = np.column_stack((
        ranked[:, 0], ranked[:, 1], ranked[:, 4], ranked[:, 11],
        ranked.mean(axis=1), ranked.std(axis=1),
        ranked[:, 0] - ranked[:, 1], (ranked > 0.8).sum(axis=1)
    )).astype(np.float32)
    return result, context


def _pair_predict(model, train_metrics, query_metrics, train_pair,
                  query_pair, y, geometry):
    result = np.empty((len(query_pair), _C, 12), dtype=np.float32)
    context = np.empty((len(query_pair), 8), dtype=np.float32)
    for start in range(0, len(query_pair), 128):
        sl = slice(start, start + 128)
        ids, scores = _pair_candidates(
            train_metrics, tuple(z[sl] for z in query_metrics)
        )
        feat = _pair_features(query_pair[sl], train_pair, ids, scores, geometry)
        p = model.predict_proba(feat)[:, 1].reshape(ids.shape)
        result[sl], context[sl] = _pair_summary(p, y[ids], scores)
    return result, context


_BOOST_IDS = (1, 3, 4)
_KERNEL_IDS = (4, 1, 6)
_NEIGHBOR_IDS = (0, 1, 2, 3, 5)
_NBASE = len(_FORESTS) + len(_BOOST_IDS) + len(_KERNEL_IDS)


def _reference(base):
    extra = base[:, :, :4].mean(axis=2)
    random = base[:, :, 4:7].mean(axis=2)
    boost = base[:, :, 7:10].mean(axis=2)
    ridge = base[:, :, 10:13].mean(axis=2)
    return _normalize(
        0.41 * _power(extra, 1.45) +
        0.25 * _power(random, 1.45) +
        0.26 * _power(boost, 0.72) +
        0.08 * ridge
    )


def _blend_inputs(base, neighbors, pair):
    extra = base[:, :, :4].mean(axis=2)
    random = base[:, :, 4:7].mean(axis=2)
    boost = base[:, :, 7:10].mean(axis=2)
    parts = [_power(base[:, :, i], 1.5) for i in range(7)]
    parts.extend(_power(base[:, :, i], 0.70) for i in range(7, 10))
    parts.extend(base[:, :, i] for i in range(10, 13))
    parts.extend((
        _power(extra, 2.0), _power(random, 2.0),
        _power(boost, 0.48), _power(boost, 1.0), _reference(base)
    ))
    for j in range(len(_NEIGHBOR_IDS)):
        parts.append(_power(neighbors[:, :, 10 * j + 2], 1.15))
        parts.append(_power(neighbors[:, :, 10 * j + 8], 0.95))
    for j in (0, 1, 2, 3, 4):
        parts.append(_power(pair[:, :, j], 1.0))
    return np.stack(parts, axis=2)


def _fit_blend(inputs, y):
    A = inputs.reshape(-1, inputs.shape[2]).astype(np.float64)
    b = _EYE[y].reshape(-1)
    k = A.shape[1]
    prior = np.zeros(k, dtype=np.float64)
    prior[:4] = 0.085
    prior[4:7] = 0.065
    prior[7:10] = 0.075
    prior[10:13] = 0.025
    prior[17] = 0.12
    prior[-5:] = 0.009
    penalty = 13.0
    gram = A.T @ A + penalty * np.eye(k)
    rhs = A.T @ b + penalty * prior
    active = list(range(k))
    weights = np.zeros(k, dtype=np.float64)
    while active:
        G = gram[np.ix_(active, active)]
        h = rhs[active]
        u = np.linalg.solve(G, h)
        v = np.linalg.solve(G, np.ones(len(active)))
        sol = u + v * ((1.0 - u.sum()) / v.sum())
        if sol.min() >= -1e-10:
            weights[active] = np.maximum(sol, 0.0)
            break
        active.pop(int(np.argmin(sol)))
    return weights / weights.sum()


def _apply_blend(inputs, weights):
    return np.einsum("ijk,k->ij", inputs, weights, optimize=False)


def _meta_features(base, raw, neighbors, pair, context):
    count = len(base)
    ref = _reference(base)
    order = np.argsort(-ref, axis=1, kind="stable")
    cls = np.arange(_C)[None, :]
    rival = np.where(cls == order[:, :1], order[:, 1:2], order[:, :1])
    columns = []

    def add(z):
        columns.append(np.asarray(z, dtype=np.float32))

    def relative(p, ratio=False, other=False):
        r = np.take_along_axis(p, rival, axis=1)
        add(p)
        add(p - r)
        if ratio:
            add(np.log((p + 0.002) / (r + 0.002)))
        if other:
            add(r)

    relative(ref, True, True)
    add(np.argsort(order, axis=1))
    add(np.broadcast_to(cls, (count, _C)))
    add(rival)
    add(np.broadcast_to(order[:, :1], (count, _C)))

    groups = (
        base[:, :, :4].mean(axis=2),
        base[:, :, 4:7].mean(axis=2),
        base[:, :, 7:10].mean(axis=2),
        base[:, :, 10:13].mean(axis=2),
    )
    for p in groups:
        relative(p, True, True)

    for i in range(base.shape[2]):
        relative(base[:, :, i])
    for i in range(raw.shape[2]):
        relative(raw[:, :, i])

    add(base[:, :, :7].std(axis=2))
    add(base[:, :, 7:10].min(axis=2))
    add(base[:, :, 7:10].max(axis=2))
    add(base[:, :, :7].min(axis=2))
    add(base[:, :, :7].max(axis=2))
    add((base.argmax(axis=1)[:, None, :] == cls[:, :, None]).mean(axis=2))
    add(groups[0] - groups[2])
    add(groups[1] - groups[2])

    for j in range(len(_NEIGHBOR_IDS)):
        offset = 10 * j
        for k in range(10):
            p = neighbors[:, :, offset + k]
            add(p)
            if k in (1, 2, 3, 5, 6, 7, 8):
                add(p - np.take_along_axis(p, rival, axis=1))

    votes = neighbors[:, :, 2::10]
    relative(votes.mean(axis=2))
    add(votes.std(axis=2))
    add(votes.max(axis=2))
    add(votes.min(axis=2))
    for j in range(pair.shape[2]):
        relative(pair[:, :, j], j in (0, 2, 7))
    add(pair[:, :, 2] - groups[0])
    add(pair[:, :, 2] - votes.mean(axis=2))
    add(pair[:, :, 7] * groups[0])

    for i in range(context.shape[1]):
        add(np.broadcast_to(context[:, i:i + 1], (count, _C)))
    add(np.broadcast_to(ref.max(axis=1, keepdims=True), (count, _C)))
    entropy = -(ref * np.log(ref + 1e-12)).sum(axis=1, keepdims=True)
    add(np.broadcast_to(entropy, (count, _C)))
    return np.ascontiguousarray(
        np.stack(columns, axis=2).reshape(count * _C, -1),
        dtype=np.float32
    )


def _meta_model(seed, variant):
    return HistGradientBoostingClassifier(
        max_iter=(150, 125, 165)[variant],
        learning_rate=(0.060, 0.067, 0.055)[variant],
        max_leaf_nodes=(9, 15, 7)[variant],
        min_samples_leaf=(65, 85, 55)[variant],
        l2_regularization=(3.5, 5.0, 3.0)[variant],
        max_features=(0.62, 0.48, 0.79)[variant],
        max_bins=192,
        early_stopping=False,
        categorical_features=None,
        random_state=seed
    )


def _meta_prob(model, X):
    return _normalize(model.predict_proba(X)[:, 1].reshape(-1, _C))


def _specialist_features(base, raw, neighbors, pair, context, a, b):
    cols = []
    for tensor in (base, raw, neighbors, pair):
        pa = tensor[:, a, :]
        pb = tensor[:, b, :]
        cols.append(pa - pb)
        cols.append(pa)
        cols.append(pb)
    for subset in (base[:, :, :4], base[:, :, 4:7], base[:, :, 7:10],
                   base[:, :, 10:13]):
        p = subset.mean(axis=2)
        cols.append(np.column_stack((
            p[:, a] - p[:, b],
            np.log((p[:, a] + 0.001) / (p[:, b] + 0.001)),
            p[:, a] + p[:, b]
        )))
    cols.append(context)
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


_SPECIALISTS = ((0, 1), (2, 5))


def _fit_specialist(X, y, seed, variant):
    model = HistGradientBoostingClassifier(
        max_iter=(95, 110)[variant],
        learning_rate=(0.055, 0.05)[variant],
        max_leaf_nodes=(7, 5)[variant],
        min_samples_leaf=(48, 38)[variant],
        l2_regularization=(5.0, 4.0)[variant],
        max_features=(0.42, 0.58)[variant],
        max_bins=128,
        early_stopping=False,
        categorical_features=None,
        random_state=seed
    )
    return model.fit(X, y)


def _combine_specialists(scores, predictions, weights):
    scores = scores.copy()
    for (a, b), p, weight in zip(_SPECIALISTS, predictions, weights):
        mass = scores[:, a] + scores[:, b]
        gate = np.clip((mass - 0.45) / 0.40, 0.0, 1.0)
        delta = weight * gate * (mass * p - scores[:, a])
        scores[:, a] += delta
        scores[:, b] -= delta
    return scores


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        seed = int(seed)
        n = len(y)
        features = _features(X)
        metrics = _metrics(X)
        self.train_metrics = metrics
        self.train_pair = features[6]
        self.train_y = y.copy()
        self.geometry = _RasterGeometry(np.max(X[:, [3, 5, 9]]))

        self.forests = []
        self.boosters = []
        self.kernels = []
        self.meta_models = []
        self.specialists = []

        base = np.empty((n, _C, _NBASE), dtype=np.float64)
        raw = np.empty((n, _C, 3), dtype=np.float64)
        neighbors = np.empty((n, _C, 10 * len(_NEIGHBOR_IDS)), dtype=np.float32)
        density = np.empty((n, 5 * len(_NEIGHBOR_IDS)), dtype=np.float32)
        pair = np.empty((n, _C, 12), dtype=np.float32)
        pair_context = np.empty((n, 8), dtype=np.float32)

        pair_data = _pair_training_data(metrics, features[6], y, self.geometry)
        folds = list(StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        ).split(X, y))

        for fold, (tr, va) in enumerate(folds):
            fold_seed = seed + 1009 * (fold + 1)
            yt = y[tr]
            tr_metrics = tuple(z[tr] for z in metrics)
            va_metrics = tuple(z[va] for z in metrics)

            for i, spec in enumerate(_FORESTS):
                z = features[spec[0]]
                model = _fit_forest(spec, z[tr], yt, fold_seed + 37 * i, False)
                base[va, :, i] = model.predict_proba(z[va])
                del model

            for kind, fid in enumerate(_BOOST_IDS):
                z = features[fid]
                model = _fit_booster(z[tr], yt, fold_seed + 303 + kind, kind)
                base[va, :, 7 + kind] = model.predict_proba(z[va])
                del model

            for kind, mid in enumerate(_KERNEL_IDS):
                model = _KernelRidge(kind).fit(tr_metrics[mid], yt)
                pred = model.predict(va_metrics[mid])
                raw[va, :, kind] = pred
                base[va, :, 10 + kind] = _softmax(5.2 * pred)
                del model

            for j, mid in enumerate(_NEIGHBOR_IDS):
                nn, den = _neighbors(tr_metrics[mid], yt, va_metrics[mid])
                neighbors[va, :, 10 * j:10 * (j + 1)] = nn
                density[va, 5 * j:5 * (j + 1)] = den

            model = _fit_pair_model(pair_data, tr, fold_seed + 550)
            pair[va], pair_context[va] = _pair_predict(
                model, tr_metrics, va_metrics, features[6][tr],
                features[6][va], yt, self.geometry
            )
            del model, tr_metrics, va_metrics

        self.pair_model = _fit_pair_model(pair_data, None, seed + 6103)
        del pair_data

        context = np.column_stack((features[5], density, pair_context))
        blend_x = _blend_inputs(base, neighbors, pair)
        self.blend_weights = _fit_blend(blend_x, y)
        meta_x = _meta_features(base, raw, neighbors, pair, context)
        meta_y = _EYE[y].astype(np.int64).reshape(-1)

        specialist_x = [
            _specialist_features(base, raw, neighbors, pair, context, a, b)
            for a, b in _SPECIALISTS
        ]
        meta_oof = np.zeros((n, _C), dtype=np.float64)
        blend_oof = np.empty((n, _C), dtype=np.float64)
        specialist_oof = np.zeros((len(_SPECIALISTS), n), dtype=np.float64)
        meta_folds = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=seed + 4127
        )
        for fold, (tr, va) in enumerate(meta_folds.split(X, y)):
            rows_tr = (tr[:, None] * _C + np.arange(_C)).reshape(-1)
            rows_va = (va[:, None] * _C + np.arange(_C)).reshape(-1)
            weights = _fit_blend(blend_x[tr], y[tr])
            blend_oof[va] = _apply_blend(blend_x[va], weights)
            for variant in range(3):
                model = _meta_model(seed + 7001 + fold * 31 + variant, variant)
                model.fit(meta_x[rows_tr], meta_y[rows_tr])
                meta_oof[va] += _meta_prob(model, meta_x[rows_va]) / 3.0
                del model

            for j, (a, b) in enumerate(_SPECIALISTS):
                keep = tr[(y[tr] == a) | (y[tr] == b)]
                for variant in range(2):
                    model = _fit_specialist(
                        specialist_x[j][keep], (y[keep] == a).astype(np.int64),
                        seed + 8301 + 101 * fold + 13 * j + variant, variant
                    )
                    specialist_oof[j, va] += 0.5 * model.predict_proba(
                        specialist_x[j][va]
                    )[:, 1]
                    del model

        target = _EYE[y]
        delta = meta_oof - blend_oof
        numerator = np.sum(delta * (target - blend_oof))
        denominator = np.sum(delta * delta)
        self.meta_weight = float(np.clip(
            (numerator + 8.0 * 0.65) / (denominator + 8.0), 0.30, 0.92
        ))
        combined = blend_oof + self.meta_weight * delta
        self.specialist_weights = []
        for j, (a, b) in enumerate(_SPECIALISTS):
            mass = combined[:, a] + combined[:, b]
            gate = np.clip((mass - 0.45) / 0.40, 0.0, 1.0)
            d = gate * (mass * specialist_oof[j] - combined[:, a])
            residual = (
                target[:, a] - combined[:, a] -
                target[:, b] + combined[:, b]
            )
            num = np.sum(d * residual)
            den = 2.0 * np.sum(d * d)
            weight = (num + 5.0 * 0.25) / (den + 5.0)
            self.specialist_weights.append(float(np.clip(weight, 0.0, 0.65)))

        for variant in range(3):
            for rep in range(2):
                model = _meta_model(seed + 12001 + 101 * rep + variant, variant)
                model.fit(meta_x, meta_y)
                self.meta_models.append(model)

        for j, (a, b) in enumerate(_SPECIALISTS):
            keep = np.flatnonzero((y == a) | (y == b))
            models = []
            for variant in range(2):
                for rep in range(2):
                    models.append(_fit_specialist(
                        specialist_x[j][keep], (y[keep] == a).astype(np.int64),
                        seed + 14071 + 101 * j + 17 * rep + variant, variant
                    ))
            self.specialists.append(models)

        del meta_x, meta_y, blend_x, base, raw, neighbors, pair
        del specialist_x, meta_oof, blend_oof, delta, combined
        del density, pair_context, context, specialist_oof

        for i, spec in enumerate(_FORESTS):
            z = features[spec[0]]
            model = _fit_forest(spec, z, y, seed + 20011 + 97 * i, True)
            self.forests.append(_PackedForest(model))
            del model

        for kind, fid in enumerate(_BOOST_IDS):
            self.boosters.append(_fit_booster(
                features[fid], y, seed + 30011 + kind, kind
            ))

        for kind, mid in enumerate(_KERNEL_IDS):
            self.kernels.append(_KernelRidge(kind).fit(metrics[mid], y))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _predict_block(self, X):
        features = _features(X)
        metrics = _metrics(X)
        n = len(X)
        base = np.empty((n, _C, _NBASE), dtype=np.float64)
        raw = np.empty((n, _C, 3), dtype=np.float64)

        for i, (model, spec) in enumerate(zip(self.forests, _FORESTS)):
            base[:, :, i] = model.predict_proba(features[spec[0]])

        for kind, fid in enumerate(_BOOST_IDS):
            base[:, :, 7 + kind] = self.boosters[kind].predict_proba(features[fid])

        for kind, mid in enumerate(_KERNEL_IDS):
            pred = self.kernels[kind].predict(metrics[mid])
            raw[:, :, kind] = pred
            base[:, :, 10 + kind] = _softmax(5.2 * pred)

        neighbors = np.empty((n, _C, 10 * len(_NEIGHBOR_IDS)), dtype=np.float32)
        density = np.empty((n, 5 * len(_NEIGHBOR_IDS)), dtype=np.float32)
        for j, mid in enumerate(_NEIGHBOR_IDS):
            nn, den = _neighbors(
                self.train_metrics[mid], self.train_y, metrics[mid]
            )
            neighbors[:, :, 10 * j:10 * (j + 1)] = nn
            density[:, 5 * j:5 * (j + 1)] = den

        pair, pair_context = _pair_predict(
            self.pair_model, self.train_metrics, metrics, self.train_pair,
            features[6], self.train_y, self.geometry
        )
        context = np.column_stack((features[5], density, pair_context))
        blend = _apply_blend(
            _blend_inputs(base, neighbors, pair), self.blend_weights
        )
        meta_x = _meta_features(base, raw, neighbors, pair, context)
        meta = np.zeros((n, _C), dtype=np.float64)
        for model in self.meta_models:
            meta += _meta_prob(model, meta_x)
        meta /= len(self.meta_models)
        scores = blend + self.meta_weight * (meta - blend)

        specialist_predictions = []
        for j, (a, b) in enumerate(_SPECIALISTS):
            sx = _specialist_features(base, raw, neighbors, pair, context, a, b)
            p = np.zeros(n, dtype=np.float64)
            for model in self.specialists[j]:
                p += model.predict_proba(sx)[:, 1]
            specialist_predictions.append(p / len(self.specialists[j]))

        scores = _combine_specialists(
            scores, specialist_predictions, self.specialist_weights
        )
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            result[start:start + 256] = self._predict_block(X[start:start + 256])
        return result
