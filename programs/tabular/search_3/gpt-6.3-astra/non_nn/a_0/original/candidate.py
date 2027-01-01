import math
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import parallel as _sk_parallel


_C = 7
_EYE = np.eye(_C, dtype=np.float64)
_PAIRS = ((0, 1), (2, 5), (0, 6), (1, 4))


def _normalize(p):
    p = np.maximum(p, 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def _power(p, exponent):
    return _normalize(np.maximum(p, 1e-12) ** exponent)


def _softmax(p, scale=1.0):
    p = p * scale
    return _normalize(np.exp(p - p.max(axis=1, keepdims=True)))


def _features(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    w = X[:, 10:14]
    soils = X[:, 14:54]
    wild = np.argmax(w, axis=1)
    soil = np.argmax(soils, axis=1)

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
    av = np.abs(v)
    grad = v / (h + 30.0)
    angle = np.arctan2(v, h + 1.0)
    shade = (m + n + t) / 3.0
    contrast = m - t
    span = np.maximum(np.maximum(m, n), t) - np.minimum(
        np.minimum(m, n), t
    )
    slope_height = h * np.tan(sr)
    rf = r + f
    drf = r - f

    compact = np.column_stack((
        X[:, :10], water, dh, av, grad,
        rf, drf, np.abs(drf), h + r, h + f,
        sn, cs, dx, dy, shade, contrast,
        wild, soil, X[:, 10:]
    ))

    engineered = np.column_stack((
        water, dh, av, grad, angle,
        e + v, e - 0.5 * v,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        water - 0.05 * h, water + 0.05 * h,
        rf, drf, np.abs(drf),
        r + h, r - h, np.abs(r - h),
        f + h, f - h, np.abs(f - h),
        rf + h, rf - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        r / (f + 100.0), h / (r + 100.0), h / (f + 100.0),
        np.log1p(h), np.log1p(r), np.log1p(f),
        sn, cs, dx, dy, np.cos(sr),
        (a + 180.0) % 360.0,
        (a + 90.0) % 360.0,
        np.abs(a - 180.0), s * sn, s * cs,
        shade, contrast, span, m + t, n - m, n - t,
        2.0 * n - m - t,
        m / (n + 1.0), t / (n + 1.0),
        s * h, s * v,
        v - slope_height, v + slope_height,
        e - 0.025 * rf, e + 0.025 * rf,
        e - 0.025 * drf, e + 0.025 * drf,
        water + 0.025 * rf, water - 0.025 * rf,
        water + 0.025 * drf, water - 0.025 * drf,
        e - 0.2 * h, e + 0.2 * h,
        e - 0.25 * v, e + 0.5 * v,
        r + 2.0 * h, r - 2.0 * h,
        f + 2.0 * h, f - 2.0 * h,
        2.0 * r + f, 2.0 * r - f,
        2.0 * f + r, 2.0 * f - r,
        h * gx, h * gy, av / (slope_height + 10.0),
        np.abs(v - slope_height),
        np.abs(v + slope_height),
        np.maximum(r, f) / (np.minimum(r, f) + 100.0),
    ))

    extended = np.column_stack((
        X[:, :10], engineered, wild, soil, X[:, 10:]
    ))

    terrain = np.column_stack((
        e, h, v, r, f, water, dh, grad,
        s, a, m, n, t, dx, dy, sn, cs,
        rf, drf, r + h, f + h,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        contrast, shade, wild, soil
    ))

    categorical = np.column_stack((
        X[:, :10], engineered, wild, soil
    ))

    location = np.column_stack((
        e, water, h, v, r, f, dh, av,
        rf, drf, np.abs(drf),
        r + h, f + h, r - h, f - h,
        rf + h, rf - h,
        r + 2.0 * f, r - 2.0 * f,
        f + 2.0 * r, f - 2.0 * r,
        e + 0.04 * r, e - 0.04 * r,
        e + 0.04 * f, e - 0.04 * f,
        e + 0.08 * h, e - 0.08 * h,
        water + 0.04 * r, water - 0.04 * r,
        water + 0.04 * f, water - 0.04 * f,
        s, dx, dy, m, n, t, wild, soil, w, soils
    ))

    context = np.column_stack((
        e, h, v, r, f, s, water, wild, soil,
        dx, dy, grad, dh, rf, np.abs(drf), shade
    ))

    return tuple(
        np.ascontiguousarray(z, dtype=np.float32)
        for z in (compact, extended, terrain, categorical, location, context)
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
        e / 34.0, water / 55.0, h / 145.0,
        r / 210.0, f / 210.0, v / 75.0, w * 15.0
    ))
    spatial = np.column_stack((
        e / 45.0, water / 85.0, h / 180.0,
        r / 260.0, f / 260.0,
        dx / 0.30, dy / 0.30, s / 22.0,
        w * 12.0, soil * 1.55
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
        dx / 0.21, dy / 0.21, s / 20.0,
        w * 5.0, soil * 2.0
    ))
    ridge = np.column_stack((
        e / 155.0, water / 240.0,
        h / 370.0, v / 85.0,
        r / 1050.0, f / 1050.0,
        dx / 0.31, dy / 0.31, s / 25.0,
        m / 100.0, n / 100.0, t / 130.0,
        np.log1p(dh / 60.0) / 2.0,
        w * 1.8, soil * 0.95
    ))
    tight = np.column_stack((
        e / 29.0, water / 60.0,
        h / 125.0, v / 65.0,
        r / 145.0, f / 145.0,
        dx / 0.39, dy / 0.39,
        w * 12.0, soil * 0.65
    ))
    candidate = np.column_stack((
        e / 42.0, water / 85.0,
        h / 185.0, r / 255.0, f / 255.0,
        dx / 0.48, dy / 0.48, w * 12.0
    ))
    return tuple(np.ascontiguousarray(z) for z in (
        geo, spatial, local, ecological, ridge, tight, candidate
    ))


class _PackedForest:
    def __init__(self, model):
        trees = [est.tree_ for est in model.estimators_]
        sizes = np.array([tr.node_count for tr in trees], dtype=np.int64)
        offsets = np.cumsum(sizes) - sizes
        total = int(sizes.sum())
        self.roots = offsets.astype(np.int32)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.leaf_id = np.empty(total, dtype=np.int32)
        self.depth = max(tr.max_depth for tr in trees)
        self.classes = len(model.classes_)
        self.values = np.empty(
            (sum(tr.n_leaves for tr in trees), self.classes),
            dtype=np.float32
        )

        ptr = 0
        for tr, offset in zip(trees, offsets):
            off = int(offset)
            sl = slice(off, off + tr.node_count)
            idx = np.flatnonzero(tr.children_left < 0)
            leaves = idx + off
            self.left[sl] = tr.children_left + off
            self.right[sl] = tr.children_right + off
            self.left[leaves] = leaves
            self.right[leaves] = leaves
            self.feature[sl] = np.maximum(tr.feature, 0)
            self.threshold[sl] = tr.threshold
            count = len(idx)
            self.leaf_id[leaves] = np.arange(
                ptr, ptr + count, dtype=np.int32
            )
            val = tr.value[idx, 0, :]
            self.values[ptr:ptr + count] = val / val.sum(
                axis=1, keepdims=True
            )
            ptr += count

    def predict_proba(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.empty((len(X), self.classes), dtype=np.float64)
        for start in range(0, len(X), 96):
            z = X[start:start + 96]
            row = np.arange(len(z))[:, None]
            nodes = np.broadcast_to(self.roots, (len(z), len(self.roots)))
            for _ in range(self.depth):
                left = z[row, self.feature[nodes]] <= self.threshold[nodes]
                updated = np.where(left, self.left[nodes], self.right[nodes])
                if np.array_equal(updated, nodes):
                    break
                nodes = updated
            out[start:start + len(z)] = self.values[
                self.leaf_id[nodes]
            ].mean(axis=1, dtype=np.float64)
        return out


_FORESTS = (
    (0, 0, "gini", 0.24),
    (1, 0, "entropy", 0.22),
    (2, 0, "gini", 0.38),
    (1, 1, "gini", 0.20),
    (0, 1, "entropy", 0.32),
    (4, 0, "entropy", 0.30),
)


def _forest(spec, X, y, seed, final):
    _, rf, criterion, mf = spec
    cls = RandomForestClassifier if rf else ExtraTreesClassifier
    nt = (620 if rf else 850) if final else (260 if rf else 350)
    return cls(
        n_estimators=nt,
        random_state=seed,
        criterion=criterion,
        max_features=mf,
        bootstrap=bool(rf),
        min_samples_leaf=1,
        n_jobs=1,
    ).fit(X, y)


def _specialist(X, y, seed, final):
    return ExtraTreesClassifier(
        n_estimators=650 if final else 300,
        max_features=0.25,
        criterion="entropy",
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=1,
    ).fit(X, y)


def _booster(X, y, seed, kind):
    kwargs = dict(
        early_stopping=False,
        random_state=seed,
        max_bins=255,
    )
    if kind == 0:
        kwargs.update(
            learning_rate=0.085,
            max_iter=265,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=0.45,
            max_features=0.78,
            categorical_features=None,
        )
    else:
        cat = np.zeros(X.shape[1], dtype=bool)
        cat[-2:] = True
        kwargs.update(
            learning_rate=0.075,
            max_iter=245,
            max_leaf_nodes=51,
            min_samples_leaf=9,
            l2_regularization=0.8,
            max_features=0.72,
            categorical_features=cat,
        )
    return HistGradientBoostingClassifier(**kwargs).fit(X, y)


def _kernel_matrix(d, kind):
    np.maximum(d, 0.0, out=d)
    np.sqrt(d, out=d)
    if kind == 0:
        return 0.65 * np.exp(-0.82 * d) + 0.35 * np.exp(-0.16 * d * d)
    if kind == 1:
        return (1.0 + 1.12 * d) * np.exp(-1.12 * d)
    return 0.72 * (1.0 + 0.76 * d) * np.exp(-0.76 * d) + (
        0.28 * np.exp(-0.92 * d)
    )


_KERNELS = ((4, 0, 0.055), (1, 1, 0.105), (5, 2, 0.075))


class _KernelRidge:
    def __init__(self, kind, penalty):
        self.kind = kind
        self.penalty = penalty

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        target = _EYE[y]
        self.mean = target.mean(axis=0)
        target -= self.mean

        if torch.cuda.is_available():
            z = torch.as_tensor(self.X, dtype=torch.float64, device="cuda")
            norm = (z * z).sum(dim=1)
            K = torch.mm(z, z.T)
            K.mul_(-2.0).add_(norm[:, None]).add_(norm[None, :])
            K.clamp_min_(0.0).sqrt_()
            if self.kind == 0:
                aux = K.square().mul_(-0.16).exp_().mul_(0.35)
                K.mul_(-0.82).exp_().mul_(0.65).add_(aux)
                del aux
            elif self.kind == 1:
                K.mul_(1.12)
                aux = K.clone().neg_().exp_()
                K.add_(1.0).mul_(aux)
                del aux
            else:
                aux = K.clone().mul_(-0.92).exp_().mul_(0.28)
                K.mul_(0.76)
                expk = K.clone().neg_().exp_()
                K.add_(1.0).mul_(expk).mul_(0.72).add_(aux)
                del aux, expk
            K.diagonal().fill_(1.0 + self.penalty)
            rhs = torch.as_tensor(target, dtype=torch.float64, device="cuda")
            L = torch.linalg.cholesky(K)
            del K
            coef = torch.cholesky_solve(rhs, L)
            self.coef = np.ascontiguousarray(coef.cpu().numpy())
            del z, norm, rhs, L, coef
        else:
            from scipy.linalg import cho_factor, cho_solve
            K = _kernel_matrix(
                cdist(self.X, self.X, metric="sqeuclidean"), self.kind
            )
            K.flat[::len(K) + 1] += self.penalty
            self.coef = cho_solve(
                cho_factor(K, lower=True, overwrite_a=True, check_finite=False),
                target,
                check_finite=False,
            )
        return self

    def predict(self, X):
        out = np.empty((len(X), _C), dtype=np.float64)
        for start in range(0, len(X), 160):
            z = X[start:start + 160]
            K = _kernel_matrix(
                cdist(z, self.X, metric="sqeuclidean"), self.kind
            )
            out[start:start + len(z)] = np.einsum(
                "ij,jk->ik", K, self.coef, optimize=False
            ) + self.mean
        return out


def _nearest(train, query, k, exclude_self=False):
    result = np.empty((len(query), k), dtype=np.int32)
    distances = np.empty((len(query), k), dtype=np.float64)
    for start in range(0, len(query), 144):
        z = query[start:start + 144]
        d = cdist(z, train, metric="sqeuclidean")
        rows = np.arange(len(z))
        if exclude_self:
            d[rows, rows + start] = np.inf
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        ds = d[rows[:, None], idx]
        order = np.lexsort((idx, ds), axis=1)
        result[start:start + len(z)] = idx[rows[:, None], order]
        distances[start:start + len(z)] = np.sqrt(ds[rows[:, None], order])
    return result, distances


def _weighted_votes(w, lab):
    return np.einsum("ij,ijk->ik", w, lab, optimize=False) / (
        w.sum(axis=1, keepdims=True) + 1e-20
    )


def _neighbor_features(train, y, query):
    result = np.empty((len(query), _C, 10), dtype=np.float32)
    classes = [np.flatnonzero(y == c) for c in range(_C)]
    k = 40

    for start in range(0, len(query), 128):
        z = query[start:start + 128]
        d = cdist(z, train, metric="sqeuclidean")
        rows = np.arange(len(z))[:, None]
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        ds = d[rows, idx]
        order = np.lexsort((idx, ds), axis=1)
        idx = idx[rows, order]
        ds = np.sqrt(ds[rows, order] + 1e-10)
        lab = _EYE[y[idx]]
        scale = np.maximum(ds[:, 7:8], 1e-5)
        w1 = 1.0 / (ds + 0.10 * scale + 1e-6) ** 2
        w2 = np.exp(-1.35 * ds / scale)
        w3 = 1.0 / (ds[:, :5] + 0.15 * scale + 1e-6)
        w4 = 1.0 / (ds + 0.05 * scale + 1e-6) ** 4

        out = result[start:start + len(z)]
        out[:, :, 0] = lab[:, 0]
        out[:, :, 1] = _weighted_votes(w3, lab[:, :5])
        out[:, :, 2] = _weighted_votes(w1, lab)
        out[:, :, 3] = _weighted_votes(w2, lab)
        out[:, :, 4] = lab[:, :16].mean(axis=1)
        out[:, :, 8] = _weighted_votes(w4, lab)
        out[:, :, 9] = np.log1p(scale)

        for c, ids in enumerate(classes):
            small = np.partition(d[:, ids], 2, axis=1)[:, :3]
            near = np.sqrt(small.min(axis=1) + 1e-10)
            third = np.sqrt(small.max(axis=1) + 1e-10)
            out[:, c, 5] = np.log1p(near)
            out[:, c, 6] = np.log(
                (near + 0.1 * scale[:, 0] + 1e-6) /
                (ds[:, 0] + 0.1 * scale[:, 0] + 1e-6)
            )
            out[:, c, 7] = np.log((third + 1e-6) / (scale[:, 0] + 1e-6))
    return result


class _GridGeometry:
    def __init__(self, X):
        observed = np.rint(X[:, [3, 5, 9]]).astype(np.int32).ravel()
        self.limit = max(8500, int(observed.max()) + 400)
        self.radius = 10
        self.span = 30 * self.radius + 2
        self.width = self.span * 2 + 1

        n = int(math.ceil((self.limit + 2.0) / 30.0))
        xx, yy = np.tril_indices(n + 1)
        radii = 30.0 * np.hypot(xx, yy)
        valid = radii <= self.limit + 0.5
        xx, yy, radii = xx[valid], yy[valid], radii[valid]

        best_score = -1
        best_shift = 0.5
        for shift in (0.5, 0.0, 0.999999):
            rounded = np.floor(radii + shift).astype(np.int32)
            counts = np.bincount(rounded, minlength=self.limit + 2)
            score = int(np.count_nonzero(counts[observed]))
            if score > best_score:
                best_score = score
                best_shift = shift

        rr = np.floor(radii + best_shift).astype(np.int32)
        valid = rr <= self.limit
        rr, xx, yy = rr[valid], xx[valid], yy[valid]
        self.multiplicity = np.bincount(
            rr, minlength=self.limit + 1
        ).astype(np.float32)

        offsets = [
            (i, j)
            for i in range(self.radius + 1)
            for j in range(i + 1)
            if 0 < i * i + j * j <= self.radius ** 2
        ]
        offsets.sort(key=lambda v: (v[0] ** 2 + v[1] ** 2, v[0], v[1]))
        self.dist = np.full(65, 390.0, dtype=np.float32)
        self.ox = np.zeros(65, dtype=np.float32)
        self.oy = np.zeros(65, dtype=np.float32)
        self.lookup = np.zeros(
            (self.limit + 1, self.width), dtype=np.uint64
        )

        for bit, (i, j) in enumerate(offsets):
            self.dist[bit] = 30.0 * math.hypot(i, j)
            self.ox[bit] = 30.0 * i
            self.oy[bit] = 30.0 * j
            flag = np.uint64(1 << bit)
            displacements = set()
            for u, v in ((i, j), (j, i)):
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        displacements.add((sx * u, sy * v))
            for u, v in displacements:
                r2 = np.floor(
                    30.0 * np.hypot(xx + u, yy + v) + best_shift
                ).astype(np.int32)
                indices = rr * self.width + r2 - rr + self.span
                np.bitwise_or.at(self.lookup.ravel(), indices, flag)

    def mask(self, a, b):
        a = np.rint(a).astype(np.int32)
        b = np.rint(b).astype(np.int32)
        delta = b - a
        good = (
            (a >= 0) & (a <= self.limit) &
            (np.abs(delta) <= self.span)
        )
        result = np.zeros(len(a), dtype=np.uint64)
        result[good] = self.lookup[a[good], delta[good] + self.span]
        return result

    @staticmethod
    def first(mask):
        low = mask & (~mask + np.uint64(1))
        return np.where(
            mask != 0, np.frexp(low.astype(np.float64))[1] - 1, 64
        ).astype(np.int32)


def _pair_data(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    gradient = np.tan(sr)
    return np.ascontiguousarray(np.column_stack((
        e, h, v, r, f, e - v,
        gradient * np.sin(ar), gradient * np.cos(ar),
        s, m, n, t,
        np.argmax(X[:, 10:14], axis=1),
        np.argmax(X[:, 14:54], axis=1),
        np.sin(ar), np.cos(ar), gradient,
    )), dtype=np.float32)


def _pair_features(A, B, geom):
    delta = np.abs(A[:, :12] - B[:, :12])
    de, dh, dv, dr, df, dw, dgx, dgy, ds, dm, dn, dt = delta.T
    dg = np.hypot(dgx, dgy)
    slope = 0.5 * (A[:, 16] + B[:, 16])
    aspect = A[:, 14] * B[:, 14] + A[:, 15] * B[:, 15]
    dx = np.abs(A[:, 6] + B[:, 6]) * 0.5
    dy = np.abs(A[:, 7] + B[:, 7]) * 0.5
    lb = np.maximum(np.maximum(dr, df), dh)
    horizontal = np.sqrt(dr * dr + df * df + dh * dh)
    height_dist = de / (slope + 0.06)
    approx = np.maximum(lb, height_dist)
    shade_diff = np.sqrt(dm * dm + dn * dn + dt * dt)

    mf = geom.mask(A[:, 4], B[:, 4])
    mr = geom.mask(A[:, 3], B[:, 3])
    mh = geom.mask(A[:, 1], B[:, 1])
    fr = mf & mr
    fh = mf & mh
    rh = mr & mh
    common = fr & mh
    two = fr | fh | rh
    i_f = geom.first(mf)
    i_r = geom.first(mr)
    i_h = geom.first(mh)
    i_fr = geom.first(fr)
    i_fh = geom.first(fh)
    i_rh = geom.first(rh)
    i_all = geom.first(common)
    i_two = geom.first(two)
    choice = np.where(
        common != 0, i_all,
        np.where(two != 0, i_two, i_f)
    )
    ox, oy = geom.ox[choice], geom.oy[choice]
    h1, h2 = dx * ox, dy * oy
    h3, h4 = dx * oy, dy * ox
    err = np.minimum(
        np.minimum(np.abs(de - h1 - h2), np.abs(de - np.abs(h1 - h2))),
        np.minimum(np.abs(de - h3 - h4), np.abs(de - np.abs(h3 - h4)))
    )
    inferred = geom.dist[choice]
    same_soil = (A[:, 13] == B[:, 13])
    same_wild = (A[:, 12] == B[:, 12])
    f0 = np.clip(A[:, 4].astype(np.int32), 0, geom.limit)
    f1 = np.clip(B[:, 4].astype(np.int32), 0, geom.limit)
    multiplicity = geom.multiplicity[f0] * geom.multiplicity[f1]

    return np.ascontiguousarray(np.column_stack((
        de, dh, dv, dr, df, dw,
        dgx, dgy, dg, ds, aspect, shade_diff,
        dm, dn, dt, same_soil, same_wild,
        np.abs(A[:, 13] - B[:, 13]),
        lb, horizontal, height_dist, approx,
        np.hypot(dr, df), np.minimum(dr, df),
        np.abs(dr - df),
        np.hypot(de * 5.0, horizontal),
        de / (lb + 30.0), dw / (lb + 30.0),
        dg / (lb + 60.0),
        de / (slope * (lb + 30.0) + 5.0),
        slope, np.minimum(A[:, 8], B[:, 8]),
        np.minimum(A[:, 1], B[:, 1]),
        np.maximum(A[:, 1], B[:, 1]),
        np.minimum(A[:, 4], B[:, 4]),
        np.minimum(A[:, 3], B[:, 3]),
        0.5 * (A[:, 0] + B[:, 0]),
        A[:, 12], A[:, 13], B[:, 13],
        np.abs(A[:, 2]) + np.abs(B[:, 2]),
        geom.dist[i_f], geom.dist[i_r], geom.dist[i_h],
        geom.dist[i_fr], geom.dist[i_fh], geom.dist[i_rh],
        geom.dist[i_all], geom.dist[i_two],
        np.maximum(geom.dist[i_f], lb),
        np.maximum(geom.dist[i_fr], lb),
        np.maximum(geom.dist[i_two], lb),
        inferred, err, err / (inferred + 20.0),
        de / (inferred * slope + 4.0),
        multiplicity,
        (A[:, 2] * B[:, 2] < 0),
        np.abs((A[:, 3] - B[:, 3]) + (A[:, 4] - B[:, 4])),
        np.abs((A[:, 3] - B[:, 3]) - (A[:, 4] - B[:, 4])),
    )), dtype=np.float32)


def _pair_candidates(metrics_train, metrics_query, self_query=False):
    k = 48
    geo_idx, geo_d = _nearest(
        metrics_train[6], metrics_query[6], k, self_query
    )
    soil_idx, _ = _nearest(
        metrics_train[1], metrics_query[1], 18, self_query
    )
    idx = np.concatenate((geo_idx, soil_idx), axis=1)
    duplicate = np.zeros(idx.shape, dtype=bool)
    for j in range(k, idx.shape[1]):
        duplicate[:, j] = np.any(
            geo_idx == idx[:, j:j + 1], axis=1
        )
    return idx, duplicate, geo_d


def _pair_model(seed, variant):
    return HistGradientBoostingClassifier(
        max_iter=150 if variant == 0 else 125,
        learning_rate=0.075 if variant == 0 else 0.085,
        max_leaf_nodes=23 if variant == 0 else 15,
        min_samples_leaf=115 if variant == 0 else 180,
        l2_regularization=6.0,
        max_features=0.78 if variant == 0 else 0.62,
        max_bins=192,
        categorical_features=None,
        early_stopping=False,
        random_state=seed,
    )


class _Affinity:
    def __init__(self, geom):
        self.geom = geom

    def fit(self, data, metrics, y, seed, final):
        self.data = data
        self.metrics = metrics
        self.y = y
        idx, duplicate, ds = _pair_candidates(metrics, metrics, True)
        self.density = ds[:, 7].copy()
        self.purity = (
            y[idx[:, :12]] == y[:, None]
        ).mean(axis=1).astype(np.float32)
        self.models = []

        rng = np.random.default_rng(seed)
        rows, cols = np.nonzero(~duplicate)
        probability = np.where(
            cols < 8, 1.0, np.where(cols < 20, 0.65, 0.34)
        )
        keep = rng.random(len(rows)) < probability
        rows, cols = rows[keep], cols[keep]
        other = idx[rows, cols]

        chunks = []
        for start in range(0, len(rows), 40000):
            sl = slice(start, start + 40000)
            chunks.append(_pair_features(
                data[rows[sl]], data[other[sl]], self.geom
            ))
        pair_x = np.concatenate(chunks, axis=0)
        del chunks
        target = (y[rows] == y[other]).astype(np.int64)
        for variant in range(2 if final else 1):
            model = _pair_model(seed + variant * 199, variant)
            model.fit(pair_x, target)
            self.models.append(model)
        return self

    def predict(self, data, metrics):
        idx, duplicate, ds = _pair_candidates(self.metrics, metrics)
        n, k = idx.shape
        result = np.empty((n, _C, 18), dtype=np.float32)

        for start in range(0, n, 192):
            sl = slice(start, start + 192)
            ids = idx[sl]
            valid = ~duplicate[sl]
            m = len(ids)
            A = np.repeat(data[sl], k, axis=0)
            B = self.data[ids.ravel()]
            pair_x = _pair_features(A, B, self.geom)
            p = np.zeros(len(pair_x), dtype=np.float64)
            for model in self.models:
                p += model.predict_proba(pair_x)[:, 1]
            p = (p / len(self.models)).reshape(m, k)
            p = np.clip(p, 0.001, 0.999)
            p[~valid] = 0.0
            lab = _EYE[self.y[ids]]
            odds = p / (1.015 - p)
            order = np.argsort(-p, axis=1, kind="stable")
            rr = np.arange(m)[:, None]
            sorted_p = p[rr, order]
            sorted_lab = lab[rr, order]
            density = self.density[ids]
            density_ratio = np.clip(
                density / (ds[sl, 7:8] + 1e-6), 0.2, 5.0
            )
            purity = self.purity[ids]
            out = result[sl]

            out[:, :, 0] = sorted_lab[:, 0]
            out[:, :, 1] = _weighted_votes(
                sorted_p[:, :5] ** 3, sorted_lab[:, :5]
            )
            out[:, :, 2] = _weighted_votes(odds, lab)
            out[:, :, 3] = _weighted_votes(odds ** 2, lab)
            out[:, :, 4] = _weighted_votes(p ** 4, lab)
            out[:, :, 5] = _weighted_votes(
                odds * density_ratio ** 0.75, lab
            )
            out[:, :, 6] = _weighted_votes(
                odds * (0.25 + purity), lab
            )
            out[:, :, 7] = _weighted_votes(
                np.exp(13.0 * (p - 1.0)) * valid, lab
            )
            out[:, :, 8] = sorted_lab[:, :10].mean(axis=1)
            out[:, :, 9] = sorted_p[:, :1]
            out[:, :, 10] = sorted_p[:, 4:5]
            out[:, :, 11] = np.log1p(ds[sl, 7:8])
            total = np.einsum("ij,ijk->ik", odds, lab, optimize=False)
            out[:, :, 12] = np.log1p(total)
            out[:, :, 13] = np.einsum(
                "ij,ijk->ik", odds * purity, lab, optimize=False
            ) / (total + 1e-5)
            out[:, :, 14] = np.einsum(
                "ij,ijk->ik", odds * density_ratio, lab, optimize=False
            ) / (total + 1e-5)

            for c in range(_C):
                values = np.where(self.y[ids] == c, p, 0.0)
                best = np.partition(values, -3, axis=1)[:, -3:]
                out[:, c, 15] = best.max(axis=1)
                out[:, c, 16] = best.mean(axis=1)
                out[:, c, 17] = best.min(axis=1)
        return result


def _groups(base):
    return (
        base[:, :, [0, 1, 2, 5]].mean(axis=2),
        base[:, :, 3:5].mean(axis=2),
        base[:, :, 6:8].mean(axis=2),
        base[:, :, 8:11].mean(axis=2),
    )


def _reference(base, affinity):
    extra, random, boost, ridge = _groups(base)
    return _normalize(
        0.37 * _power(extra, 1.45) +
        0.22 * _power(random, 1.45) +
        0.23 * _power(boost, 0.72) +
        0.08 * ridge +
        0.10 * affinity[:, :, 2]
    )


def _special_prob(ref, specialist):
    result = ref.copy()
    for j, (a, b) in enumerate(_PAIRS):
        p = specialist[:, j]
        share = ref[:, a] + ref[:, b]
        active = (
            (np.argmax(ref, axis=1) == a) |
            (np.argmax(ref, axis=1) == b)
        ) & (share > 0.72)
        p = np.clip(p, 1e-5, 1.0 - 1e-5)
        p = p ** 1.5 / (p ** 1.5 + (1.0 - p) ** 1.5)
        result[active, a] = 0.55 * result[active, a] + (
            0.45 * share[active] * p[active]
        )
        result[active, b] = 0.55 * result[active, b] + (
            0.45 * share[active] * (1.0 - p[active])
        )
    return _normalize(result)


def _blend_inputs(base, neighbors, affinity, specialist):
    extra, random, boost, ridge = _groups(base)
    ref = _reference(base, affinity)
    parts = [_power(base[:, :, i], 1.5) for i in range(6)]
    parts.extend(_power(base[:, :, i], 0.70) for i in range(6, 8))
    parts.extend(base[:, :, i] for i in range(8, 11))
    parts.extend((
        _power(extra, 2.0),
        _power(random, 2.0),
        _power(boost, 0.48),
        _power(boost, 1.0),
        ref,
        _special_prob(ref, specialist),
        _power(ridge, 1.15),
    ))
    for j in range(5):
        parts.append(_power(neighbors[:, :, j * 10 + 2], 1.15))
    for j in (1, 2, 3, 4, 5, 7):
        parts.append(_power(affinity[:, :, j], 1.15))
    return np.stack(parts, axis=2)


def _fit_blend(inputs, y):
    A = inputs.reshape(-1, inputs.shape[2]).astype(np.float64)
    b = _EYE[y].reshape(-1)
    k = A.shape[1]
    prior = np.zeros(k, dtype=np.float64)
    prior[:6] = 0.075
    prior[6:8] = 0.105
    prior[8:11] = 0.025
    prior[15] = 0.10
    prior[16] = 0.065
    prior[-6:] = 0.10 / 6.0
    gram = A.T @ A
    rhs = A.T @ b
    penalty = 14.0
    gram += np.eye(k) * penalty
    rhs += penalty * prior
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


def _meta_features(base, neighbors, affinity, context, raw, specialist):
    n = len(base)
    ref = _reference(base, affinity)
    order = np.argsort(-ref, axis=1, kind="stable")
    top = order[:, 0]
    second = order[:, 1]
    cls = np.arange(_C)[None, :]
    rival = np.where(cls == top[:, None], second[:, None], top[:, None])
    features = []

    def add(z):
        features.append(np.asarray(z, dtype=np.float32))

    def other(p):
        return np.take_along_axis(p, rival, axis=1)

    def relative(p, ratio=False):
        q = other(p)
        add(p)
        add(p - q)
        if ratio:
            add(np.log((p + 0.002) / (q + 0.002)))

    def common(z):
        add(np.broadcast_to(z.reshape(n, 1), (n, _C)))

    relative(ref, True)
    add(other(ref))
    add(np.argsort(order, axis=1))
    add(np.broadcast_to(cls, (n, _C)))
    add(rival)

    for p in _groups(base):
        relative(p, True)
        add(other(p))

    for i in range(base.shape[2]):
        relative(base[:, :, i])
    for i in range(raw.shape[2]):
        relative(raw[:, :, i])

    add(base[:, :, :6].std(axis=2))
    add(base[:, :, 6:8].min(axis=2))
    add(base[:, :, 6:8].max(axis=2))
    add(base[:, :, :6].min(axis=2))
    add(base[:, :, :6].max(axis=2))
    add((np.argmax(base, axis=1)[:, None, :] == cls[:, :, None]).mean(axis=2))

    for j in range(5):
        offset = 10 * j
        for k in range(10):
            p = neighbors[:, :, offset + k]
            add(p)
            if k in (1, 2, 3, 5, 6, 7, 8):
                add(p - other(p))

    local_votes = neighbors[:, :, 2::10]
    relative(local_votes.mean(axis=2))
    add(local_votes.std(axis=2))
    add(local_votes.max(axis=2))
    add(local_votes.min(axis=2))

    for j in range(affinity.shape[2]):
        p = affinity[:, :, j]
        add(p)
        if j not in (0, 9, 10, 11):
            add(p - other(p))

    add(affinity[:, :, 2] - local_votes.mean(axis=2))
    add(affinity[:, :, 15] - affinity[:, :, 17])
    add(affinity[:, :, 2] - ref)
    relative(_special_prob(ref, specialist), True)

    pair_score = np.full((n, _C), 0.5, dtype=np.float64)
    pair_active = np.zeros((n, _C), dtype=np.float64)
    for j, (a, b) in enumerate(_PAIRS):
        mask_a = rival[:, a] == b
        mask_b = rival[:, b] == a
        pair_score[mask_a, a] = specialist[mask_a, j]
        pair_score[mask_b, b] = 1.0 - specialist[mask_b, j]
        pair_active[mask_a, a] = 1.0
        pair_active[mask_b, b] = 1.0
    add(pair_score)
    add(pair_active)
    add(pair_score - ref / (ref + other(ref) + 1e-8))

    for i in range(context.shape[1]):
        common(context[:, i])
    common(ref.max(axis=1))
    common(-(ref * np.log(ref + 1e-12)).sum(axis=1))
    common(np.take_along_axis(ref, order[:, 1:2], axis=1)[:, 0])

    return np.ascontiguousarray(
        np.stack(features, axis=2).reshape(n * _C, -1),
        dtype=np.float32
    )


def _meta_model(seed, variant):
    if variant == 0:
        return HistGradientBoostingClassifier(
            max_iter=145,
            learning_rate=0.062,
            max_leaf_nodes=9,
            min_samples_leaf=65,
            l2_regularization=3.5,
            max_features=0.65,
            max_bins=192,
            early_stopping=False,
            random_state=seed,
        )
    if variant == 1:
        return HistGradientBoostingClassifier(
            max_iter=118,
            learning_rate=0.070,
            max_leaf_nodes=15,
            min_samples_leaf=85,
            l2_regularization=5.0,
            max_features=0.48,
            max_bins=192,
            early_stopping=False,
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.052,
        max_leaf_nodes=6,
        min_samples_leaf=100,
        l2_regularization=5.0,
        max_features=0.80,
        max_bins=160,
        early_stopping=False,
        random_state=seed,
    )


def _meta_prob(model, X):
    p = model.predict_proba(X)[:, 1].reshape(-1, _C)
    return _normalize(p)


def _subset(metrics, indices):
    return tuple(np.ascontiguousarray(z[indices]) for z in metrics)


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if hasattr(_sk_parallel, "_get_threadpool_controller"):
            self._thread_limit = (
                _sk_parallel._get_threadpool_controller().limit(limits=1)
            )

        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        seed = int(seed)
        n = len(X)

        self.forests = []
        self.boosters = []
        self.kernels = []
        self.meta_models = []
        self.specialists = []

        features = _features(X)
        metrics = _metrics(X)
        data = _pair_data(X)
        geom = _GridGeometry(X)
        self.train_metrics = metrics
        self.train_y = y.copy()
        self.neighbor_ids = (0, 1, 2, 3, 5)

        base = np.empty((n, _C, 11), dtype=np.float64)
        raw = np.empty((n, _C, 3), dtype=np.float64)
        neighbors = np.empty((n, _C, 50), dtype=np.float32)
        affinity = np.empty((n, _C, 18), dtype=np.float32)
        specialist = np.empty((n, len(_PAIRS)), dtype=np.float64)

        folds = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        )

        for fold, (tr, va) in enumerate(folds.split(X, y)):
            fs = seed + 1009 * (fold + 1)
            yt = y[tr]
            train_metrics = _subset(metrics, tr)
            query_metrics = _subset(metrics, va)

            for i, spec in enumerate(_FORESTS):
                z = features[spec[0]]
                model = _forest(spec, z[tr], yt, fs + 37 * i, False)
                base[va, :, i] = model.predict_proba(z[va])
                del model

            for kind, feature_id in enumerate((1, 3)):
                z = features[feature_id]
                model = _booster(z[tr], yt, fs + 303 + kind, kind)
                base[va, :, 6 + kind] = model.predict_proba(z[va])
                del model

            for j, (metric_id, kind, penalty) in enumerate(_KERNELS):
                model = _KernelRidge(kind, penalty).fit(
                    train_metrics[metric_id], yt
                )
                p = model.predict(query_metrics[metric_id])
                raw[va, :, j] = p
                base[va, :, 8 + j] = _softmax(p, 5.2)
                del model

            for j, metric_id in enumerate(self.neighbor_ids):
                neighbors[va, :, 10 * j:10 * (j + 1)] = _neighbor_features(
                    train_metrics[metric_id], yt, query_metrics[metric_id]
                )

            for j, (a, b) in enumerate(_PAIRS):
                selected = tr[(yt == a) | (yt == b)]
                z = features[1 if j < 2 else 0]
                model = _specialist(
                    z[selected], (y[selected] == a).astype(np.int64),
                    fs + 501 + j * 43, False
                )
                specialist[va, j] = model.predict_proba(z[va])[:, 1]
                del model

            pair_model = _Affinity(geom).fit(
                data[tr], train_metrics, yt, fs + 801, False
            )
            affinity[va] = pair_model.predict(data[va], query_metrics)
            del pair_model, train_metrics, query_metrics

        blend_x = _blend_inputs(base, neighbors, affinity, specialist)
        self.blend_weights = _fit_blend(blend_x, y)
        meta_x = _meta_features(
            base, neighbors, affinity, features[5], raw, specialist
        )
        meta_y = (np.arange(_C)[None, :] == y[:, None]).astype(
            np.int64
        ).reshape(-1)

        meta_oof = np.zeros((n, _C), dtype=np.float64)
        blend_oof = np.empty((n, _C), dtype=np.float64)
        meta_folds = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=seed + 4127
        )
        variant_weights = (0.40, 0.35, 0.25)

        for fold, (tr, va) in enumerate(meta_folds.split(X, y)):
            rows_tr = (tr[:, None] * _C + np.arange(_C)).reshape(-1)
            rows_va = (va[:, None] * _C + np.arange(_C)).reshape(-1)
            weights = _fit_blend(blend_x[tr], y[tr])
            blend_oof[va] = _apply_blend(blend_x[va], weights)
            mx = meta_x[rows_tr]
            my = meta_y[rows_tr]
            vx = meta_x[rows_va]

            for variant, weight in enumerate(variant_weights):
                model = _meta_model(seed + 7001 + fold * 31 + variant, variant)
                model.fit(mx, my)
                meta_oof[va] += weight * _meta_prob(model, vx)
                del model
            del mx, my, vx

        target = _EYE[y]
        delta = meta_oof - blend_oof
        numerator = np.sum(delta * (target - blend_oof))
        denominator = np.sum(delta * delta)
        alpha = (numerator + 12.0 * 0.65) / (denominator + 12.0)
        self.meta_weight = float(np.clip(alpha, 0.35, 0.90))

        for variant, weight in enumerate(variant_weights):
            for rep in range(2):
                model = _meta_model(
                    seed + 12001 + 101 * rep + variant, variant
                )
                model.fit(meta_x, meta_y)
                self.meta_models.append((model, weight * 0.5))

        del meta_x, meta_y, blend_x, base, raw, neighbors, affinity
        del meta_oof, blend_oof, target, delta, specialist

        for i, spec in enumerate(_FORESTS):
            z = features[spec[0]]
            model = _forest(spec, z, y, seed + 20011 + 97 * i, True)
            self.forests.append(_PackedForest(model))
            del model

        for kind, feature_id in enumerate((1, 3)):
            model = _booster(
                features[feature_id], y, seed + 30011 + kind, kind
            )
            self.boosters.append(model)

        for metric_id, kind, penalty in _KERNELS:
            self.kernels.append(
                _KernelRidge(kind, penalty).fit(metrics[metric_id], y)
            )

        for j, (a, b) in enumerate(_PAIRS):
            selected = np.flatnonzero((y == a) | (y == b))
            z = features[1 if j < 2 else 0]
            model = _specialist(
                z[selected], (y[selected] == a).astype(np.int64),
                seed + 40031 + j * 71, True
            )
            self.specialists.append(_PackedForest(model))
            del model

        self.affinity_model = _Affinity(geom).fit(
            data, metrics, self.train_y, seed + 50021, True
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _predict_block(self, X):
        features = _features(X)
        metrics = _metrics(X)
        data = _pair_data(X)
        n = len(X)
        base = np.empty((n, _C, 11), dtype=np.float64)
        raw = np.empty((n, _C, 3), dtype=np.float64)
        specialist = np.empty((n, len(_PAIRS)), dtype=np.float64)

        for i, (model, spec) in enumerate(zip(self.forests, _FORESTS)):
            base[:, :, i] = model.predict_proba(features[spec[0]])

        for kind, feature_id in enumerate((1, 3)):
            base[:, :, 6 + kind] = self.boosters[kind].predict_proba(
                features[feature_id]
            )

        for j, (metric_id, kind, penalty) in enumerate(_KERNELS):
            p = self.kernels[j].predict(metrics[metric_id])
            raw[:, :, j] = p
            base[:, :, 8 + j] = _softmax(p, 5.2)

        for j, model in enumerate(self.specialists):
            specialist[:, j] = model.predict_proba(
                features[1 if j < 2 else 0]
            )[:, 1]

        neighbors = np.empty((n, _C, 50), dtype=np.float32)
        for j, metric_id in enumerate(self.neighbor_ids):
            neighbors[:, :, 10 * j:10 * (j + 1)] = _neighbor_features(
                self.train_metrics[metric_id], self.train_y,
                metrics[metric_id]
            )

        affinity = self.affinity_model.predict(data, metrics)
        blend = _apply_blend(
            _blend_inputs(base, neighbors, affinity, specialist),
            self.blend_weights
        )
        meta_x = _meta_features(
            base, neighbors, affinity, features[5], raw, specialist
        )
        meta = np.zeros((n, _C), dtype=np.float64)
        for model, weight in self.meta_models:
            meta += weight * _meta_prob(model, meta_x)

        scores = (1.0 - self.meta_weight) * blend + self.meta_weight * meta
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 384):
            result[start:start + 384] = self._predict_block(
                X[start:start + 384]
            )
        return result
