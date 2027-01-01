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


def _norm(p):
    p = np.maximum(p, 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def _power(p, a):
    return _norm(np.maximum(p, 1e-10) ** a)


def _softmax(x):
    return _norm(np.exp(x - x.max(axis=1, keepdims=True)))


def _geometry(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    w = np.argmax(X[:, 10:14], axis=1)
    soil = np.argmax(X[:, 14:], axis=1)
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    sn = np.sin(ar)
    cs = np.cos(ar)
    dx = sn * np.sin(sr)
    dy = cs * np.sin(sr)
    water = e - v
    dh = np.hypot(h, v)
    grad = v / (h + 30.0)
    shade = (m + n + t) / 3.0
    contrast = m - t
    span = np.maximum(np.maximum(m, n), t) - np.minimum(np.minimum(m, n), t)
    q = np.tan(sr)

    compact = np.column_stack((
        X[:, :10], water, dh, np.abs(v), grad,
        r + f, r - f, np.abs(r - f),
        h + r, h + f, sn, cs, dx, dy,
        shade, contrast, w, soil, X[:, 10:]
    ))

    engineered = np.column_stack((
        water, dh, np.abs(v), grad, np.arctan2(v, h + 1.0),
        e + v, e - 0.5 * v,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        water - 0.05 * h, water + 0.05 * h,
        r + f, r - f, np.abs(r - f),
        r + h, r - h, np.abs(r - h),
        f + h, f - h, np.abs(f - h),
        r + f + h, r + f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        r / (f + 100.0), h / (r + 100.0), h / (f + 100.0),
        np.log1p(h), np.log1p(r), np.log1p(f),
        sn, cs, dx, dy, np.cos(sr),
        (a + 180.0) % 360.0, (a + 90.0) % 360.0,
        np.abs(a - 180.0), s * sn, s * cs,
        shade, contrast, span, m + t, n - m, n - t,
        2.0 * n - m - t, m / (n + 1.0), t / (n + 1.0),
        s * h, s * v, v - h * q, v + h * q,
        e - h * q, e + h * q,
        e - 0.025 * (r + f), e + 0.025 * (r + f),
        e - 0.035 * (r - f), e + 0.035 * (r - f),
        e - 0.15 * h - 0.5 * v,
        np.abs(v - h * q), np.abs(v + h * q),
        h / (np.abs(v) + 15.0),
        q * sn, q * cs, s * np.cos(2.0 * ar)
    ))

    extended = np.column_stack((
        X[:, :10], engineered, w, soil, X[:, 10:]
    ))

    terrain = np.column_stack((
        e, h, v, r, f, water, dh, grad,
        s, a, m, n, t, dx, dy, sn, cs,
        r + f, r - f, r + h, f + h,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        contrast, shade, w, soil
    ))

    categorical = np.column_stack((
        X[:, :10], engineered, w, soil
    ))

    geographic = np.column_stack((
        e, water, h, r, f, v, dh, s, dx, dy,
        r + f, r - f, h + r, h - r, h + f, h - f,
        e + 0.1 * h, e - 0.1 * h,
        e + 0.1 * r, e - 0.1 * r,
        e + 0.1 * f, e - 0.1 * f,
        water + 0.1 * r, water - 0.1 * r,
        water + 0.1 * f, water - 0.1 * f,
        w, soil, X[:, 10:14]
    ))

    context = np.column_stack((
        e, h, v, r, f, s, water, w, soil, dx, dy,
        grad, shade, contrast
    ))

    return tuple(
        np.ascontiguousarray(z, dtype=np.float32)
        for z in (compact, extended, terrain, categorical, geographic, context)
    )


def _metrics(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    w = X[:, 10:14]
    soil = X[:, 14:]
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
        h / 370.0, v / 85.0, r / 1050.0, f / 1050.0,
        dx / 0.31, dy / 0.31, s / 25.0,
        m / 100.0, n / 100.0, t / 130.0,
        np.log1p(dh / 60.0) / 2.0,
        w * 1.8, soil * 0.95
    ))

    fine = np.column_stack((
        e / 25.0, water / 35.0,
        h / 105.0, r / 120.0, f / 120.0,
        dx / 0.40, dy / 0.40, w * 20.0
    ))

    smooth = np.column_stack((
        e / 82.0, water / 125.0, h / 255.0,
        v / 85.0, r / 430.0, f / 430.0,
        dx / 0.39, dy / 0.39,
        w * 4.0, soil * 0.55
    ))

    return tuple(np.ascontiguousarray(z) for z in
                 (geo, spatial, local, ecological, ridge, fine, smooth))


class _PackedForest:
    def __init__(self, model):
        trees = [est.tree_ for est in model.estimators_]
        sizes = np.asarray([tr.node_count for tr in trees], dtype=np.int64)
        offsets = np.cumsum(sizes) - sizes
        total = int(sizes.sum())
        self.roots = offsets.astype(np.int32)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.leaf_id = np.zeros(total, dtype=np.int32)
        self.depth = max(tr.max_depth for tr in trees)
        self.values = np.empty(
            (sum(tr.n_leaves for tr in trees), _C), dtype=np.float32
        )
        pos = 0
        for tr, off in zip(trees, offsets):
            off = int(off)
            sl = slice(off, off + tr.node_count)
            idx = np.flatnonzero(tr.children_left < 0)
            leaf = idx + off
            self.left[sl] = tr.children_left + off
            self.right[sl] = tr.children_right + off
            self.left[leaf] = leaf
            self.right[leaf] = leaf
            self.feature[sl] = np.maximum(tr.feature, 0)
            self.threshold[sl] = tr.threshold
            self.leaf_id[leaf] = np.arange(pos, pos + len(idx), dtype=np.int32)
            val = tr.value[idx, 0, :]
            self.values[pos:pos + len(idx)] = val / val.sum(axis=1, keepdims=True)
            pos += len(idx)

    def predict_proba(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.empty((len(X), _C), dtype=np.float64)
        for start in range(0, len(X), 64):
            z = X[start:start + 64]
            row = np.arange(len(z))[:, None]
            nodes = np.broadcast_to(self.roots, (len(z), len(self.roots)))
            for _ in range(self.depth):
                left = z[row, self.feature[nodes]] <= self.threshold[nodes]
                updated = np.where(left, self.left[nodes], self.right[nodes])
                if np.array_equal(updated, nodes):
                    break
                nodes = updated
            out[start:start + len(z)] = self.values[self.leaf_id[nodes]].mean(
                axis=1, dtype=np.float64
            )
        return out


def _kernel_numpy(d, kind):
    np.maximum(d, 0.0, out=d)
    np.sqrt(d, out=d)
    if kind == 0:
        return 0.65 * np.exp(-0.82 * d) + 0.35 * np.exp(-0.16 * d * d)
    if kind == 1:
        return (1.0 + 1.12 * d) * np.exp(-1.12 * d)
    if kind == 2:
        return 0.55 * np.exp(-0.68 * d) + 0.45 * np.exp(-0.19 * d * d)
    return (1.0 + 0.85 * d) * np.exp(-0.85 * d)


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        targets = _EYE[y]
        self.mean = targets.mean(axis=0)
        targets -= self.mean
        penalty = (0.055, 0.105, 0.085, 0.135)[self.kind]
        if torch.cuda.is_available():
            z = torch.as_tensor(self.X, device="cuda", dtype=torch.float64)
            norm = (z * z).sum(dim=1)
            K = torch.mm(z, z.T)
            K.mul_(-2.0).add_(norm[:, None]).add_(norm[None, :])
            K.clamp_min_(0.0).sqrt_()
            if self.kind in (0, 2):
                a, b, c = (
                    (0.82, 0.16, 0.65) if self.kind == 0
                    else (0.68, 0.19, 0.55)
                )
                other = K.square().mul_(-b).exp_().mul_(1.0 - c)
                K.mul_(-a).exp_().mul_(c).add_(other)
            else:
                K.mul_(1.12 if self.kind == 1 else 0.85)
                other = K.clone().neg_().exp_()
                K.add_(1.0).mul_(other)
            del other
            K.diagonal().fill_(1.0 + penalty)
            rhs = torch.as_tensor(targets, device="cuda", dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            del K
            coef = torch.cholesky_solve(rhs, L)
            self.coef = np.ascontiguousarray(coef.cpu().numpy())
            del L, coef, rhs, z, norm
        else:
            K = _kernel_numpy(cdist(self.X, self.X, "sqeuclidean"), self.kind)
            K.flat[::len(K) + 1] += penalty
            fact = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
            self.coef = cho_solve(fact, targets, check_finite=False)
        return self

    def predict(self, X):
        out = np.empty((len(X), _C), dtype=np.float64)
        for start in range(0, len(X), 128):
            z = X[start:start + 128]
            k = _kernel_numpy(cdist(z, self.X, "sqeuclidean"), self.kind)
            out[start:start + len(z)] = np.einsum(
                "ij,jk->ik", k, self.coef, optimize=False
            ) + self.mean
        return out


def _nearest(d, k):
    rows = np.arange(len(d))[:, None]
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    val = d[rows, idx]
    order = np.lexsort((idx, val), axis=1)
    return idx[rows, order], np.sqrt(np.maximum(val[rows, order], 0.0) + 1e-10)


def _neighbor_features(train, y, query):
    result = np.empty((len(query), _C, 13), dtype=np.float32)
    classes = [np.flatnonzero(y == c) for c in range(_C)]
    for start in range(0, len(query), 96):
        z = query[start:start + 96]
        d = cdist(z, train, "sqeuclidean")
        idx, ds = _nearest(d, 40)
        lab = _EYE[y[idx]]
        scale = np.maximum(ds[:, 7:8], 1e-5)
        out = result[start:start + len(z)]
        out[:, :, 0] = lab[:, 0]

        def vote(w):
            return np.einsum(
                "ij,ijk->ik", w, lab[:, :w.shape[1]], optimize=False
            ) / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)

        out[:, :, 1] = vote(1.0 / (ds[:, :5] + 0.15 * scale + 1e-6))
        out[:, :, 2] = vote(1.0 / (ds + 0.10 * scale + 1e-6) ** 2)
        out[:, :, 3] = vote(np.exp(-1.35 * ds / scale))
        out[:, :, 4] = lab[:, :16].mean(axis=1)
        out[:, :, 8] = vote(1.0 / (ds + 0.12 * scale + 1e-6) ** 4)
        out[:, :, 9] = vote(np.exp(-3.0 * (ds - ds[:, :1])))
        out[:, :, 10] = np.log1p(ds[:, :1])
        out[:, :, 11] = np.log1p(scale)
        out[:, :, 12] = np.log1p(ds[:, 31:32])

        for c, ids in enumerate(classes):
            dc = d[:, ids]
            small = np.partition(dc, 2, axis=1)[:, :3]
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
    def __init__(self, maximum):
        self.maximum = max(8000, int(maximum) + 350)
        self.radius = 274
        self.width = 2 * self.radius + 1
        self.table = np.zeros(
            (self.maximum + 1, self.width), dtype=np.uint64
        )
        self.lengths = []
        offsets = sorted(
            (i * i + j * j, i, j)
            for i in range(1, 10)
            for j in range(i + 1)
            if i * i + j * j <= 81
        )
        extent = int(math.ceil(self.maximum / 30.0)) + 10
        xx, yy = np.mgrid[-extent:extent + 1, -extent:extent + 1]
        xx = xx.ravel()
        yy = yy.ravel()
        dist = np.rint(30.0 * np.hypot(xx, yy)).astype(np.int32)
        keep = dist <= self.maximum
        xx, yy, dist = xx[keep], yy[keep], dist[keep]
        for bit, (d2, i, j) in enumerate(offsets):
            self.lengths.append(30.0 * math.sqrt(d2))
            shifted = np.rint(
                30.0 * np.hypot(xx + i, yy + j)
            ).astype(np.int32)
            delta = shifted - dist + self.radius
            self.table[dist, delta] |= np.uint64(1 << bit)
        self.lengths = np.asarray(self.lengths + [450.0], dtype=np.float64)
        self.byte_first = np.asarray(
            [(i & -i).bit_length() - 1 if i else 64 for i in range(256)],
            dtype=np.int16
        )
        self.byte_count = np.asarray(
            [int(i).bit_count() for i in range(256)], dtype=np.int16
        )

    def lookup(self, a, b):
        a = np.asarray(a, dtype=np.int32)
        b = np.asarray(b, dtype=np.int32)
        delta = b - a + self.radius
        valid = (
            (a >= 0) & (a <= self.maximum) &
            (delta >= 0) & (delta < self.width)
        )
        return np.where(
            valid,
            self.table[np.clip(a, 0, self.maximum),
                       np.clip(delta, 0, self.width - 1)],
            np.uint64(0)
        )

    def summarize(self, mask):
        data = np.ascontiguousarray(mask).view(np.uint8).reshape(mask.shape + (8,))
        count = self.byte_count[data].sum(axis=-1)
        first = np.min(
            self.byte_first[data] + 8 * np.arange(8, dtype=np.int16),
            axis=-1
        )
        return self.lengths[np.minimum(first, len(self.lengths) - 1)], count


def _pair_context(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    return np.column_stack((
        e, h, v, r, f, s, e - v,
        np.sin(ar) * np.sin(sr),
        np.cos(ar) * np.sin(sr),
        np.argmax(X[:, 10:14], axis=1),
        np.argmax(X[:, 14:], axis=1),
        m, n, t, np.tan(sr),
        np.sin(ar), np.cos(ar)
    ))


def _pair_candidates(qm, tm, exclude=None):
    distances = []
    for j in (0, 1, 2, 5):
        d = cdist(qm[j], tm[j], "sqeuclidean")
        if exclude is not None:
            d[np.arange(len(d)), exclude] = np.inf
        distances.append(d)
    composite = np.minimum(
        np.minimum(distances[0], distances[1] * 0.75),
        np.minimum(distances[2] * 0.85, distances[3] * 0.48)
    )
    idx, ds = _nearest(composite, 32)
    row = np.arange(len(idx))[:, None]
    measured = [np.sqrt(d[row, idx] + 1e-10) for d in distances]
    return idx, ds, measured


def _pair_matrix(q, t, idx, ds, measured, y, grid):
    a = q[:, None, :]
    b = t[idx]
    diff = a - b
    ad = np.abs(diff)
    de, dh, dv, dr, df, slope, dw = (ad[:, :, i] for i in range(7))
    dx = ad[:, :, 7]
    dy = ad[:, :, 8]
    aspect = np.hypot(ad[:, :, 15], ad[:, :, 16])
    terrain = np.hypot(dx, dy)
    same_w = ad[:, :, 9] == 0
    same_soil = ad[:, :, 10] == 0
    road_fire = np.hypot(dr, df)
    lower = np.maximum(np.maximum(dr, df), dh)
    total = np.sqrt(dr * dr + df * df + dh * dh)
    steepness = 0.5 * (a[:, :, 14] + b[:, :, 14])
    vert = de / (steepness + 0.08)
    water_delta = np.abs(diff[:, :, 0] - diff[:, :, 2])
    hydro_mask = grid.lookup(a[:, :, 1], b[:, :, 1])
    road_mask = grid.lookup(a[:, :, 3], b[:, :, 3])
    fire_mask = grid.lookup(a[:, :, 4], b[:, :, 4])
    rf = road_mask & fire_mask
    hf = hydro_mask & fire_mask
    hr = hydro_mask & road_mask
    all_mask = rf & hydro_mask
    two_mask = rf | hf | hr
    grid_all, count_all = grid.summarize(all_mask)
    grid_two, count_two = grid.summarize(two_mask)
    grid_rf, count_rf = grid.summarize(rf)
    grid_hf, count_hf = grid.summarize(hf)
    grid_hr, count_hr = grid.summarize(hr)

    cols = [
        ds, ds / (ds[:, 7:8] + 1e-5),
        *measured,
        de, dh, dv, dr, df, slope, dw,
        dx, dy, terrain, aspect, same_w, same_soil,
        ad[:, :, 11], ad[:, :, 12], ad[:, :, 13],
        road_fire, lower, total, vert,
        de / (lower + 30.0), dw / (lower + 30.0),
        water_delta, np.abs(de - dv),
        np.minimum(dr, df), np.abs(dr - df),
        np.maximum(dr, df), np.minimum(dh, np.minimum(dr, df)),
        grid_all, count_all, grid_two, count_two,
        grid_rf, count_rf, grid_hf, count_hf, grid_hr, count_hr,
        np.maximum(grid_all, vert), np.maximum(grid_two, vert),
        de / (grid_all + 1.0), de / (grid_two + 1.0),
        np.abs(de - steepness * grid_two),
        np.abs(de - steepness * grid_all),
        diff[:, :, 0], diff[:, :, 2], diff[:, :, 6],
        y[idx], b[:, :, 5], b[:, :, 2],
        np.broadcast_to(a[:, :, 5], ds.shape),
        np.broadcast_to(a[:, :, 2], ds.shape),
        np.broadcast_to(ds[:, :1], ds.shape),
        np.broadcast_to(ds[:, 7:8], ds.shape),
        np.broadcast_to(ds[:, 23:24], ds.shape),
        np.broadcast_to(np.arange(ds.shape[1]), ds.shape)
    ]
    return np.ascontiguousarray(
        np.stack(cols, axis=2).reshape(ds.size, len(cols)),
        dtype=np.float32
    )


def _pair_train(context, metrics, y, grid, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    parts = []
    labels = []
    weights = []
    for start in range(0, len(indices), 96):
        ids = indices[start:start + 96]
        qm = [z[ids] for z in metrics]
        idx, ds, measured = _pair_candidates(qm, metrics, ids)
        mat = _pair_matrix(
            context[ids], context, idx, ds, measured, y, grid
        )
        target = (y[ids, None] == y[idx]).ravel()
        rank = np.broadcast_to(np.arange(idx.shape[1]), idx.shape).ravel()
        keep = (rank < 12) | (rng.random(len(rank)) < 0.40)
        parts.append(mat[keep])
        labels.append(target[keep])
        weights.append((1.0 / np.sqrt(1.0 + rank[keep] / 6.0)))
    X = np.concatenate(parts)
    target = np.concatenate(labels)
    weight = np.concatenate(weights)
    del parts, labels, weights
    model = HistGradientBoostingClassifier(
        max_iter=135,
        learning_rate=0.075,
        max_leaf_nodes=19,
        min_samples_leaf=105,
        l2_regularization=4.0,
        max_features=0.78,
        max_bins=192,
        early_stopping=False,
        random_state=seed
    )
    model.fit(X, target, sample_weight=weight)
    return model


def _pair_predict(model, tq, tt, qm, tm, y, grid):
    features = np.empty((len(tq), _C, 15), dtype=np.float32)
    for start in range(0, len(tq), 96):
        q = tq[start:start + 96]
        block = [z[start:start + len(q)] for z in qm]
        idx, ds, measured = _pair_candidates(block, tm)
        mat = _pair_matrix(q, tt, idx, ds, measured, y, grid)
        p = model.predict_proba(mat)[:, 1].reshape(idx.shape)
        p = np.clip(p, 1e-5, 1.0 - 1e-5)
        lab = _EYE[y[idx]]
        scores = p[:, :, None] * lab
        top = np.partition(scores, -3, axis=1)[:, -3:, :]
        out = features[start:start + len(q)]
        out[:, :, 0] = top.max(axis=1)
        out[:, :, 1] = top.mean(axis=1)
        out[:, :, 2] = top.min(axis=1)
        out[:, :, 3] = _norm(scores.sum(axis=1))
        out[:, :, 4] = _norm((scores ** 3).sum(axis=1))
        odds = p / (1.0 - p + 0.035)
        out[:, :, 5] = _norm(np.einsum(
            "ij,ijk->ik", odds, lab, optimize=False
        ))
        out[:, :, 6] = _norm(np.einsum(
            "ij,ijk->ik", odds ** 2, lab, optimize=False
        ))
        out[:, :, 7] = np.einsum(
            "ij,ijk->ik", (p > 0.75).astype(np.float64), lab, optimize=False
        )
        out[:, :, 8] = np.einsum(
            "ij,ijk->ik", (p > 0.90).astype(np.float64), lab, optimize=False
        )
        out[:, :, 9] = np.max(
            np.where(lab > 0.0, p[:, :, None], 0.0), axis=1
        ) - p.max(axis=1, keepdims=True)
        out[:, :, 10] = lab[:, 0, :]
        out[:, :, 11] = p.max(axis=1, keepdims=True)
        out[:, :, 12] = np.log1p(ds[:, :1])
        out[:, :, 13] = np.log1p(ds[:, 7:8])
        out[:, :, 14] = np.log1p(ds[:, 23:24])
    return features


_FORESTS = (
    (0, True, "gini", 0.24, False),
    (1, True, "entropy", 0.22, False),
    (2, True, "gini", 0.38, False),
    (1, False, "gini", 0.20, True),
    (0, False, "entropy", 0.32, True),
    (4, True, "entropy", 0.45, False),
    (4, False, "gini", 0.35, True),
)

_KERNEL_METRICS = (4, 1, 6, 0)
_NEIGHBOR_METRICS = (0, 1, 2, 3, 5)
_NBASE = len(_FORESTS) + 2 + len(_KERNEL_METRICS)


def _fit_forest(spec, X, y, seed, final):
    _, extra, criterion, mf, bootstrap = spec
    cls = ExtraTreesClassifier if extra else RandomForestClassifier
    trees = (750 if extra else 540) if final else (300 if extra else 220)
    model = cls(
        n_estimators=trees,
        criterion=criterion,
        max_features=mf,
        min_samples_leaf=1,
        bootstrap=bootstrap,
        random_state=seed,
        n_jobs=1
    )
    model.fit(X, y)
    return model


def _fit_booster(X, y, seed, kind):
    if kind == 0:
        model = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=265,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=0.45,
            max_features=0.78,
            early_stopping=False,
            categorical_features=None,
            random_state=seed
        )
    else:
        cat = np.zeros(X.shape[1], dtype=bool)
        cat[-2:] = True
        model = HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=235,
            max_leaf_nodes=51,
            min_samples_leaf=9,
            l2_regularization=0.8,
            max_features=0.72,
            early_stopping=False,
            categorical_features=cat,
            random_state=seed
        )
    model.fit(X, y)
    return model


def _groups(base):
    return (
        base[:, :, :3].mean(axis=2),
        base[:, :, 3:5].mean(axis=2),
        base[:, :, 5:7].mean(axis=2),
        base[:, :, 7:9].mean(axis=2),
        base[:, :, 9:11].mean(axis=2),
        base[:, :, 11:13].mean(axis=2)
    )


def _reference(base, pair):
    extra, random, geographic, boost, ridge, spatial = _groups(base)
    return _norm(
        0.33 * _power(extra, 1.45) +
        0.21 * _power(random, 1.45) +
        0.12 * _power(geographic, 1.40) +
        0.20 * _power(boost, 0.70) +
        0.055 * ridge + 0.035 * spatial +
        0.05 * pair[:, :, 5]
    )


def _blend_inputs(base, neighbors, pair):
    extra, random, geo, boost, ridge, spatial = _groups(base)
    parts = [_power(base[:, :, i], 1.5) for i in range(7)]
    parts.extend(_power(base[:, :, i], 0.70) for i in range(7, 9))
    parts.extend(base[:, :, i] for i in range(9, 13))
    parts.extend((
        _power(extra, 2.0), _power(random, 2.0),
        _power(geo, 2.0), _power(boost, 0.48),
        _power(boost, 1.0), _reference(base, pair),
        _power(ridge, 1.4), _power(spatial, 1.4)
    ))
    for j in range(len(_NEIGHBOR_METRICS)):
        parts.append(_power(neighbors[:, :, j, 2], 1.15))
        parts.append(_power(neighbors[:, :, j, 8], 1.1))
    parts.extend((
        _norm(pair[:, :, 0]), _power(pair[:, :, 0], 3.5),
        pair[:, :, 4], pair[:, :, 5], pair[:, :, 6]
    ))
    return np.stack(parts, axis=2)


def _fit_blend(inputs, y):
    A = inputs.reshape(-1, inputs.shape[2]).astype(np.float64)
    b = _EYE[y].reshape(-1)
    k = A.shape[1]
    prior = np.zeros(k, dtype=np.float64)
    prior[:3] = 0.10
    prior[3:5] = 0.085
    prior[5:7] = 0.055
    prior[7:9] = 0.10
    prior[9:13] = 0.02
    prior[18] = 0.10
    prior[-2] = 0.04
    gram = A.T @ A
    rhs = A.T @ b
    penalty = 15.0
    gram += np.eye(k) * penalty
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


def _blend(inputs, weights):
    return np.einsum("ijk,k->ij", inputs, weights, optimize=False)


def _meta_features(base, neighbors, pair, context, raw):
    n = len(base)
    ref = _reference(base, pair)
    order = np.argsort(-ref, axis=1, kind="stable")
    top = order[:, 0]
    second = order[:, 1]
    cls = np.arange(_C)[None, :]
    rival = np.where(cls == top[:, None], second[:, None], top[:, None])
    features = []

    def add(z):
        features.append(np.broadcast_to(
            np.asarray(z, dtype=np.float32), (n, _C)
        ))

    def other(z):
        return np.take_along_axis(z, rival, axis=1)

    def relative(z, ratio=False):
        alt = other(z)
        add(z)
        add(z - alt)
        if ratio:
            add(np.log((z + 0.002) / (alt + 0.002)))

    relative(ref, True)
    add(other(ref))
    add(np.argsort(order, axis=1))
    add(cls)
    add(rival)
    add(np.minimum(cls, rival) * _C + np.maximum(cls, rival))

    groups = _groups(base)
    for z in groups:
        relative(z, True)
        add(other(z))

    for i in range(base.shape[2]):
        relative(base[:, :, i])

    for i in range(raw.shape[2]):
        relative(raw[:, :, i])

    add(base[:, :, :7].std(axis=2))
    add(base[:, :, 7:9].min(axis=2))
    add(base[:, :, 7:9].max(axis=2))
    add(base[:, :, :7].min(axis=2))
    add(base[:, :, :7].max(axis=2))
    add((np.argmax(base, axis=1)[:, None, :] == cls[:, :, None]).mean(axis=2))

    for j in range(neighbors.shape[2]):
        for k in range(13):
            z = neighbors[:, :, j, k]
            add(z)
            if k in (1, 2, 3, 5, 6, 7, 8, 9):
                add(z - other(z))

    for k in range(pair.shape[2]):
        z = pair[:, :, k]
        add(z)
        if k in (0, 1, 2, 3, 4, 5, 6, 7, 8):
            add(z - other(z))

    for k in (2, 8):
        votes = neighbors[:, :, :, k]
        relative(votes.mean(axis=2))
        add(votes.std(axis=2))
        add(votes.max(axis=2))
        add(votes.min(axis=2))

    relative(pair[:, :, 0] - ref)
    relative(pair[:, :, 5] - ref)
    relative(groups[2] - groups[0])
    relative(groups[3] - groups[0])

    for j in range(context.shape[1]):
        add(context[:, j:j + 1])

    add(ref.max(axis=1, keepdims=True))
    add(-(ref * np.log(ref + 1e-12)).sum(axis=1, keepdims=True))
    add(np.sort(ref, axis=1)[:, -2:-1])
    return np.ascontiguousarray(
        np.stack(features, axis=2).reshape(n * _C, -1),
        dtype=np.float32
    )


def _meta_model(seed, variant):
    settings = (
        (145, 0.063, 9, 65, 4.0, 0.65),
        (125, 0.068, 15, 85, 5.0, 0.49),
        (175, 0.052, 7, 55, 3.5, 0.78)
    )
    it, lr, leaves, count, reg, mf = settings[variant]
    return HistGradientBoostingClassifier(
        max_iter=it,
        learning_rate=lr,
        max_leaf_nodes=leaves,
        min_samples_leaf=count,
        l2_regularization=reg,
        max_features=mf,
        max_bins=192,
        early_stopping=False,
        random_state=seed
    )


def _meta_prob(model, X):
    return _norm(model.predict_proba(X)[:, 1].reshape(-1, _C))


def _duel_features(base, neighbors, pair, context, raw):
    ref = _reference(base, pair)
    order = np.argsort(-ref, axis=1, kind="stable")
    a = order[:, 0]
    b = order[:, 1]
    row = np.arange(len(a))
    features = []

    def add(z):
        features.append(np.asarray(z, dtype=np.float32))

    def compare(p, log=False):
        u = p[row, a]
        v = p[row, b]
        add(u)
        add(v)
        add(u - v)
        if log:
            add(np.log((u + 0.001) / (v + 0.001)))

    add(a)
    add(b)
    add(np.minimum(a, b) * _C + np.maximum(a, b))
    compare(ref, True)
    add(ref[row, order[:, 2]])
    for p in _groups(base):
        compare(p, True)
    for i in range(base.shape[2]):
        compare(base[:, :, i])
    for i in range(raw.shape[2]):
        compare(raw[:, :, i])
    for j in range(neighbors.shape[2]):
        for k in (0, 1, 2, 5, 6, 7, 8, 9):
            compare(neighbors[:, :, j, k])
        for k in (10, 11, 12):
            add(neighbors[:, 0, j, k])
    for k in range(10):
        compare(pair[:, :, k])
    for k in range(11, 15):
        add(pair[:, 0, k])
    for i in range(context.shape[1]):
        add(context[:, i])
    return np.ascontiguousarray(np.column_stack(features)), a, b


def _duel_model(seed, variant):
    return HistGradientBoostingClassifier(
        max_iter=105 if variant == 0 else 140,
        learning_rate=0.058 if variant == 0 else 0.045,
        max_leaf_nodes=7 if variant == 0 else 5,
        min_samples_leaf=75,
        l2_regularization=6.0,
        max_features=0.55 if variant == 0 else 0.73,
        max_bins=160,
        early_stopping=False,
        random_state=seed
    )


def _duel_adjust(p, a, b, prob):
    row = np.arange(len(p))
    result = p.copy()
    mass = p[row, a] + p[row, b]
    result[row, a] = mass * prob
    result[row, b] = mass * (1.0 - prob)
    return result


def _calibrated_weights(predictions, y):
    x = np.stack(predictions, axis=2)
    A = x.reshape(-1, x.shape[2])
    target = _EYE[y].ravel()
    prior = np.array([0.27, 0.54, 0.19], dtype=np.float64)
    G = A.T @ A + 25.0 * np.eye(3)
    h = A.T @ target + 25.0 * prior
    u = np.linalg.solve(G, h)
    v = np.linalg.solve(G, np.ones(3))
    weights = u + v * ((1.0 - u.sum()) / v.sum())
    weights = np.clip(weights, [0.08, 0.25, 0.03], [0.60, 0.85, 0.43])
    return weights / weights.sum()


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        seed = int(seed)
        n = len(X)
        features = _geometry(X)
        metrics = _metrics(X)
        pair_context = _pair_context(X)
        self.grid = _GridGeometry(np.max(X[:, [3, 5, 9]]))
        self.train_metrics = metrics
        self.train_context = pair_context
        self.train_y = y.copy()
        self.forests = []
        self.boosters = []
        self.kernels = []
        self.meta_models = []
        self.duel_models = []

        base = np.empty((n, _C, _NBASE), dtype=np.float64)
        raw = np.empty((n, _C, len(_KERNEL_METRICS)), dtype=np.float64)
        neighbors = np.empty(
            (n, _C, len(_NEIGHBOR_METRICS), 13), dtype=np.float32
        )
        pair = np.empty((n, _C, 15), dtype=np.float32)

        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(folds.split(X, y)):
            fs = seed + 1009 * (fold + 1)
            yt = y[tr]
            tm = tuple(z[tr] for z in metrics)
            qm = tuple(z[va] for z in metrics)

            for i, spec in enumerate(_FORESTS):
                z = features[spec[0]]
                model = _fit_forest(spec, z[tr], yt, fs + 37 * i, False)
                base[va, :, i] = model.predict_proba(z[va])
                del model

            for kind, feature_id in enumerate((1, 3)):
                z = features[feature_id]
                model = _fit_booster(z[tr], yt, fs + 303 + kind, kind)
                base[va, :, 7 + kind] = model.predict_proba(z[va])
                del model

            for kind, metric_id in enumerate(_KERNEL_METRICS):
                model = _KernelRidge(kind).fit(tm[metric_id], yt)
                z = model.predict(qm[metric_id])
                raw[va, :, kind] = z
                base[va, :, 9 + kind] = _softmax(5.2 * z)
                del model

            for j, metric_id in enumerate(_NEIGHBOR_METRICS):
                neighbors[va, :, j, :] = _neighbor_features(
                    tm[metric_id], yt, qm[metric_id]
                )

            pair_model = _pair_train(
                pair_context[tr], tm, yt, self.grid, fs + 501
            )
            pair[va] = _pair_predict(
                pair_model, pair_context[va], pair_context[tr],
                qm, tm, yt, self.grid
            )
            del pair_model, tm, qm

        blend_x = _blend_inputs(base, neighbors, pair)
        self.blend_weights = _fit_blend(blend_x, y)
        meta_x = _meta_features(base, neighbors, pair, features[5], raw)
        meta_y = (_EYE[y] > 0.5).astype(np.int64).ravel()
        duel_x, first, second = _duel_features(
            base, neighbors, pair, features[5], raw
        )
        eligible = (y == first) | (y == second)
        duel_y = (y == first).astype(np.int64)

        blend_oof = np.empty((n, _C), dtype=np.float64)
        meta_oof = np.zeros((n, _C), dtype=np.float64)
        duel_oof = np.zeros(n, dtype=np.float64)

        meta_folds = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=seed + 4127
        )
        for fold, (tr, va) in enumerate(meta_folds.split(X, y)):
            rows_tr = (tr[:, None] * _C + np.arange(_C)).ravel()
            rows_va = (va[:, None] * _C + np.arange(_C)).ravel()
            weights = _fit_blend(blend_x[tr], y[tr])
            blend_oof[va] = _blend(blend_x[va], weights)
            for variant in range(3):
                model = _meta_model(seed + 7001 + fold * 31 + variant, variant)
                model.fit(meta_x[rows_tr], meta_y[rows_tr])
                meta_oof[va] += _meta_prob(model, meta_x[rows_va]) / 3.0
                del model

            valid = tr[eligible[tr]]
            for variant in range(2):
                model = _duel_model(seed + 9001 + fold * 31 + variant, variant)
                model.fit(duel_x[valid], duel_y[valid])
                duel_oof[va] += 0.5 * model.predict_proba(duel_x[va])[:, 1]
                del model

        adjusted = _duel_adjust(meta_oof, first, second, duel_oof)
        self.weights = _calibrated_weights(
            (blend_oof, meta_oof, adjusted), y
        )

        for rep in range(2):
            for variant in range(3):
                model = _meta_model(seed + 12001 + 101 * rep + variant, variant)
                model.fit(meta_x, meta_y)
                self.meta_models.append(model)
            for variant in range(2):
                model = _duel_model(seed + 15001 + 101 * rep + variant, variant)
                model.fit(duel_x[eligible], duel_y[eligible])
                self.duel_models.append(model)

        del meta_x, meta_y, duel_x, duel_y, blend_x
        del base, neighbors, raw, pair, blend_oof, meta_oof, adjusted, duel_oof

        self.pair_model = _pair_train(
            pair_context, metrics, y, self.grid, seed + 18517
        )

        for i, spec in enumerate(_FORESTS):
            z = features[spec[0]]
            model = _fit_forest(spec, z, y, seed + 20011 + 97 * i, True)
            self.forests.append(_PackedForest(model))
            del model

        for kind, feature_id in enumerate((1, 3)):
            self.boosters.append(_fit_booster(
                features[feature_id], y, seed + 30011 + kind, kind
            ))

        for kind, metric_id in enumerate(_KERNEL_METRICS):
            self.kernels.append(_KernelRidge(kind).fit(metrics[metric_id], y))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _predict_block(self, X):
        features = _geometry(X)
        metrics = _metrics(X)
        context = _pair_context(X)
        n = len(X)
        base = np.empty((n, _C, _NBASE), dtype=np.float64)
        raw = np.empty((n, _C, len(_KERNEL_METRICS)), dtype=np.float64)
        neighbors = np.empty(
            (n, _C, len(_NEIGHBOR_METRICS), 13), dtype=np.float32
        )

        for i, (model, spec) in enumerate(zip(self.forests, _FORESTS)):
            base[:, :, i] = model.predict_proba(features[spec[0]])

        for kind, feature_id in enumerate((1, 3)):
            base[:, :, 7 + kind] = self.boosters[kind].predict_proba(
                features[feature_id]
            )

        for kind, metric_id in enumerate(_KERNEL_METRICS):
            z = self.kernels[kind].predict(metrics[metric_id])
            raw[:, :, kind] = z
            base[:, :, 9 + kind] = _softmax(5.2 * z)

        for j, metric_id in enumerate(_NEIGHBOR_METRICS):
            neighbors[:, :, j, :] = _neighbor_features(
                self.train_metrics[metric_id], self.train_y, metrics[metric_id]
            )

        pair = _pair_predict(
            self.pair_model, context, self.train_context,
            metrics, self.train_metrics, self.train_y, self.grid
        )
        blend = _blend(
            _blend_inputs(base, neighbors, pair), self.blend_weights
        )
        meta_x = _meta_features(base, neighbors, pair, features[5], raw)
        meta = np.zeros((n, _C), dtype=np.float64)
        for model in self.meta_models:
            meta += _meta_prob(model, meta_x)
        meta /= len(self.meta_models)

        duel_x, first, second = _duel_features(
            base, neighbors, pair, features[5], raw
        )
        duel = np.zeros(n, dtype=np.float64)
        for model in self.duel_models:
            duel += model.predict_proba(duel_x)[:, 1]
        duel /= len(self.duel_models)
        adjusted = _duel_adjust(meta, first, second, duel)
        scores = (
            self.weights[0] * blend +
            self.weights[1] * meta +
            self.weights[2] * adjusted
        )
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            result[start:start + 256] = self._predict_block(X[start:start + 256])
        return result
