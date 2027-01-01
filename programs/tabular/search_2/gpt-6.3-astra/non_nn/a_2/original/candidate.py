import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


def _cols(*args):
    return np.ascontiguousarray(np.column_stack(args), dtype=np.float32)


def _features(X):
    x = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, p, f = x[:, :10].T
    w = np.argmax(x[:, 10:14], axis=1)
    t = np.argmax(x[:, 14:54], axis=1)
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    cs = np.cos(ar)
    sn = np.sin(ar)
    east = sn * np.sin(sr)
    north = cs * np.sin(sr)
    water = e - v
    dh = np.hypot(h, v)
    av = np.abs(v)
    rf = r + f
    drf = r - f
    shade = (m + n + p) / 3.0
    contrast = m - p
    spread = np.maximum(np.maximum(m, n), p) - np.minimum(np.minimum(m, n), p)
    terrain = np.arctan2(v, h + 1.0)
    angle = (a + 180.0) % 360.0
    geo = _cols(
        e, h, v, r, f, s, m, n, p, w, t, east, north, water,
        sn * np.tan(sr), cs * np.tan(sr), a
    )
    raw = _cols(
        x, water, dh, rf, drf, h + r, h + f, r - h, f - h,
        angle, east, north, contrast, shade, av
    )
    compact = _cols(
        e, r, f, h, v, water, s, m, n, p, east, north, dh,
        rf, drf, w, t, x[:, 10:14]
    )
    rich = _cols(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, e + v, dh, terrain, np.abs(terrain), av,
        cs, sn, east, north, angle, shade, contrast, spread,
        m - n, n - p, m + p, m + n, n + p,
        rf, drf, np.abs(drf), r + h, f + h, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h), (r + f + h) / 3.0,
        np.hypot(r, f), e - 0.15 * h, e + 0.15 * h,
        e - 0.1 * r, e + 0.1 * r, e - 0.1 * f, e + 0.1 * f,
        e - 2.0 * s, e + 2.0 * s, h * east, h * north,
        v - h * np.tan(sr), v + h * np.tan(sr)
    )
    projected = _cols(
        e, e, r, f, h, v, water, dh, s, east, north, m, n, p,
        contrast, w, t, x[:, 10:14], x[:, 14:54],
        rf, drf, r + h, r - h, f + h, f - h,
        e + 0.25 * r, e - 0.25 * r, e + 0.25 * f, e - 0.25 * f,
        e + 0.25 * h, e - 0.25 * h, e + 0.12 * rf, e - 0.12 * rf,
        e + 0.12 * drf, e - 0.12 * drf,
        r + 0.5 * f, r - 0.5 * f, f + 0.5 * r, f - 0.5 * r,
        water + 0.15 * r, water - 0.15 * r,
        water + 0.15 * f, water - 0.15 * f
    )
    boost = _cols(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, dh, av, terrain, east, north, cs, sn, angle,
        shade, contrast, spread, rf, drf, h + r, h + f, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        e + 0.15 * r, e - 0.15 * r, e + 0.15 * f, e - 0.15 * f
    )
    spatial = _cols(
        e, e, h, v, r, r, f, f, water, w, t, x[:, 10:14],
        x[:, 14:54], s, east, north, rf, drf,
        h + r, h - r, h + f, h - f,
        r + 2.0 * f, r - 2.0 * f, f + 2.0 * r, f - 2.0 * r,
        e + 0.18 * r, e - 0.18 * r,
        e + 0.18 * f, e - 0.18 * f,
        water + 0.25 * h, water - 0.25 * h,
        np.minimum(r, f), np.maximum(r, f),
        np.hypot(r, f), dh
    )
    return geo, (raw, compact, rich, projected, boost, spatial)


def _forest_prob(model, X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    result = np.zeros((len(X), 7), dtype=np.float64)
    for tree in model.estimators_:
        result += tree.tree_.predict(X).reshape(len(X), 7)
    return result / len(model.estimators_)


def _models(seed, final):
    scale = 2 if final else 1
    specs = (
        (0, ExtraTreesClassifier, 350, 0.24, "gini", 11),
        (1, ExtraTreesClassifier, 320, 0.58, "entropy", 23),
        (2, RandomForestClassifier, 300, 0.19, "gini", 37),
        (3, ExtraTreesClassifier, 350, 0.30, "gini", 41),
        (5, ExtraTreesClassifier, 320, 0.42, "entropy", 47),
    )
    for j, cls, count, fraction, criterion, offset in specs:
        yield j, cls(
            n_estimators=count * scale, max_features=fraction,
            criterion=criterion, min_samples_leaf=1,
            random_state=seed + offset, n_jobs=1
        )
    for j, rate, iterations, leaves, minimum, l2, fraction, offset in (
        (4, 0.103, 340, 31, 10, 0.18, 0.80, 53),
        (1, 0.085, 390, 23, 13, 0.35, 0.88, 67),
        (5, 0.095, 310, 31, 12, 0.5, 0.73, 79),
    ):
        yield j, HistGradientBoostingClassifier(
            learning_rate=rate, max_iter=iterations,
            max_leaf_nodes=leaves, min_samples_leaf=minimum,
            l2_regularization=l2, max_features=fraction,
            early_stopping=False, random_state=seed + offset
        )


def _prob(model, X):
    if isinstance(model, HistGradientBoostingClassifier):
        return model.predict_proba(X)
    return _forest_prob(model, X)


def _parts(q, ref):
    def sq(i):
        z = q[:, i, None] - ref[None, :, i]
        return z * z

    return (
        sq(0), sq(1), sq(2), sq(3) + sq(4), sq(5),
        sq(6) + sq(7) + sq(8),
        (q[:, 9, None] != ref[None, :, 9]).astype(np.float32),
        (q[:, 10, None] != ref[None, :, 10]).astype(np.float32),
        sq(11) + sq(12), sq(13)
    )


def _distances(parts):
    e, h, v, g, s, l, w, t, o, z = parts
    yield g + 9 * e + 0.45 * h + 2.25 * v + 10 * s + 0.40 * l + 10000 * t + 4000000 * w
    yield g + 3.24 * e + 0.20 * h + 0.50 * v + 2 * s + 0.05 * l + 900 * t + 4000000 * w
    yield g + 25 * e + h + 4 * v + 16 * s + 0.75 * l + 22500 * t + 6250000 * w
    yield g + 7 * e + 0.45 * h + 1.5 * v + 12 * s + 0.30 * l + 90000 * t + 6250000 * w
    yield g + 4 * e + 3 * z + 0.65 * h + 4 * s + 3000 * o + 6400 * t + 4000000 * w
    yield 0.25 * g + 10 * e + 1.2 * h + 4 * v + 30 * s + 1.5 * l + 25000 * t + 4000000 * w
    yield g + 5 * e + 0.9 * h + 0.8 * v + 0.04 * l + 300 * t + 4000000 * w
    yield g + 12 * e + 1.5 * z + 0.25 * h + 5 * s + 0.15 * l + 1600 * t + 4000000 * w


def _nearest(d, k):
    k = min(k, d.shape[1])
    ids = np.argpartition(d, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(d, ids, axis=1)
    order = np.lexsort((ids, values), axis=1)
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(values, order, axis=1)


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-25)


def _class_sum(weights, labels):
    return np.column_stack([
        (weights * (labels == c)).sum(axis=1) for c in range(7)
    ])


def _pair_ids(ds):
    ids = np.concatenate([
        _nearest(d, k)[0] for d, k in zip(ds, (32, 18, 14, 10))
    ], axis=1)
    ids.sort(axis=1)
    valid = np.ones_like(ids, dtype=bool)
    valid[:, 1:] = ids[:, 1:] != ids[:, :-1]
    return ids, valid


class _Grid:
    def __init__(self, geo):
        self.limit = 330
        self.width = 2 * self.limit + 1
        self.maximum = int(np.max(geo[:, [1, 3, 4]])) + 400
        offsets = sorted(
            (i * i + j * j, i, j)
            for i in range(1, 12) for j in range(i + 1)
            if i * i + j * j <= 121
        )
        self.offsets = offsets[:64]
        self.length = np.array(
            [30.0 * np.sqrt(k) for k, _, _ in self.offsets],
            dtype=np.float32
        )
        size = self.maximum // 30 + 14
        x, y = np.tril_indices(size + 1)
        rad = 30.0 * np.sqrt(x * x + y * y)
        observed = geo[:, [1, 3, 4]].astype(np.int32).ravel()
        floor_values = np.floor(rad + 1e-8).astype(np.int32)
        round_values = np.rint(rad).astype(np.int32)
        self.rounded = np.isin(observed, round_values).sum() > np.isin(observed, floor_values).sum()
        base = round_values if self.rounded else floor_values
        keep = base <= self.maximum
        x, y, base = x[keep], y[keep], base[keep]
        self.table = np.zeros((self.maximum + 1, self.width), dtype=np.uint64)
        for k, (_, i, j) in enumerate(self.offsets):
            bit = np.uint64(1) << np.uint64(k)
            directions = {
                (u * sx, v * sy)
                for u, v in ((i, j), (j, i))
                for sx in (-1, 1) for sy in (-1, 1)
            }
            for dx, dy in directions:
                rad = 30.0 * np.sqrt((x + dx) ** 2 + (y + dy) ** 2)
                other = (np.rint(rad) if self.rounded else np.floor(rad + 1e-8)).astype(np.int32)
                delta = other - base
                ok = (np.abs(delta) <= self.limit) & (other <= self.maximum)
                self.table[base[ok], delta[ok] + self.limit] |= bit
        self.counts = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)
        self.first = np.array(
            [(i & -i).bit_length() - 1 if i else 64 for i in range(256)],
            dtype=np.int32
        )
        self.extended_length = np.r_[self.length, np.float32(480)]

    def lookup(self, a, b):
        a = a.astype(np.int32)
        b = b.astype(np.int32)
        d = b - a
        ok = (np.abs(d) <= self.limit) & (a >= 0) & (a <= self.maximum)
        return np.where(
            ok,
            self.table[np.clip(a, 0, self.maximum), np.clip(d, -self.limit, self.limit) + self.limit],
            np.uint64(0)
        )

    def summarize(self, masks):
        shape = masks.shape
        byte = np.ascontiguousarray(masks).view(np.uint8).reshape(-1, 8)
        counts = self.counts[byte].sum(axis=1).reshape(shape)
        idx = np.min(self.first[byte] + 8 * np.arange(8), axis=1)
        lengths = self.extended_length[np.minimum(idx, len(self.length))].reshape(shape)
        return lengths, counts

    def features(self, a, b, e, common, water):
        road = self.lookup(a[:, :, 3], b[:, :, 3])
        fire = self.lookup(a[:, :, 4], b[:, :, 4])
        hydro = self.lookup(a[:, :, 1], b[:, :, 1])
        rf = road & fire
        rh = road & hydro
        fh = fire & hydro
        allthree = rf & hydro
        two = rf | rh | fh
        drf, crf = self.summarize(rf)
        dtwo, ctwo = self.summarize(two)
        dall, call = self.summarize(allthree)
        drh, _ = self.summarize(rh)
        dfh, _ = self.summarize(fh)
        reliable = np.where(water <= 1, allthree, rf)
        best, count = self.summarize(reliable)
        dx = 0.5 * (a[:, :, 14] + b[:, :, 14])
        dy = 0.5 * (a[:, :, 15] + b[:, :, 15])
        discrepancy = np.full(e.shape, 100.0, dtype=np.float32)
        match = np.full(e.shape, 650.0, dtype=np.float32)
        idx = np.flatnonzero(reliable.ravel())
        remaining = reliable.ravel()[idx].copy()
        flat_e = e.ravel()
        flat_x = dx.ravel()
        flat_y = dy.ravel()
        while len(idx):
            low = remaining & (np.uint64(0) - remaining)
            k = np.frexp(low.astype(np.float64))[1] - 1
            ii = np.array([v[1] for v in self.offsets], dtype=np.float32)[k] * 30
            jj = np.array([v[2] for v in self.offsets], dtype=np.float32)[k] * 30
            xx = flat_x[idx]
            yy = flat_y[idx]
            ee = flat_e[idx]
            err = np.minimum.reduce((
                np.abs(ee - np.abs(ii * xx + jj * yy)),
                np.abs(ee - np.abs(ii * xx - jj * yy)),
                np.abs(ee - np.abs(jj * xx + ii * yy)),
                np.abs(ee - np.abs(jj * xx - ii * yy))
            ))
            cost = self.length[k] + 5.0 * err
            discrepancy.ravel()[idx] = np.minimum(discrepancy.ravel()[idx], err)
            match.ravel()[idx] = np.minimum(match.ravel()[idx], cost)
            remaining ^= low
            keep = remaining != 0
            remaining = remaining[keep]
            idx = idx[keep]
        return (
            drf, crf, dtwo, ctwo, dall, call, drh, dfh,
            best, count, discrepancy, match,
            drf - common, dtwo - common,
            (dall < 450) & (water <= 1),
            e / (best + 10.0)
        )


def _pair_features(q, ref, ids, grid):
    a = q[:, None, :]
    b = ref[ids]
    delta = np.abs(a - b)
    e, h, v, r, f, s, m, n, p = [delta[:, :, i] for i in range(9)]
    wild = delta[:, :, 9] != 0
    soil = delta[:, :, 10] != 0
    orient = np.hypot(delta[:, :, 11], delta[:, :, 12])
    water = delta[:, :, 13]
    planar = np.hypot(r, f)
    light = np.sqrt(m * m + n * n + p * p)
    distance = np.sqrt(
        planar ** 2 + 9 * e ** 2 + 0.45 * h ** 2 + 2.25 * v ** 2
        + 10 * s ** 2 + 0.40 * light ** 2
    )
    sm = 0.5 * (a[:, :, 5] + b[:, :, 5])
    sx = np.maximum(a[:, :, 5], b[:, :, 5])
    common = np.maximum(np.maximum(r, f), h)
    avg_h = 0.5 * (a[:, :, 1] + b[:, :, 1])
    avg_v = 0.5 * (np.abs(a[:, :, 2]) + np.abs(b[:, :, 2]))
    sign_v = (a[:, :, 2] < 0) != (b[:, :, 2] < 0)
    tan_s = np.tan(np.deg2rad(np.minimum(sm, 70.0)))
    aspect = np.minimum(delta[:, :, 16], 360.0 - delta[:, :, 16])
    components = (
        e, h, v, r, f, s, m, n, p, wild, soil, orient, water,
        planar, light, distance, sm, sx, common,
        e / (common + 30.0), e / (10.0 + common * tan_s),
        avg_h, np.minimum(a[:, :, 1], b[:, :, 1]), avg_v, sign_v,
        r == 0, f == 0, h == 0, np.minimum(r, f), np.maximum(r, f),
        np.abs(r - f), np.abs(e - water), e / (planar + 25.0),
        h / (planar + 25.0), np.maximum(common, 3 * e),
        np.sqrt(planar ** 2 + 4 * e ** 2 + 0.25 * h ** 2),
        np.sqrt(planar ** 2 + 16 * e ** 2 + h ** 2),
        np.maximum(e - common * tan_s, 0),
        np.sqrt(planar ** 2 + 4 * e ** 2 + 3 * water ** 2 + h ** 2),
        water == 0, water <= 2, aspect,
        np.abs(h - r), np.abs(h - f),
        np.maximum(np.maximum(r, f), h) - np.minimum(np.minimum(r, f), h),
        np.abs(a[:, :, 14] - b[:, :, 14]) + np.abs(a[:, :, 15] - b[:, :, 15]),
        np.minimum(a[:, :, 3], b[:, :, 3]),
        np.minimum(a[:, :, 4], b[:, :, 4]),
    ) + grid.features(a, b, e, common, water)
    return np.ascontiguousarray(
        np.stack(components, axis=2).reshape(-1, len(components)),
        dtype=np.float32
    )


def _fit_pair(ref, y, grid, seed):
    features = []
    targets = []
    density = np.empty((len(y), 7), dtype=np.float32)
    for start in range(0, len(ref), 96):
        stop = min(start + 96, len(ref))
        q = ref[start:stop]
        parts = _parts(q, ref)
        iterator = _distances(parts)
        ds = [next(iterator) for _ in range(4)]
        rows = np.arange(len(q))
        cols = np.arange(start, stop)
        for d in ds:
            d[rows, cols] = np.inf
        ids, mask = _pair_ids(ds)
        pf = _pair_features(q, ref, ids, grid)
        features.append(pf[mask.ravel()])
        targets.append((y[start:stop, None] == y[ids])[mask])
        nn, dd = _nearest(ds[0], 32)
        same = y[nn] == y[start:stop, None]
        dd = np.sqrt(dd + 1.0)
        density[start:stop] = _cols(
            dd[:, 0], dd[:, 3], dd[:, 11],
            same[:, :4].mean(axis=1), same[:, :12].mean(axis=1),
            np.min(np.where(same, dd, 3000.0), axis=1),
            np.min(np.where(~same, dd, 3000.0), axis=1)
        )
        del parts, iterator, ds, pf
    xp = np.concatenate(features)
    yp = np.concatenate(targets)
    del features, targets
    model = HistGradientBoostingClassifier(
        learning_rate=0.075, max_iter=165, max_leaf_nodes=19,
        min_samples_leaf=110, l2_regularization=6.0,
        max_features=0.80, early_stopping=False, random_state=seed + 101
    )
    model.fit(xp, yp)
    return model, density


def _kernels(parts):
    e, h, v, g, s, l, w, t, o, z = parts
    same = 1.0 - w
    d1 = np.sqrt(g + 7 * e + 0.55 * h + 1.7 * v + 5 * s + 0.18 * l)
    d2 = np.sqrt(g + 3 * e + 0.32 * h + 0.6 * v + 0.035 * l)
    d3 = np.sqrt(g + 14 * e + 0.85 * h + 2.0 * z + 10 * s + 0.45 * l)
    yield same * (1.0 - 0.23 * t) * (
        0.72 * np.exp(-d1 / 190.0) + 0.28 * np.exp(-d1 / 650.0)
    )
    yield same * (1.0 - 0.10 * t) * (
        0.68 * np.exp(-d2 / 145.0) + 0.32 * np.exp(-d2 / 460.0)
    )
    yield same * (1.0 - 0.47 * t) * (
        0.60 * np.exp(-d3 / 260.0) + 0.40 * np.exp(-d3 / 900.0)
    )
    yield same * (
        0.52 * (1.0 - 0.35 * t) * np.exp(-d1 / 280.0)
        + 0.30 * np.exp(-d2 / 95.0)
        + 0.18 * (1.0 - 0.65 * t) * np.exp(
            -np.sqrt(12 * e + h + 3 * v + 20 * s + l + 0.09 * g) / 360.0
        )
    )


def _fit_kernels(ref, y):
    n = len(ref)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = np.eye(7, dtype=np.float64)[y]
    prior = targets.mean(axis=0)
    target = torch.as_tensor(targets - prior, dtype=torch.float64, device=device)
    coefficients = []
    if device.type == "cuda":
        matrices = [
            torch.empty((n, n), dtype=torch.float64, device=device)
            for _ in range(4)
        ]
        for start in range(0, n, 96):
            stop = min(start + 96, n)
            parts = _parts(ref[start:stop], ref)
            for matrix, kernel in zip(matrices, _kernels(parts)):
                matrix[start:stop].copy_(torch.from_numpy(kernel))
            del parts
        for matrix, reg in zip(matrices, (0.105, 0.065, 0.16, 0.055)):
            matrix.diagonal().add_(reg)
            factor = torch.linalg.cholesky(matrix)
            solution = torch.cholesky_solve(target, factor)
            coefficients.append(solution.cpu().numpy().copy())
            del factor, solution
        del matrices, matrix
    else:
        for j, reg in enumerate((0.105, 0.065, 0.16, 0.055)):
            matrix = torch.empty((n, n), dtype=torch.float64)
            for start in range(0, n, 96):
                stop = min(start + 96, n)
                parts = _parts(ref[start:stop], ref)
                for k, kernel in enumerate(_kernels(parts)):
                    if k == j:
                        matrix[start:stop].copy_(torch.from_numpy(kernel))
                        break
            matrix.diagonal().add_(reg)
            factor = torch.linalg.cholesky(matrix)
            coefficients.append(torch.cholesky_solve(target, factor).numpy().copy())
            del factor, matrix
    return coefficients, prior


def _strongest_other(p):
    best = np.max(p, axis=1, keepdims=True)
    second = np.partition(p, -2, axis=1)[:, -2, None]
    return np.where(p == best, second, best)


def _neighbors(q, ref, y, pair_model, density, grid, kernel_fit):
    coefficients, prior = kernel_fit
    chunks = []
    class_indices = [np.flatnonzero(y == c) for c in range(7)]
    for start in range(0, len(q), 80):
        query = q[start:start + 80]
        parts = _parts(query, ref)
        out = []
        kp = []
        fd = []
        first = []
        for j, d in enumerate(_distances(parts)):
            if j < 4:
                first.append(d)
            distances = []
            closest = []
            for indices in class_indices:
                ids, values = _nearest(d[:, indices], 12)
                distances.append(np.sqrt(values + 1.0))
                closest.append(indices[ids[:, 0]])
            near = np.stack(distances, axis=1).astype(np.float64)
            closest = np.column_stack(closest)
            d1, d3, d8 = near[:, :, 0], near[:, :, 2], near[:, :, 7]
            fd.append(d1)
            scale = np.maximum(d1.min(axis=1, keepdims=True), 18.0)
            local = np.maximum(d3.min(axis=1, keepdims=True), 35.0)
            prob = _normalize(((near + 12.0) ** -3.5).sum(axis=2))
            kernel = np.exp(-np.minimum((near / (local[:, :, None] * 0.93)) ** 2, 65.0))
            kprob = _normalize(kernel.sum(axis=2))
            kp.append(prob)
            out.extend((
                prob, kprob, np.log1p(d1), np.log1p(d1 / scale),
                np.log1p(d3 / local), np.log1p(d8 / local)
            ))
            if j < 4:
                out.extend((
                    np.log1p(d3), np.log1p(d8),
                    np.log1p(near[:, :, 1] / d1),
                    np.log1p(near[:, :, 4] / d1),
                    np.log((d1 + 10) / (-_strongest_other(-d1) + 10))
                ))
            if j < 2:
                other = ref[closest]
                diff = np.abs(query[:, None, :] - other)
                out.extend((
                    diff[:, :, 0], diff[:, :, 1], diff[:, :, 2],
                    np.hypot(diff[:, :, 3], diff[:, :, 4]),
                    diff[:, :, 5], diff[:, :, 9] != 0,
                    diff[:, :, 10] != 0, diff[:, :, 13]
                ))
                dens = density[closest]
                out.extend((
                    dens[:, :, 3], dens[:, :, 4],
                    d1 / (dens[:, :, 0] + 15.0),
                    d1 / (dens[:, :, 1] + 15.0),
                    d1 / (dens[:, :, 5] + 15.0),
                    d1 / (dens[:, :, 6] + 15.0),
                    np.log1p(dens[:, :, 5]),
                    np.log1p(dens[:, :, 6])
                ))
            if j == 0:
                global_ids, global_dist = _nearest(d, 40)
                global_labels = y[global_ids]
                for k in (1, 3, 5, 11, 21, 40):
                    out.append(_class_sum(
                        np.ones((len(query), k), dtype=np.float64),
                        global_labels[:, :k]
                    ) / k)
                gd = np.sqrt(global_dist.astype(np.float64) + 1.0)
                for power in (1.5, 5.0):
                    out.append(_normalize(_class_sum((gd + 10.0) ** -power, global_labels)))
                for k in (5, 15, 40):
                    weights = (gd[:, :k] + 15.0) ** -2.5
                    purity = density[global_ids[:, :k], 4]
                    out.append(_normalize(_class_sum(
                        weights * (0.15 + purity), global_labels[:, :k]
                    )))
                    out.append(_normalize(_class_sum(
                        weights / (0.3 + purity), global_labels[:, :k]
                    )))

        ids, valid = _pair_ids(first)
        pair_x = _pair_features(query, ref, ids, grid)
        pair_p = pair_model.predict_proba(pair_x)[:, 1].reshape(ids.shape)
        pair_p = np.clip(pair_p, 0.003, 0.997)
        pair_y = y[ids]
        odds = pair_p / (1.0 - pair_p)
        votes = []
        for power in (1.0, 2.0, 3.5):
            vote = _normalize(_class_sum((odds ** power) * valid, pair_y))
            votes.append(vote)
            out.append(vote)
        for weight in (
            (0.15 + density[ids, 4]),
            1.0 / (0.3 + density[ids, 4]),
            np.minimum(2.5, (density[ids, 1] + 20.0) / 140.0),
        ):
            out.append(_normalize(_class_sum(odds ** 2 * weight * valid, pair_y)))
        sorted_scores = []
        best_ids = []
        for c in range(7):
            scores = np.where((pair_y == c) & valid, pair_p, 0.0)
            sorted_scores.append(np.sort(scores, axis=1)[:, -5:])
            best_ids.append(np.argmax(scores, axis=1))
        sorted_scores = np.stack(sorted_scores, axis=1)
        best_ids = np.column_stack(best_ids)
        best = sorted_scores[:, :, -1]
        out.extend((
            best, sorted_scores[:, :, -2], sorted_scores[:, :, -3],
            sorted_scores[:, :, -5], sorted_scores.mean(axis=2),
            best - _strongest_other(best),
            best - sorted_scores[:, :, -2]
        ))
        for cutoff in (0.50, 0.70, 0.85, 0.93):
            out.append(_class_sum(((pair_p >= cutoff) & valid).astype(np.float64), pair_y))
        pair_cube = pair_x.reshape(len(query), ids.shape[1], -1)
        rows = np.arange(len(query))[:, None]
        bp = pair_cube[rows, best_ids]
        for j in (0, 1, 2, 12, 13, 15, 18, -16, -14, -12, -8, -6, -5):
            out.append(np.where(best > 0, bp[:, :, j], -1.0))
        for j in (-16, -14, -12, -5):
            grid_dist = pair_cube[:, :, j]
            for threshold in (65.0, 135.0):
                weight = valid * (grid_dist <= threshold) * pair_p ** 3
                out.append(_class_sum(weight, pair_y))
        kp = np.stack(kp, axis=2)
        fd = np.stack(fd, axis=2)
        out.extend((
            kp.mean(axis=2), kp.std(axis=2), kp.max(axis=2), kp.min(axis=2),
            np.mean(np.stack(votes, axis=2), axis=2),
            np.mean(fd == fd.min(axis=1, keepdims=True), axis=2)
        ))
        kr = []
        for kernel, coef in zip(_kernels(parts), coefficients):
            result = np.einsum("ij,jk->ik", kernel, coef, optimize=False) + prior
            result = np.round(result, 7)
            kr.append(result)
            out.extend((
                result, result - _strongest_other(result),
                _normalize(np.maximum(result, 0.001))
            ))
        kr = np.stack(kr, axis=2)
        km = kr.mean(axis=2)
        out.extend((
            km, km - _strongest_other(km), kr.std(axis=2),
            kr.min(axis=2), kr.max(axis=2),
            km - kp.mean(axis=2), km - votes[1]
        ))
        chunks.append(np.ascontiguousarray(np.stack(out, axis=2), dtype=np.float32))
        del parts, first, d, pair_x, pair_cube
    return np.concatenate(chunks, axis=0)


def _meta_features(geo, predictions, neighbors):
    base = np.stack(predictions, axis=2).astype(np.float64)
    forest = base[:, :, :5].mean(axis=2)
    boost = base[:, :, 5:].mean(axis=2)
    average = 0.73 * forest + 0.27 * boost
    out = []
    for p in predictions:
        other = _strongest_other(p)
        out.extend((p, p - other, np.log((p + 0.002) / (other + 0.002))))
    out.extend((
        forest, boost, average, base.std(axis=2), base.max(axis=2),
        base.min(axis=2), forest - boost,
        forest - _strongest_other(forest), boost - _strongest_other(boost),
        average - _strongest_other(average),
        np.log((average + 0.001) / (_strongest_other(average) + 0.001)),
        np.mean(base == base.max(axis=1, keepdims=True), axis=2),
        np.sum(average[:, :, None] < average[:, None, :], axis=2)
    ))
    km = neighbors[:, :, -7].astype(np.float64)
    knn = neighbors[:, :, 0].astype(np.float64)
    blend = 0.45 * average + 0.35 * km + 0.20 * knn
    out.extend((
        km - average, knn - average, blend, blend - _strongest_other(blend),
        np.maximum(km, 0) * average, knn * average
    ))
    classes = np.arange(7)
    competitor = np.argmax(
        average[:, None, :] - 2.0 * np.eye(7)[None, :, :], axis=2
    )
    rows = np.arange(len(geo))[:, None]
    out.extend((
        competitor, km[rows, competitor], knn[rows, competitor],
        km - km[rows, competitor], knn - knn[rows, competitor],
        forest[rows, competitor], boost[rows, competitor]
    ))
    context = _cols(
        geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3], geo[:, 4],
        geo[:, 5], geo[:, 9], geo[:, 10], geo[:, 13],
        average.max(axis=1), forest.max(axis=1), boost.max(axis=1),
        np.sum(average * average, axis=1),
        -np.sum(average * np.log(average + 1e-12), axis=1),
        knn.max(axis=1), km.max(axis=1),
        np.argmax(average, axis=1), np.argmax(km, axis=1),
        np.sum(np.abs(km - average), axis=1),
        np.sum(np.abs(knn - average), axis=1)
    )
    transforms = [
        np.stack(out, axis=2), neighbors,
        np.broadcast_to(context[:, None, :], (len(geo), 7, context.shape[1])),
        np.broadcast_to(classes[None, :, None], (len(geo), 7, 1)),
        np.broadcast_to(np.eye(7, dtype=np.float32)[None, :, :], (len(geo), 7, 7)),
        np.eye(7, dtype=np.float32)[competitor]
    ]
    result = np.concatenate(transforms, axis=2)
    return np.ascontiguousarray(result.reshape(len(geo) * 7, -1), dtype=np.float32), average


class Classifier:
    def __init__(self):
        self.models = []
        self.meta = []

    def fit(self, X_train, y_train, seed):
        seed = int(seed)
        with _get_threadpool_controller().limit(limits=1):
            torch.set_num_threads(1)
            y = np.asarray(y_train, dtype=np.int64).reshape(-1)
            geo, features = _features(X_train)
            self.grid = _Grid(geo)
            splitter = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed)
            meta_x = None
            for fold, (train, valid) in enumerate(splitter.split(geo, y)):
                fold_seed = seed + 1009 * (fold + 1)
                predictions = []
                for j, model in _models(fold_seed, False):
                    model.fit(features[j][train], y[train])
                    predictions.append(_prob(model, features[j][valid]))
                    del model
                ref = geo[train]
                labels = y[train]
                pair, density = _fit_pair(ref, labels, self.grid, fold_seed)
                kernel_fit = _fit_kernels(ref, labels)
                neighbors = _neighbors(
                    geo[valid], ref, labels, pair, density, self.grid, kernel_fit
                )
                fold_x, _ = _meta_features(geo[valid], predictions, neighbors)
                if meta_x is None:
                    meta_x = np.empty((len(y), 7, fold_x.shape[1]), dtype=np.float32)
                meta_x[valid] = fold_x.reshape(len(valid), 7, -1)
                del pair, density, kernel_fit, neighbors, fold_x, predictions

            meta_x = meta_x.reshape(len(y) * 7, -1)
            meta_y = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
            self.meta = []
            settings = (
                (13, 0.050, 175, 65, 5.0, 0.54),
                (23, 0.043, 185, 85, 8.0, 0.68),
                (9, 0.060, 165, 55, 4.0, 0.80),
                (15, 0.045, 190, 75, 6.0, 0.42),
                (7, 0.065, 155, 80, 5.0, 0.65),
            )
            for i, (leaves, rate, iters, minimum, l2, fraction) in enumerate(settings):
                model = HistGradientBoostingClassifier(
                    max_leaf_nodes=leaves, learning_rate=rate,
                    max_iter=iters, min_samples_leaf=minimum,
                    l2_regularization=l2, max_features=fraction,
                    early_stopping=False, random_state=seed + 701 + i * 31
                )
                model.fit(meta_x, meta_y)
                self.meta.append(model)
            del meta_x, meta_y

            self.ref = geo
            self.y = y.copy()
            self.pair, self.density = _fit_pair(geo, y, self.grid, seed + 9001)
            self.kernel_fit = _fit_kernels(geo, y)
            self.models = []
            for j, model in _models(seed + 12007, True):
                model.fit(features[j], y)
                self.models.append((j, model))
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            geo, features = _features(X)
            predictions = [_prob(model, features[j]) for j, model in self.models]
            neighbors = _neighbors(
                geo, self.ref, self.y, self.pair, self.density,
                self.grid, self.kernel_fit
            )
            meta_x, average = _meta_features(geo, predictions, neighbors)
            probabilities = np.zeros((len(geo), 7), dtype=np.float64)
            for model in self.meta:
                probabilities += model.predict_proba(meta_x)[:, 1].reshape(len(geo), 7)
            probabilities = _normalize(probabilities / len(self.meta))
            scores = 0.92 * probabilities + 0.08 * average
            return np.argmax(scores, axis=1).astype(np.int64)
