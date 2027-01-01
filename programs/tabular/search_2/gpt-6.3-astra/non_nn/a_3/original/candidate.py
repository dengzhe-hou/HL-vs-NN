import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


def _cols(*args):
    return np.ascontiguousarray(np.column_stack(args), dtype=np.float32)


def _features(X):
    x = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, p, f = x[:, :10].T
    w = x[:, 10:14].argmax(axis=1)
    t = x[:, 14:54].argmax(axis=1)
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    cs, sn = np.cos(ar), np.sin(ar)
    east, north = sn * np.sin(sr), cs * np.sin(sr)
    gx, gy = sn * np.tan(sr), cs * np.tan(sr)
    water = e - v
    dh = np.hypot(h, v)
    av = np.abs(v)
    rf, drf = r + f, r - f
    shade = (m + n + p) / 3.0
    contrast = m - p
    spread = np.maximum(np.maximum(m, n), p) - np.minimum(
        np.minimum(m, n), p
    )
    terrain = np.arctan2(v, h + 1.0)
    angle = (a + 180.0) % 360.0
    geo = _cols(
        e, h, v, r, f, s, m, n, p, w, t, east, north, water,
        gx, gy, cs, sn
    )
    raw = _cols(
        x, water, dh, rf, drf, h + r, h + f, r - h, f - h,
        angle, east, north, contrast, shade, av
    )
    compact = _cols(
        e, r, f, h, v, water, s, m, n, p, east, north,
        dh, rf, drf, w, t, x[:, 10:14]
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
        h * gx, h * gy, v - h * np.tan(sr),
        np.abs(v) / (h + 30.0)
    )
    projected = _cols(
        e, e, r, f, h, v, water, dh,
        s, east, north, m, n, p, contrast,
        w, t, x[:, 10:14], x[:, 14:54],
        rf, drf, r + h, r - h, f + h, f - h,
        e + 0.25 * r, e - 0.25 * r,
        e + 0.25 * f, e - 0.25 * f,
        e + 0.25 * h, e - 0.25 * h,
        e + 0.12 * rf, e - 0.12 * rf,
        e + 0.12 * drf, e - 0.12 * drf,
        r + 0.5 * f, r - 0.5 * f,
        f + 0.5 * r, f - 0.5 * r,
        water + 0.15 * r, water - 0.15 * r,
        water + 0.15 * f, water - 0.15 * f
    )
    boost = _cols(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, dh, av, terrain, east, north, cs, sn,
        angle, shade, contrast, spread, rf, drf,
        h + r, h + f, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        e + 0.15 * r, e - 0.15 * r,
        e + 0.15 * f, e - 0.15 * f
    )
    spatial = _cols(
        e, e, r, r, f, f, h, v, water, water, s,
        east, north, w, t, x[:, 10:14],
        rf, drf, r + h, r - h, f + h, f - h,
        e + 0.08 * r, e - 0.08 * r,
        e + 0.08 * f, e - 0.08 * f,
        e + 0.18 * h, e - 0.18 * h,
        water + 0.08 * r, water - 0.08 * r,
        water + 0.08 * f, water - 0.08 * f,
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        np.arctan2(r, f + 1), np.arctan2(h, r + 1),
        np.arctan2(h, f + 1)
    )
    return geo, (raw, compact, rich, projected, boost, spatial)


def _base_models(seed, final):
    scale = 2 if final else 1
    return [
        (0, ExtraTreesClassifier(
            n_estimators=320 * scale, max_features=0.24,
            random_state=seed + 11, n_jobs=1
        )),
        (1, ExtraTreesClassifier(
            n_estimators=300 * scale, max_features=0.58,
            criterion="entropy", random_state=seed + 23, n_jobs=1
        )),
        (2, RandomForestClassifier(
            n_estimators=285 * scale, max_features=0.19,
            random_state=seed + 37, n_jobs=1
        )),
        (3, ExtraTreesClassifier(
            n_estimators=330 * scale, max_features=0.30,
            random_state=seed + 41, n_jobs=1
        )),
        (5, ExtraTreesClassifier(
            n_estimators=300 * scale, max_features=0.42,
            random_state=seed + 47, n_jobs=1
        )),
        (4, HistGradientBoostingClassifier(
            learning_rate=0.103, max_iter=340, max_leaf_nodes=31,
            min_samples_leaf=10, l2_regularization=0.18,
            max_features=0.80, early_stopping=False,
            random_state=seed + 53
        )),
        (1, HistGradientBoostingClassifier(
            learning_rate=0.085, max_iter=390, max_leaf_nodes=23,
            min_samples_leaf=13, l2_regularization=0.35,
            max_features=0.88, early_stopping=False,
            random_state=seed + 67
        )),
    ]


def _base_probability(model, X):
    if isinstance(model, HistGradientBoostingClassifier):
        return model.predict_proba(X)
    X = np.ascontiguousarray(X, dtype=np.float32)
    prob = np.zeros((len(X), 7), dtype=np.float64)
    for tree in model.estimators_:
        prob += tree.tree_.predict(X).reshape(len(X), 7)
    return prob / len(model.estimators_)


def _fit_base(features, y, seed, final, valid=None):
    models, predictions = [], []
    for i, model in _base_models(seed, final):
        model.fit(features[i], y)
        if valid is not None:
            predictions.append(_base_probability(model, valid[i]))
        if final:
            models.append((i, model))
    return models, predictions


def _metrics(q, ref):
    def sq(i):
        d = q[:, i, None] - ref[None, :, i]
        return d * d

    e, h, v = sq(0), sq(1), sq(2)
    g = sq(3) + sq(4)
    s = sq(5)
    l = sq(6) + sq(7) + sq(8)
    w = (q[:, 9, None] != ref[None, :, 9]).astype(np.float32)
    t = (q[:, 10, None] != ref[None, :, 10]).astype(np.float32)
    o = sq(11) + sq(12)
    z = sq(13)
    yield (
        g + 9.0 * e + 0.45 * h + 2.25 * v
        + 10.0 * s + 0.40 * l + 10000.0 * t + 4000000.0 * w
    )
    yield (
        g + 3.24 * e + 0.20 * h + 0.50 * v
        + 2.0 * s + 0.05 * l + 900.0 * t + 4000000.0 * w
    )
    yield (
        g + 25.0 * e + h + 4.0 * v
        + 16.0 * s + 0.75 * l + 22500.0 * t + 6250000.0 * w
    )
    yield (
        g + 7.0 * e + 0.45 * h + 1.50 * v
        + 12.0 * s + 0.30 * l + 90000.0 * t + 6250000.0 * w
    )
    yield (
        g + 4.0 * e + 3.0 * z + 0.65 * h
        + 4.0 * s + 3000.0 * o + 6400.0 * t + 4000000.0 * w
    )
    yield (
        0.25 * g + 10.0 * e + 1.20 * h + 4.0 * v
        + 30.0 * s + 1.50 * l + 25000.0 * t + 4000000.0 * w
    )
    yield (
        g + 1.5 * e + 0.85 * h + 0.8 * v
        + 0.5 * s + 0.015 * l + 250.0 * t + 6250000.0 * w
    )
    yield (
        g + 12.0 * e + 0.35 * h + 1.5 * v
        + 18000.0 * o + 2500.0 * t + 6250000.0 * w
    )


def _nearest(d, k):
    k = min(k, d.shape[1])
    ids = np.argpartition(d, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(d, ids, axis=1)
    order = np.lexsort((ids, values), axis=1)
    return (
        np.take_along_axis(ids, order, axis=1),
        np.take_along_axis(values, order, axis=1)
    )


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-20)


def _class_sum(weights, labels):
    return np.column_stack([
        np.sum(weights * (labels == c), axis=1) for c in range(7)
    ])


def _strongest_other(p):
    best = np.max(p, axis=1, keepdims=True)
    second = np.partition(p, -2, axis=1)[:, -2, None]
    return np.where(p == best, second, best)


class _GridGeometry:
    def __init__(self, ref):
        maximum = max(9000, int(ref[:, [1, 3, 4]].max()) + 600)
        self.maximum = maximum
        radius = maximum // 30 + 2
        u, v = np.tril_indices(radius + 1)
        length = 30.0 * np.hypot(u, v)
        observed = ref[:, [1, 3, 4]].astype(np.int32).ravel()
        best_hits = -1
        for offset in (0.5, 0.0):
            code = np.floor(length + offset).astype(np.int32)
            present = np.bincount(code, minlength=maximum + 1) > 0
            hits = present[observed].sum()
            if hits > best_hits:
                best_hits = hits
                best_offset = offset
        code = np.floor(length + best_offset).astype(np.int32)
        keep = code <= maximum
        self.canonical = self._index(code[keep], u[keep], v[keep])
        a = np.arange(-radius, radius + 1, dtype=np.int32)
        xx, yy = np.meshgrid(a, a, indexing="ij")
        length = 30.0 * np.hypot(xx.astype(np.float64), yy)
        code = np.floor(length + best_offset).astype(np.int32)
        keep = code <= maximum
        self.expanded = self._index(code[keep], xx[keep], yy[keep])
        self.radius = 16
        dx, dy = np.tril_indices(self.radius + 1)
        keep = (dx * dx + dy * dy <= self.radius ** 2)
        dx, dy = dx[keep], dy[keep]
        lookup = np.full(
            (self.radius + 1, self.radius + 1), -1, dtype=np.int16
        )
        lookup[dx, dy] = np.arange(len(dx), dtype=np.int16)
        self.lookup = lookup
        self.dx = (dx * 30).astype(np.float32)
        self.dy = (dy * 30).astype(np.float32)
        self.length = np.hypot(self.dx, self.dy)

    def _index(self, code, u, v):
        order = np.argsort(code, kind="stable")
        count = np.bincount(
            code, minlength=self.maximum + 1
        ).astype(np.int32)
        start = np.cumsum(count, dtype=np.int32) - count
        return (
            start, count,
            u[order].astype(np.int16), v[order].astype(np.int16)
        )

    def _mark(self, mask, a, b, bit):
        s1, n1, x1, y1 = self.canonical
        s2, n2, x2, y2 = self.expanded
        a = np.clip(a.astype(np.int32), 0, self.maximum)
        b = np.clip(b.astype(np.int32), 0, self.maximum)
        good = np.flatnonzero(np.abs(a - b) <= 481)
        if not len(good):
            return
        a, b = a[good], b[good]
        swap = n1[a] * n2[b] > n1[b] * n2[a]
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        count = n1[a] * n2[b]
        end = np.cumsum(count, dtype=np.int32)
        if end[-1] == 0:
            return
        idx = np.repeat(np.arange(len(a), dtype=np.int32), count)
        local = np.arange(end[-1], dtype=np.int32) - (end - count)[idx]
        width = n2[b[idx]]
        i = s1[a[idx]] + local // width
        j = s2[b[idx]] + local % width
        dx = np.abs(x1[i] - x2[j])
        dy = np.abs(y1[i] - y2[j])
        u = np.maximum(dx, dy)
        use = u <= self.radius
        idx = idx[use]
        v = np.minimum(dx[use], dy[use])
        positions = self.lookup[u[use], v]
        use = positions >= 0
        mask[good[idx[use]], positions[use]] |= bit

    def _block(self, a, b):
        mask = np.zeros((len(a), len(self.dx)), dtype=np.uint8)
        self._mark(mask, a[:, 4], b[:, 4], 1)
        self._mark(mask, a[:, 3], b[:, 3], 2)
        self._mark(mask, a[:, 1], b[:, 1], 4)
        e = np.abs(a[:, 0] - b[:, 0])
        r = np.abs(a[:, 3] - b[:, 3])
        f = np.abs(a[:, 4] - b[:, 4])
        h = np.abs(a[:, 1] - b[:, 1])
        lower = np.maximum(np.maximum(r, f), h)
        possible = self.length[None, :] + 1.5 >= lower[:, None]
        possible[:, 0] = False
        mask[~possible] = 0
        gx = np.abs((a[:, 14] + b[:, 14]) * 0.5)[:, None]
        gy = np.abs((a[:, 15] + b[:, 15]) * 0.5)[:, None]
        z = e[:, None]
        x, y = self.dx[None, :], self.dy[None, :]
        residual = np.minimum(
            np.minimum(np.abs(z - (gx * x + gy * y)),
                       np.abs(z - np.abs(gx * x - gy * y))),
            np.minimum(np.abs(z - (gx * y + gy * x)),
                       np.abs(z - np.abs(gx * y - gy * x)))
        )
        uncertainty = (
            1.8 + self.length[None, :] * (
                0.025 + 0.18 * np.hypot(
                    a[:, 14] - b[:, 14], a[:, 15] - b[:, 15]
                )[:, None]
            )
        )
        fit = residual / uncertainty
        cost = self.length[None, :] + 37.0 * np.minimum(fit, 10.0)
        result = []
        for bits in (1, 2, 4, 3, 5, 6, 7):
            valid = (mask & bits) == bits
            dist = np.where(valid, self.length[None, :], 600.0).min(axis=1)
            best = np.where(valid, cost, 900.0).min(axis=1)
            result.extend((dist, best))
            if bits in (1, 2, 3, 7):
                result.append(np.sum(valid & (fit < 1.0), axis=1))
                result.append(np.where(valid, fit, 30.0).min(axis=1))
        water_equal = a[:, 13] == b[:, 13]
        result.extend((
            result[0] - lower, result[2 + 2] - lower,
            np.minimum(result[0], result[4]),
            np.where(water_equal, result[8], 600.0),
            np.sum((mask != 0) & (self.length[None, :] <= 100), axis=1)
        ))
        return _cols(*result)

    def transform(self, a, b):
        out = []
        for start in range(0, len(a), 1536):
            out.append(self._block(a[start:start + 1536], b[start:start + 1536]))
        return np.concatenate(out, axis=0)


def _pair_features(a, b, grid):
    delta = np.abs(a - b)
    e, h, v, r, f, s, m, n, p = delta[:, :9].T
    wild = a[:, 9] != b[:, 9]
    soil = a[:, 10] != b[:, 10]
    orient = np.hypot(delta[:, 11], delta[:, 12])
    water = delta[:, 13]
    planar = np.hypot(r, f)
    light = np.sqrt(m * m + n * n + p * p)
    distance = np.sqrt(
        planar * planar + 9.0 * e * e + 0.45 * h * h
        + 2.25 * v * v + 10.0 * s * s + 0.40 * light * light
    )
    slope_mean = (a[:, 5] + b[:, 5]) * 0.5
    slope_max = np.maximum(a[:, 5], b[:, 5])
    common = np.maximum(np.maximum(r, f), h)
    gradient = np.tan(np.deg2rad(np.minimum(slope_mean, 70.0)))
    slope_ratio = e / (10.0 + common * gradient)
    avg_h = 0.5 * (a[:, 1] + b[:, 1])
    min_h = np.minimum(a[:, 1], b[:, 1])
    avg_v = 0.5 * (np.abs(a[:, 2]) + np.abs(b[:, 2]))
    sign_v = (a[:, 2] < 0.0) != (b[:, 2] < 0.0)
    max_rf = np.maximum(r, f)
    min_rf = np.minimum(r, f)
    aspect = np.hypot(delta[:, 16], delta[:, 17])
    gradient_mean = 0.5 * np.hypot(
        a[:, 14] + b[:, 14], a[:, 15] + b[:, 15]
    )
    gradient_diff = np.hypot(delta[:, 14], delta[:, 15])
    geom = grid.transform(a, b)
    return _cols(
        e, h, v, r, f, s, m, n, p, wild, soil, orient, water,
        planar, light, distance, slope_mean, slope_max, common,
        e / (common + 30.0), slope_ratio, avg_h, min_h, avg_v, sign_v,
        r == 0, f == 0, h == 0, min_rf, max_rf,
        np.abs(r - f), np.abs(e - water),
        e / (planar + 25.0), h / (planar + 25.0),
        np.maximum(common, 3.0 * e),
        np.sqrt(planar * planar + 4.0 * e * e + 0.25 * h * h),
        np.sqrt(planar * planar + 16.0 * e * e + h * h),
        aspect, gradient_mean, gradient_diff,
        e / (2.0 + gradient_mean),
        e / (3.0 + common * gradient_mean),
        np.maximum(0.0, e - common * gradient_mean),
        np.abs(e - common * gradient_mean),
        np.abs(e - planar * gradient_mean),
        water == 0, v == 0, e == 0,
        np.abs(h - r), np.abs(h - f),
        np.minimum(np.minimum(r, f), h),
        np.hypot(planar, h), np.abs(e - v),
        geom
    )


def _pair_ids(ds):
    candidates = []
    for d, k in zip(ds, (24, 15, 13)):
        ids, _ = _nearest(d, k)
        candidates.append(ids)
    ids = np.sort(np.concatenate(candidates, axis=1), axis=1)
    valid = np.ones_like(ids, dtype=bool)
    valid[:, 1:] = ids[:, 1:] != ids[:, :-1]
    return ids, valid


def _reference_context(ref, y):
    all_ids, all_dist = [], []
    same_ids, same_dist = [], []
    for start in range(0, len(ref), 96):
        stop = min(start + 96, len(ref))
        d = next(_metrics(ref[start:stop], ref))
        d[np.arange(stop - start), np.arange(start, stop)] = np.inf
        ids, values = _nearest(d, 17)
        all_ids.append(ids)
        all_dist.append(np.sqrt(values + 1.0))
        d[y[start:stop, None] != y[None, :]] = np.inf
        ids, values = _nearest(d, 9)
        same_ids.append(ids)
        same_dist.append(np.sqrt(values + 1.0))
    return tuple(np.concatenate(z, axis=0) for z in (
        all_ids, all_dist, same_ids, same_dist
    ))


def _candidate_context(context, candidates, query_ids, y):
    all_ids, all_dist, same_ids, same_dist = context
    ai, ad = all_ids[candidates], all_dist[candidates]
    si, sd = same_ids[candidates], same_dist[candidates]
    rows = np.arange(len(candidates))
    if query_ids is not None:
        skip_a = np.cumsum(ai == query_ids[:, None], axis=1)
        skip_s = np.cumsum(si == query_ids[:, None], axis=1)
        ia = np.arange(16)[None, :] + skip_a[:, :16]
        ix = np.arange(8)[None, :] + skip_s[:, :8]
        ai = np.take_along_axis(ai, ia, axis=1)
        ad = np.take_along_axis(ad, ia, axis=1)
        sd = np.take_along_axis(sd, ix, axis=1)
    else:
        ai, ad, sd = ai[:, :16], ad[:, :16], sd[:, :8]
    same = y[ai] == y[candidates, None]
    weights = (ad + 15.0) ** -2.0
    purity = (weights * same).sum(axis=1) / weights.sum(axis=1)
    return _cols(
        ad[:, 0], ad[:, 2], ad[:, 7], ad[:, 15],
        sd[:, 0], sd[:, 2], sd[:, 7],
        sd[:, 0] / ad[:, 0], sd[:, 2] / ad[:, 2],
        sd[:, 7] / ad[:, 7],
        same[:, 0], same[:, :3].mean(axis=1),
        same[:, :8].mean(axis=1), same.mean(axis=1), purity,
        np.sum(same & (ad < 100), axis=1),
        np.sum(same & (ad < 200), axis=1)
    )


def _pair_input(q, ref, y, ds, grid, context, query_ids=None):
    ids, valid = _pair_ids(ds)
    row, col = np.nonzero(valid)
    candidates = ids[row, col]
    a, b = q[row], ref[candidates]
    pf = _pair_features(a, b, grid)
    original = None if query_ids is None else query_ids[row]
    cc = _candidate_context(context, candidates, original, y)
    _, near = _nearest(ds[0], 16)
    near = np.sqrt(near + 1.0)
    d = np.sqrt(ds[0][row, candidates] + 1.0)
    d1 = np.sqrt(ds[1][row, candidates] + 1.0)
    d2 = np.sqrt(ds[2][row, candidates] + 1.0)
    context_features = _cols(
        cc, near[row, 0], near[row, 2], near[row, 7], near[row, 15],
        d, d1, d2,
        d / near[row, 0], d / near[row, 2], d / near[row, 7],
        d / cc[:, 0], d / cc[:, 4], d / cc[:, 5],
        near[row, 0] / cc[:, 0],
        near[row, 2] / cc[:, 1],
        near[row, 7] / cc[:, 2],
        y[candidates], a[:, 9], a[:, 10], b[:, 10],
        a[:, 0], a[:, 1], a[:, 2], a[:, 5],
        b[:, 0] - a[:, 0], b[:, 13] - a[:, 13],
        np.eye(7, dtype=np.float32)[y[candidates]]
    )
    return ids, valid, pf, context_features


def _fit_pair(ref, y, grid, context, seed):
    features, extra, targets = [], [], []
    for start in range(0, len(ref), 96):
        stop = min(start + 96, len(ref))
        q = ref[start:stop]
        it = _metrics(q, ref)
        ds = [next(it) for _ in range(3)]
        del it
        query_ids = np.arange(start, stop)
        for d in ds:
            d[np.arange(len(q)), query_ids] = np.inf
        ids, valid, pf, ex = _pair_input(
            q, ref, y, ds, grid, context, query_ids
        )
        features.append(pf)
        extra.append(ex)
        targets.append((y[query_ids, None] == y[ids])[valid])
        del ds
    xp = np.concatenate(features)
    xe = np.concatenate(extra)
    yp = np.concatenate(targets)
    del features, extra, targets
    simple = HistGradientBoostingClassifier(
        learning_rate=0.085, max_iter=155, max_leaf_nodes=19,
        min_samples_leaf=115, l2_regularization=5.0,
        max_features=0.83, early_stopping=False,
        random_state=seed + 101
    )
    simple.fit(xp, yp)
    full = HistGradientBoostingClassifier(
        learning_rate=0.070, max_iter=185, max_leaf_nodes=23,
        min_samples_leaf=190, l2_regularization=9.0,
        max_features=0.72, early_stopping=False,
        random_state=seed + 103
    )
    full.fit(np.concatenate((xp, xe), axis=1), yp)
    return simple, full


def _local_kernel(q, ref, y, ids):
    b = ref[ids].astype(np.float64)
    a = q[:, None, :].astype(np.float64)
    z = np.concatenate((a, b), axis=1)

    def square(i):
        u = z[:, :, i]
        return (u[:, :, None] - u[:, None, :]) ** 2

    planar = square(3) + square(4)
    elev = square(0)
    hyd = square(1)
    vert = square(2)
    orient = square(11) + square(12)
    soil = z[:, :, 10, None] != z[:, None, :, 10]
    wild = z[:, :, 9, None] != z[:, None, :, 9]
    spatial = np.sqrt(
        planar + 5.0 * elev + 0.42 * hyd + 1.2 * vert
        + 4200.0 * orient + 4000000.0 * wild
    )
    terrain = np.sqrt(
        0.40 * planar + 16.0 * elev + hyd + 3.0 * vert
        + 18000.0 * orient + 4000000.0 * wild
    )
    labels = np.eye(7, dtype=np.float64)[y[ids]]
    output = []
    for kernel, ridge in (
        (np.exp(-spatial / 155.0) * (1.0 - 0.23 * soil), 0.12),
        (np.exp(-terrain / 180.0) * (1.0 - 0.45 * soil), 0.18),
        (0.65 * np.exp(-spatial / 85.0)
         + 0.35 * np.exp(-terrain / 380.0) * (1.0 - 0.65 * soil), 0.06),
    ):
        K = kernel[:, 1:, 1:].copy()
        diag = np.arange(K.shape[1])
        K[:, diag, diag] += ridge
        k = kernel[:, 1:, 0]
        weights = np.linalg.solve(K, k[:, :, None])[:, :, 0]
        pred = np.sum(labels * weights[:, :, None], axis=1)
        positive = _normalize(np.maximum(pred, 0.0) + 1e-8)
        output.extend((
            pred, positive, pred - _strongest_other(pred),
            np.broadcast_to(
                np.sum(weights * k, axis=1)[:, None], pred.shape
            )
        ))
    return output


def _pair_aggregates(ids, valid, y, pf, ex, models):
    labels = y[ids]
    result = []
    votes = []
    simple, full = models
    p1 = simple.predict_proba(pf)[:, 1]
    p2 = full.predict_proba(np.concatenate((pf, ex), axis=1))[:, 1]
    for raw in (p1, p2):
        prob = np.zeros(ids.shape, dtype=np.float64)
        prob[valid] = np.clip(raw, 0.003, 0.997)
        odds = prob / (1.0 - prob)
        for power in (1.0, 2.0, 3.5):
            weight = odds ** power
            vote = _normalize(_class_sum(weight, labels))
            result.append(vote)
            votes.append(vote)
        top = np.stack([
            np.sort(np.where((labels == c) & valid, prob, 0.0), axis=1)[:, -5:]
            for c in range(7)
        ], axis=1)
        result.extend((
            top[:, :, -1], top[:, :, -2], top[:, :, -3],
            top[:, :, -5], top.mean(axis=2),
            top[:, :, -1] - _strongest_other(top[:, :, -1]),
            top[:, :, -1] - top[:, :, -2],
        ))
        for cutoff in (0.50, 0.70, 0.85, 0.95):
            result.append(_class_sum(
                ((prob >= cutoff) & valid).astype(np.float64), labels
            ))
        result.append(_class_sum(prob, labels))
        result.append(_class_sum(prob ** 4, labels))
    blended = np.zeros(ids.shape, dtype=np.float64)
    blended[valid] = np.clip(0.45 * p1 + 0.55 * p2, 0.003, 0.997)
    odds = blended / (1.0 - blended)
    for column in (0, 4, 5, 14):
        values = np.zeros(ids.shape, dtype=np.float64)
        values[valid] = ex[:, column]
        weighted = _class_sum(values * odds ** 2, labels)
        result.append(weighted / (_class_sum(odds ** 2, labels) + 1e-8))
    for k in (1, 3, 7, 15):
        chosen = np.argsort(-blended, axis=1, kind="stable")[:, :k]
        selected = np.take_along_axis(labels, chosen, axis=1)
        result.append(_class_sum(np.ones_like(selected), selected) / k)
    result.append(np.mean(np.stack(votes, axis=2), axis=2))
    return result


def _neighbor_features(q, ref, y, pair_models, grid, context):
    chunks = []
    class_ids = [np.flatnonzero(y == c) for c in range(7)]
    for start in range(0, len(q), 64):
        query = q[start:start + 64]
        out, knn_probs, first_distances, ds = [], [], [], []
        for metric, d in enumerate(_metrics(query, ref)):
            if metric < 3:
                ds.append(d)
            nearest, closest = [], []
            for indices in class_ids:
                sub = d[:, indices]
                ids, values = _nearest(sub, 16)
                nearest.append(np.sqrt(values + 1.0))
                closest.append(indices[ids[:, 0]])
            near = np.stack(nearest, axis=1).astype(np.float64)
            closest = np.column_stack(closest)
            d1, d3, d8 = near[:, :, 0], near[:, :, 2], near[:, :, 7]
            first_distances.append(d1)
            scale = np.maximum(d1.min(axis=1, keepdims=True), 18.0)
            local = np.maximum(d3.min(axis=1, keepdims=True), 35.0)
            inv = (near[:, :, :12] + 12.0) ** -3.5
            prob = _normalize(inv.sum(axis=2))
            kernel = np.exp(-np.minimum(
                (near[:, :, :12] / (local[:, :, None] * 0.93)) ** 2, 65.0
            ))
            kprob = _normalize(kernel.sum(axis=2))
            knn_probs.append(prob)
            out.extend((
                prob, kprob, np.log1p(d1), np.log1p(d1 / scale),
                np.log1p(d3 / local), np.log1p(d8 / local)
            ))
            if metric < 4:
                out.extend((
                    np.log1p(d3), np.log1p(d8),
                    np.log1p(near[:, :, 1] / d1),
                    np.log1p(near[:, :, 4] / d1),
                    np.log1p(near[:, :, 15] / d1),
                    prob - _strongest_other(prob),
                    np.log1p(d1 / np.maximum(
                        -_strongest_other(-d1), 1.0
                    )),
                ))
            if metric in (0, 1, 2):
                other = ref[closest]
                diff = np.abs(query[:, None, :] - other)
                out.extend((
                    diff[:, :, 0], diff[:, :, 1], diff[:, :, 2],
                    np.hypot(diff[:, :, 3], diff[:, :, 4]),
                    diff[:, :, 5], diff[:, :, 9] != 0,
                    diff[:, :, 10] != 0, diff[:, :, 13],
                    other[:, :, 0] - query[:, None, 0],
                    other[:, :, 13] - query[:, None, 13],
                    np.hypot(diff[:, :, 11], diff[:, :, 12])
                ))
            if metric in (0, 1, 2, 6):
                for bandwidth in (60.0, 125.0, 250.0):
                    mass = np.exp(-np.minimum(
                        (near / bandwidth) ** 2, 65.0
                    )).sum(axis=2)
                    out.append(mass)
                    out.append(_normalize(mass))
            if metric == 0:
                global_ids, global_dist = _nearest(d, 64)
                global_labels = y[global_ids]
                for k in (1, 3, 5, 11, 21, 32, 48, 64):
                    out.append(_class_sum(
                        np.ones((len(query), k), dtype=np.float64),
                        global_labels[:, :k]
                    ) / k)
                gd = np.sqrt(global_dist.astype(np.float64) + 1.0)
                for power in (1.5, 2.5, 5.0):
                    weights = (gd + 10.0) ** -power
                    out.append(_normalize(_class_sum(weights, global_labels)))
                for k in (1, 3, 8, 16, 32, 64):
                    out.append(np.broadcast_to(
                        np.log1p(gd[:, k - 1, None]), d1.shape
                    ))
                out.extend(_local_kernel(
                    query, ref, y, global_ids[:, :48]
                ))
        ids, valid, pf, ex = _pair_input(
            query, ref, y, ds, grid, context
        )
        out.extend(_pair_aggregates(
            ids, valid, y, pf, ex, pair_models
        ))
        kp = np.stack(knn_probs, axis=2)
        fd = np.stack(first_distances, axis=2)
        out.extend((
            kp.mean(axis=2), kp.std(axis=2),
            kp.max(axis=2), kp.min(axis=2),
            np.mean(fd == fd.min(axis=1, keepdims=True), axis=2),
            np.mean(kp == kp.max(axis=1, keepdims=True), axis=2),
        ))
        chunks.append(np.ascontiguousarray(
            np.stack(out, axis=2), dtype=np.float32
        ))
        del ds, d
    return np.concatenate(chunks, axis=0)


def _meta_features(geo, predictions, neighbors):
    base = np.stack(predictions, axis=2).astype(np.float64)
    forest = base[:, :, :5].mean(axis=2)
    boost = base[:, :, 5:].mean(axis=2)
    average = 0.74 * forest + 0.26 * boost
    output = []
    for p in predictions:
        other = _strongest_other(p)
        output.extend((
            p, p - other, np.log((p + 0.002) / (other + 0.002))
        ))
    output.extend((
        forest, boost, average,
        base.std(axis=2), base.max(axis=2), base.min(axis=2),
        forest - boost, forest - _strongest_other(forest),
        boost - _strongest_other(boost),
        average - _strongest_other(average),
        np.log((average + 0.001) / (_strongest_other(average) + 0.001)),
        np.mean(base == base.max(axis=1, keepdims=True), axis=2),
        np.sum(average[:, :, None] < average[:, None, :], axis=2),
        average - neighbors[:, :, 0],
        average - neighbors[:, :, -6],
        0.5 * average + 0.5 * neighbors[:, :, -6],
        _strongest_other(average), _strongest_other(forest)
    ))
    context = np.column_stack([
        geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3],
        geo[:, 4], geo[:, 5], geo[:, 9], geo[:, 10], geo[:, 13],
        np.max(average, axis=1), np.max(forest, axis=1),
        np.max(boost, axis=1), np.sum(average * average, axis=1),
        -np.sum(average * np.log(average + 1e-12), axis=1),
        np.max(neighbors[:, :, 0], axis=1),
        np.max(neighbors[:, :, -6], axis=1),
        np.argmax(average, axis=1),
        np.argmax(neighbors[:, :, -6], axis=1),
        np.partition(average, -2, axis=1)[:, -2]
    ])
    transforms = [
        np.stack(output, axis=2), neighbors,
        np.broadcast_to(context[:, None, :], (len(geo), 7, context.shape[1])),
        np.broadcast_to(
            np.arange(7, dtype=np.float32)[None, :, None], (len(geo), 7, 1)
        ),
        np.broadcast_to(
            np.eye(7, dtype=np.float32)[None, :, :], (len(geo), 7, 7)
        )
    ]
    result = np.concatenate(transforms, axis=2)
    return np.ascontiguousarray(
        result.reshape(len(geo) * 7, -1), dtype=np.float32
    ), average


class Classifier:
    def __init__(self):
        self.models = []
        self.meta = []

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            seed = int(seed)
            y = np.asarray(y_train, dtype=np.int64).reshape(-1)
            geo, features = _features(X_train)
            self.grid = _GridGeometry(geo)
            splitter = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=seed
            )
            meta_x = None
            for fold, (train, valid) in enumerate(splitter.split(geo, y)):
                fold_seed = seed + 1009 * (fold + 1)
                train_features = tuple(a[train] for a in features)
                valid_features = tuple(a[valid] for a in features)
                _, predictions = _fit_base(
                    train_features, y[train], fold_seed, False, valid_features
                )
                del train_features, valid_features
                ref = geo[train]
                labels = y[train]
                context = _reference_context(ref, labels)
                pair_models = _fit_pair(
                    ref, labels, self.grid, context, fold_seed
                )
                neighbors = _neighbor_features(
                    geo[valid], ref, labels, pair_models, self.grid, context
                )
                fold_meta, _ = _meta_features(
                    geo[valid], predictions, neighbors
                )
                if meta_x is None:
                    meta_x = np.empty(
                        (len(y), 7, fold_meta.shape[1]), dtype=np.float32
                    )
                meta_x[valid] = fold_meta.reshape(len(valid), 7, -1)
                del pair_models, neighbors, fold_meta, predictions, context

            meta_y = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
            meta_x = meta_x.reshape(len(y) * 7, -1)
            self.meta = []
            settings = (
                (13, 0.050, 175, 65, 5.0, 0.55),
                (21, 0.042, 190, 90, 8.0, 0.68),
                (9, 0.060, 155, 55, 4.0, 0.80),
                (15, 0.043, 200, 75, 7.0, 0.42),
            )
            for i, (leaves, rate, iters, minimum, l2, fraction) in enumerate(
                settings
            ):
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
            self.context = _reference_context(self.ref, self.y)
            self.pair_models = _fit_pair(
                self.ref, self.y, self.grid, self.context, seed + 9001
            )
            self.models, _ = _fit_base(
                features, self.y, seed + 12007, True
            )
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            geo, features = _features(X)
            predictions = [
                _base_probability(model, features[i])
                for i, model in self.models
            ]
            neighbors = _neighbor_features(
                geo, self.ref, self.y, self.pair_models,
                self.grid, self.context
            )
            meta_x, average = _meta_features(geo, predictions, neighbors)
            probabilities = np.zeros((len(geo), 7), dtype=np.float64)
            for model in self.meta:
                probabilities += model.predict_proba(meta_x)[:, 1].reshape(
                    len(geo), 7
                )
            probabilities = _normalize(probabilities / len(self.meta))
            scores = 0.935 * probabilities + 0.065 * average
            return np.argmax(scores, axis=1).astype(np.int64)
