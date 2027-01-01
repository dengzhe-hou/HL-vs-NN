import numpy as np
import torch
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


def _columns(*arrays):
    return np.ascontiguousarray(np.column_stack(arrays), dtype=np.float32)


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-30)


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
    gx = sn * np.tan(sr)
    gy = cs * np.tan(sr)
    water = e - v
    dh = np.hypot(h, v)
    av = np.abs(v)
    rf = r + f
    drf = r - f
    shade = (m + n + p) / 3.0
    contrast = m - p
    shade_range = np.maximum(np.maximum(m, n), p) - np.minimum(
        np.minimum(m, n), p
    )
    terrain = np.arctan2(v, h + 1.0)
    angle = (a + 180.0) % 360.0
    geo = _columns(
        e, h, v, r, f, s, m, n, p, w, t, east, north, water, gx, gy
    )

    raw = _columns(
        x, water, dh, rf, drf, h + r, h + f, r - h, f - h,
        angle, east, north, contrast, shade, av,
    )

    compact = _columns(
        e, r, f, h, v, water, s, m, n, p,
        east, north, dh, rf, drf, w, t, x[:, 10:14],
    )

    rich = _columns(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, e + v, dh, terrain, np.abs(terrain), av,
        cs, sn, east, north, angle,
        shade, contrast, shade_range,
        m - n, n - p, m + p, m + n, n + p,
        rf, drf, np.abs(drf),
        r + h, f + h, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        (r + f + h) / 3.0, np.hypot(r, f),
        e - 0.15 * h, e + 0.15 * h,
        e - 0.1 * r, e + 0.1 * r,
        e - 0.1 * f, e + 0.1 * f,
        e - 2.0 * s, e + 2.0 * s,
        h * east, h * north,
        h * np.tan(sr), v - h * np.tan(sr),
        np.abs(v - h * np.tan(sr)),
        e - 0.5 * v, e + 0.5 * v,
    )

    projected = _columns(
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
        water + 0.15 * f, water - 0.15 * f,
    )

    boost = _columns(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, dh, av, terrain, east, north, cs, sn,
        angle, shade, contrast, shade_range,
        rf, drf, h + r, h + f, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        e + 0.15 * r, e - 0.15 * r,
        e + 0.15 * f, e - 0.15 * f,
        e + 0.15 * h, e - 0.15 * h,
        h * np.tan(sr), v - h * np.tan(sr),
    )

    spatial = _columns(
        e, e, h, v, water, r, f, w, t,
        x[:, 10:14], x[:, 14:54],
        rf, drf, r + h, r - h, f + h, f - h,
        r + 0.35 * f, r - 0.35 * f,
        f + 0.35 * r, f - 0.35 * r,
        e + 0.08 * r, e - 0.08 * r,
        e + 0.08 * f, e - 0.08 * f,
        e + 0.20 * h, e - 0.20 * h,
        east, north, s,
    )
    return geo, (raw, compact, rich, projected, boost, spatial)


def _forest_probability(model, X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    result = np.zeros((len(X), 7), dtype=np.float64)
    for tree in model.estimators_:
        result += tree.tree_.predict(X).reshape(len(X), 7)
    result /= len(model.estimators_)
    return result


def _base_models(seed, final):
    scale = 2 if final else 1
    return [
        (
            0,
            ExtraTreesClassifier(
                n_estimators=320 * scale,
                max_features=0.24,
                criterion="gini",
                random_state=seed + 11,
                n_jobs=1,
            ),
        ),
        (
            1,
            ExtraTreesClassifier(
                n_estimators=300 * scale,
                max_features=0.58,
                criterion="entropy",
                random_state=seed + 23,
                n_jobs=1,
            ),
        ),
        (
            2,
            RandomForestClassifier(
                n_estimators=260 * scale,
                max_features=0.19,
                criterion="gini",
                random_state=seed + 37,
                n_jobs=1,
            ),
        ),
        (
            3,
            ExtraTreesClassifier(
                n_estimators=340 * scale,
                max_features=0.30,
                criterion="gini",
                random_state=seed + 41,
                n_jobs=1,
            ),
        ),
        (
            5,
            ExtraTreesClassifier(
                n_estimators=300 * scale,
                max_features=0.42,
                criterion="entropy",
                random_state=seed + 47,
                n_jobs=1,
            ),
        ),
        (
            4,
            HistGradientBoostingClassifier(
                learning_rate=0.103,
                max_iter=340,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=0.18,
                max_features=0.80,
                early_stopping=False,
                random_state=seed + 53,
            ),
        ),
        (
            1,
            HistGradientBoostingClassifier(
                learning_rate=0.085,
                max_iter=390,
                max_leaf_nodes=23,
                min_samples_leaf=13,
                l2_regularization=0.35,
                max_features=0.88,
                early_stopping=False,
                random_state=seed + 67,
            ),
        ),
    ]


def _model_probability(model, X):
    if isinstance(model, HistGradientBoostingClassifier):
        return model.predict_proba(X)
    return _forest_probability(model, X)


def _fit_base(features, y, seed, final, validation=None):
    trained = []
    predictions = []
    for feature_id, model in _base_models(seed, final):
        model.fit(features[feature_id], y)
        if validation is not None:
            predictions.append(
                _model_probability(model, validation[feature_id])
            )
        if final:
            trained.append((feature_id, model))
    return trained, predictions


def _predict_base(models, features):
    return [
        _model_probability(model, features[feature_id])
        for feature_id, model in models
    ]


def _metric_components(q, ref):
    def squared(i):
        z = q[:, i, None] - ref[None, :, i]
        return z * z

    elev = squared(0)
    hyd = squared(1)
    vert = squared(2)
    planar = squared(3) + squared(4)
    slope = squared(5)
    light = squared(6) + squared(7) + squared(8)
    wild = (q[:, 9, None] != ref[None, :, 9]).astype(np.float32)
    soil = (q[:, 10, None] != ref[None, :, 10]).astype(np.float32)
    orient = squared(11) + squared(12)
    water = squared(13)
    return elev, hyd, vert, planar, slope, light, wild, soil, orient, water


def _distances(parts):
    e, h, v, g, s, l, w, t, o, z = parts
    yield (
        g + 9.0 * e + 0.45 * h + 2.25 * v
        + 10.0 * s + 0.40 * l + 10000.0 * t
        + 4000000.0 * w
    )
    yield (
        g + 3.24 * e + 0.20 * h + 0.50 * v
        + 2.0 * s + 0.05 * l + 900.0 * t
        + 4000000.0 * w
    )
    yield (
        g + 25.0 * e + h + 4.0 * v
        + 16.0 * s + 0.75 * l + 22500.0 * t
        + 6250000.0 * w
    )
    yield (
        g + 7.0 * e + 0.45 * h + 1.50 * v
        + 12.0 * s + 0.30 * l + 90000.0 * t
        + 6250000.0 * w
    )
    yield (
        g + 4.0 * e + 3.0 * z + 0.65 * h
        + 4.0 * s + 3000.0 * o + 6400.0 * t
        + 4000000.0 * w
    )
    yield (
        0.25 * g + 10.0 * e + 1.20 * h + 4.0 * v
        + 30.0 * s + 1.50 * l + 25000.0 * t
        + 4000000.0 * w
    )
    yield (
        g + 2.0 * e + 0.95 * h + 0.35 * v
        + 0.03 * l + 0.75 * s + 250.0 * t
        + 6250000.0 * w
    )
    yield (
        g + 13.0 * e + 0.30 * h + 7.0 * z
        + 0.15 * l + 8.0 * s + 4900.0 * t
        + 6250000.0 * w
    )


def _nearest(d, k):
    k = min(k, d.shape[1])
    ids = np.argpartition(d, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(d, ids, axis=1)
    order = np.lexsort((ids, values), axis=1)
    return (
        np.take_along_axis(ids, order, axis=1),
        np.take_along_axis(values, order, axis=1),
    )


class _GridGeometry:
    def __init__(self, ref):
        self.radius = 15
        limit = max(10000, int(np.max(ref[:, [1, 3, 4]])) + 1200)
        self.limit = limit
        steps = int(limit / 30) + 2
        i, j = np.tril_indices(steps + 1)
        lengths = 30.0 * np.hypot(i, j)
        rounded = np.rint(lengths).astype(np.int32)
        floored = np.floor(lengths + 1e-9).astype(np.int32)
        obs = ref[:, [1, 3, 4]].astype(np.int32).ravel()
        nr = np.isin(obs, rounded).sum()
        nf = np.isin(obs, floored).sum()
        values = rounded if nr >= nf else floored
        keep = values <= limit
        values = values[keep]
        i = i[keep]
        j = j[keep]
        order = np.argsort(values, kind="stable")
        values = values[order]
        i = i[order]
        j = j[order]
        counts = np.bincount(values, minlength=limit + 1)
        width = int(counts.max())
        rank = np.arange(len(values)) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        self.table = np.full((limit + 1, width, 2), -1000, dtype=np.int16)
        self.table[values, rank, 0] = i
        self.table[values, rank, 1] = j
        self.counts = counts.astype(np.int16)
        dx, dy = np.tril_indices(self.radius + 1)
        keep = dx * dx + dy * dy <= self.radius ** 2
        dx = dx[keep]
        dy = dy[keep]
        order = np.argsort(dx * dx + dy * dy, kind="stable")
        self.dx = dx[order].astype(np.float32)
        self.dy = dy[order].astype(np.float32)
        self.length = 30.0 * np.hypot(self.dx, self.dy)
        self.lookup = np.full(
            (self.radius + 1, self.radius + 1), -1, dtype=np.int16
        )
        self.lookup[self.dx.astype(int), self.dy.astype(int)] = np.arange(
            len(self.dx)
        )

    def _offsets(self, a, b):
        a = np.clip(a.astype(np.int32), 0, self.limit)
        b = np.clip(b.astype(np.int32), 0, self.limit)
        ca = self.counts[a]
        cb = self.counts[b]
        out = np.zeros((len(a), len(self.dx)), dtype=bool)
        eligible = (
            (np.abs(a - b) <= self.radius * 30 + 1)
            & (ca > 0) & (cb > 0)
        )
        indices = np.flatnonzero(eligible)
        if not len(indices):
            return out
        max_a = int(ca[indices].max())
        max_b = int(cb[indices].max())
        rad = self.radius
        for ia in range(max_a):
            rows_a = indices[ca[indices] > ia]
            for ib in range(max_b):
                rows = rows_a[cb[rows_a] > ib]
                if not len(rows):
                    continue
                ax, ay = self.table[a[rows], ia].T
                bx, by = self.table[b[rows], ib].T
                for u, v in ((bx, by), (by, bx)):
                    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        x = np.abs(ax - sx * u)
                        y = np.abs(ay - sy * v)
                        hi = np.maximum(x, y)
                        lo = np.minimum(x, y)
                        good = hi <= rad
                        if not np.any(good):
                            continue
                        col = self.lookup[hi[good], lo[good]]
                        valid = col >= 0
                        out[rows[good][valid], col[valid]] = True
        return out

    def features(self, a, b):
        fire = self._offsets(a[:, 4], b[:, 4])
        road = self._offsets(a[:, 3], b[:, 3])
        water = self._offsets(a[:, 1], b[:, 1])
        length = self.length[None, :]
        lower = np.maximum.reduce([
            np.abs(a[:, 4] - b[:, 4]),
            np.abs(a[:, 3] - b[:, 3]),
            np.abs(a[:, 1] - b[:, 1]),
        ])
        possible = length + 1.1 >= lower[:, None]
        changed = np.any(a[:, :9] != b[:, :9], axis=1)
        possible[:, 0] &= ~changed
        fire &= possible
        road &= possible
        water &= possible
        counts = (
            fire.astype(np.int8) + road.astype(np.int8)
            + water.astype(np.int8)
        )
        joint = fire & road
        two = counts >= 2
        three = counts == 3
        masks = (fire, road, water, joint, two, three)
        result = []
        for mask in masks:
            minimum = np.min(np.where(mask, length, 600.0), axis=1)
            result.extend((
                minimum,
                mask.sum(axis=1),
                (mask & (length <= 90.1)).sum(axis=1),
                np.maximum(minimum - lower, 0.0),
            ))

        rows, cols = np.nonzero(counts)
        err = np.full(counts.shape, 1000.0, dtype=np.float32)
        if len(rows):
            u = self.dx[cols] * 30.0
            v = self.dy[cols] * 30.0
            gx = np.abs((a[rows, 14] + b[rows, 14]) * 0.5)
            gy = np.abs((a[rows, 15] + b[rows, 15]) * 0.5)
            z = np.abs(a[rows, 0] - b[rows, 0])
            err[rows, cols] = np.minimum.reduce([
                np.abs(z - (gx * u + gy * v)),
                np.abs(z - np.abs(gx * u - gy * v)),
                np.abs(z - (gx * v + gy * u)),
                np.abs(z - np.abs(gx * v - gy * u)),
            ])
        grad_change = np.hypot(
            a[:, 14] - b[:, 14], a[:, 15] - b[:, 15]
        )
        scale = 2.2 + length * (
            0.035 + 0.20 * grad_change[:, None]
        )
        cost = length / 120.0 + np.minimum(err / scale, 15.0)
        for mask in (fire, road, joint, two, three):
            best = np.min(np.where(mask, cost, 30.0), axis=1)
            support = np.sum(
                mask * np.exp(-np.minimum(cost, 25.0).astype(np.float64)),
                axis=1,
            )
            result.extend((best, support))
        result.extend((
            counts.max(axis=1),
            np.sum(
                (counts >= 2) & (err < scale) & (length <= 180.1),
                axis=1,
            ),
            np.min(
                np.where(
                    counts >= 2, length + np.minimum(err, 100.0) * 8.0,
                    900.0,
                ),
                axis=1,
            ),
        ))
        return result


def _pair_ids(d0, d1, d2, d6=None):
    arrays = [
        _nearest(d0, 24)[0],
        _nearest(d1, 14)[0],
        _nearest(d2, 12)[0],
    ]
    if d6 is not None:
        arrays.append(_nearest(d6, 10)[0])
    ids = np.sort(np.concatenate(arrays, axis=1), axis=1)
    valid = np.ones(ids.shape, dtype=bool)
    valid[:, 1:] = ids[:, 1:] != ids[:, :-1]
    return ids, valid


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
    vertical_ratio = e / (common + 30.0)
    slope_ratio = e / (
        10.0 + common * np.tan(
            np.deg2rad(np.minimum(slope_mean, 70.0))
        )
    )
    avg_h = 0.5 * (a[:, 1] + b[:, 1])
    min_h = np.minimum(a[:, 1], b[:, 1])
    avg_v = 0.5 * (np.abs(a[:, 2]) + np.abs(b[:, 2]))
    sign_v = (a[:, 2] < 0.0) != (b[:, 2] < 0.0)
    min_rf = np.minimum(r, f)
    max_rf = np.maximum(r, f)
    grad = np.hypot(delta[:, 14], delta[:, 15])
    avg_grad = np.hypot(
        (a[:, 14] + b[:, 14]) * 0.5,
        (a[:, 15] + b[:, 15]) * 0.5,
    )
    lower = np.maximum(common, e / (avg_grad + 0.10))
    components = [
        e, h, v, r, f, s, m, n, p, wild, soil, orient, water,
        planar, light, distance, slope_mean, slope_max, common,
        vertical_ratio, slope_ratio, avg_h, min_h, avg_v, sign_v,
        r == 0.0, f == 0.0, h == 0.0, min_rf, max_rf,
        np.abs(r - f), np.abs(e - water),
        e / (planar + 25.0),
        h / (planar + 25.0),
        np.maximum(common, 3.0 * e),
        np.sqrt(planar * planar + 4.0 * e * e + 0.25 * h * h),
        np.sqrt(planar * planar + 16.0 * e * e + h * h),
        grad, avg_grad, lower,
        e / (avg_grad + 0.06),
        np.abs(e - common * avg_grad),
        water == 0.0,
        water <= 2.0,
        v == 0.0,
        np.abs(h - r),
        np.abs(h - f),
        np.maximum(np.maximum(r, f), h) / (planar + h + 1.0),
        np.minimum(a[:, 3], b[:, 3]),
        np.minimum(a[:, 4], b[:, 4]),
    ]
    components.extend(grid.features(a, b))
    return _columns(*components)


def _reference_context(ref, y):
    result = []
    for start in range(0, len(ref), 96):
        stop = min(start + 96, len(ref))
        q = ref[start:stop]
        parts = _metric_components(q, ref)
        out = []
        for metric, d in enumerate(_distances(parts)):
            if metric > 1:
                break
            d[np.arange(len(q)), np.arange(start, stop)] = np.inf
            ids, val = _nearest(d, 32)
            distances = np.sqrt(val.astype(np.float64) + 1.0)
            same = y[ids] == y[start:stop, None]
            out.extend((
                distances[:, 0],
                distances[:, 3],
                distances[:, 11],
                distances[:, 31],
                same[:, :3].mean(axis=1),
                same[:, :10].mean(axis=1),
                same.mean(axis=1),
                np.min(np.where(same, distances, 3000.0), axis=1),
                np.min(np.where(~same, distances, 3000.0), axis=1),
            ))
        result.append(_columns(*out))
    return np.concatenate(result, axis=0)


def _conditional_pairs(base, a, b, labels, context):
    return _columns(
        base,
        labels,
        np.eye(7, dtype=np.float32)[labels],
        a[:, 0], a[:, 5], a[:, 9], a[:, 10],
        b[:, 10],
        a[:, 0] - b[:, 0],
        a[:, 13] - b[:, 13],
        context,
        base[:, 15] / (context[:, 1] + 15.0),
        base[:, 15] / (context[:, 2] + 15.0),
        base[:, 15] / (context[:, 8] + 15.0),
    )


def _fit_pair(ref, y, seed, grid):
    features = []
    targets = []
    sources = []
    destinations = []
    context = _reference_context(ref, y)
    for start in range(0, len(ref), 96):
        stop = min(start + 96, len(ref))
        q = ref[start:stop]
        parts = _metric_components(q, ref)
        selected = []
        for i, d in enumerate(_distances(parts)):
            if i in (0, 1, 2, 6):
                d[np.arange(len(q)), np.arange(start, stop)] = np.inf
                selected.append(d)
            if i == 6:
                break
        ids, mask = _pair_ids(*selected)
        rows, cols = np.nonzero(mask)
        src = rows + start
        dest = ids[rows, cols]
        pf = _pair_features(ref[src], ref[dest], grid)
        features.append(pf)
        targets.append(y[src] == y[dest])
        sources.append(src)
        destinations.append(dest)
        del parts, selected, d

    xp = np.concatenate(features, axis=0)
    yp = np.concatenate(targets, axis=0)
    src = np.concatenate(sources)
    dest = np.concatenate(destinations)
    del features, targets, sources, destinations

    generic = HistGradientBoostingClassifier(
        learning_rate=0.080,
        max_iter=165,
        max_leaf_nodes=19,
        min_samples_leaf=110,
        l2_regularization=6.0,
        max_features=0.78,
        early_stopping=False,
        random_state=seed + 101,
    )
    generic.fit(xp, yp)

    conditional = HistGradientBoostingClassifier(
        learning_rate=0.073,
        max_iter=155,
        max_leaf_nodes=23,
        min_samples_leaf=130,
        l2_regularization=9.0,
        max_features=0.72,
        early_stopping=False,
        random_state=seed + 103,
    )
    xc = _conditional_pairs(
        xp, ref[src], ref[dest], y[dest], context[dest]
    )
    conditional.fit(xc, yp)
    return generic, conditional, context


def _class_sum(weights, labels):
    return np.column_stack([
        np.sum(weights * (labels == c), axis=1) for c in range(7)
    ])


def _pair_summary(prob, valid, labels):
    prob = np.clip(prob, 0.003, 0.997)
    odds = prob / (1.0 - prob)
    outputs = []
    votes = []
    for power in (1.0, 2.0, 3.5):
        weights = (odds ** power) * valid
        vote = _normalize(_class_sum(weights, labels))
        votes.append(vote)
        outputs.append(vote)

    sorted_scores = []
    for c in range(7):
        scores = np.where((labels == c) & valid, prob, 0.0)
        sorted_scores.append(np.sort(scores, axis=1)[:, -5:])
    sorted_scores = np.stack(sorted_scores, axis=1)
    outputs.extend((
        sorted_scores[:, :, -1],
        sorted_scores[:, :, -2],
        sorted_scores[:, :, -3],
        sorted_scores[:, :, -5],
        sorted_scores.mean(axis=2),
    ))
    for cutoff in (0.50, 0.70, 0.85, 0.95):
        outputs.append(
            _class_sum(
                ((prob >= cutoff) & valid).astype(np.float64), labels
            )
        )
    outputs.append(np.mean(np.stack(votes, axis=2), axis=2))
    return outputs


def _neighbor_features(q, ref, y, pair_models, grid):
    generic, conditional, context = pair_models
    chunks = []
    class_indices = [np.flatnonzero(y == c) for c in range(7)]
    for start in range(0, len(q), 80):
        query = q[start:start + 80]
        parts = _metric_components(query, ref)
        out = []
        knn_probs = []
        first_distances = []
        selected = []
        for metric_id, d in enumerate(_distances(parts)):
            if metric_id in (0, 1, 2, 6):
                selected.append(d)
            near = []
            closest = []
            for indices in class_indices:
                sub = d[:, indices]
                ids, values = _nearest(sub, 12)
                near.append(np.sqrt(values.astype(np.float64) + 1.0))
                closest.append(indices[ids[:, 0]])
            near = np.stack(near, axis=1)
            closest = np.column_stack(closest)
            d1 = near[:, :, 0]
            d3 = near[:, :, 2]
            d8 = near[:, :, 7]
            first_distances.append(d1)
            scale = np.maximum(
                np.min(d1, axis=1, keepdims=True), 18.0
            )
            local_scale = np.maximum(
                np.min(d3, axis=1, keepdims=True), 35.0
            )
            inv = (near + 12.0) ** -3.5
            prob = _normalize(inv.sum(axis=2))
            kernel = np.exp(
                -np.minimum(
                    (near / (local_scale[:, :, None] * 0.93)) ** 2,
                    65.0,
                )
            )
            kprob = _normalize(kernel.sum(axis=2))
            knn_probs.append(prob)
            out.extend((
                prob, kprob,
                np.log1p(d1),
                np.log1p(d1 / scale),
                np.log1p(d3 / local_scale),
                np.log1p(d8 / local_scale),
            ))
            if metric_id in (0, 1, 2, 3):
                out.extend((
                    np.log1p(d3),
                    np.log1p(d8),
                    np.log1p(near[:, :, 1] / d1),
                    np.log1p(near[:, :, 4] / d1),
                ))
            if metric_id in (0, 1):
                other = ref[closest]
                diff = np.abs(query[:, None, :] - other)
                ctx = context[closest]
                out.extend((
                    diff[:, :, 0],
                    diff[:, :, 1],
                    diff[:, :, 2],
                    np.hypot(diff[:, :, 3], diff[:, :, 4]),
                    diff[:, :, 5],
                    diff[:, :, 9] != 0,
                    diff[:, :, 10] != 0,
                    diff[:, :, 13],
                    ctx[:, :, 0],
                    ctx[:, :, 1],
                    ctx[:, :, 4],
                    ctx[:, :, 5],
                    ctx[:, :, 8],
                    d1 / (ctx[:, :, 1] + 12.0),
                    d1 / (ctx[:, :, 8] + 12.0),
                    query[:, None, 0] - other[:, :, 0],
                ))
            if metric_id == 0:
                global_ids, global_dist = _nearest(d, 40)
                global_labels = y[global_ids]
                for k in (1, 3, 5, 11, 21, 40):
                    out.append(
                        _class_sum(
                            np.ones((len(query), k), dtype=np.float64),
                            global_labels[:, :k],
                        ) / k
                    )
                gd = np.sqrt(global_dist.astype(np.float64) + 1.0)
                for power in (1.5, 5.0):
                    weights = (gd + 10.0) ** -power
                    out.append(_normalize(_class_sum(weights, global_labels)))

        ids, valid = _pair_ids(*selected)
        rows, cols = np.nonzero(valid)
        dest = ids[rows, cols]
        a = query[rows]
        b = ref[dest]
        pf = _pair_features(a, b, grid)
        pc = _conditional_pairs(pf, a, b, y[dest], context[dest])
        pair_y = y[ids]
        pg = np.zeros(ids.shape, dtype=np.float64)
        ps = np.zeros(ids.shape, dtype=np.float64)
        pg[rows, cols] = generic.predict_proba(pf)[:, 1]
        ps[rows, cols] = conditional.predict_proba(pc)[:, 1]
        out.extend(_pair_summary(pg, valid, pair_y))
        out.extend(_pair_summary(ps, valid, pair_y))

        combined = np.sqrt(pg * ps)
        weights = np.where(
            valid,
            (combined / np.maximum(1.0 - combined, 0.008)) ** 2,
            0.0,
        )
        out.append(_normalize(_class_sum(weights, pair_y)))

        for k in (1, 3, 7, 15):
            order = np.argsort(-combined, axis=1, kind="stable")[:, :k]
            top_y = np.take_along_axis(pair_y, order, axis=1)
            top_p = np.take_along_axis(combined, order, axis=1)
            out.append(_normalize(_class_sum(top_p, top_y)))

        for j in (0, 4, 8, 12, 16, 20):
            grid_dist = np.full(ids.shape, 600.0, dtype=np.float64)
            grid_dist[rows, cols] = pf[:, 49 + j]
            out.append(np.column_stack([
                np.min(np.where(
                    (pair_y == c) & valid, grid_dist, 600.0
                ), axis=1)
                for c in range(7)
            ]))
            out.append(_normalize(_class_sum(
                np.exp(-grid_dist / 75.0) * valid, pair_y
            )))

        kp = np.stack(knn_probs, axis=2)
        out.extend((
            kp.mean(axis=2),
            kp.std(axis=2),
            kp.max(axis=2),
            kp.min(axis=2),
        ))
        fd = np.stack(first_distances, axis=2)
        out.append(
            np.mean(fd == fd.min(axis=1, keepdims=True), axis=2)
        )
        chunks.append(
            np.ascontiguousarray(np.stack(out, axis=2), dtype=np.float32)
        )
        del parts, selected, d
    return np.concatenate(chunks, axis=0)


_KERNELS = (
    (0, 145.0, 0.085, 0),
    (0, 330.0, 0.050, 1),
    (1, 170.0, 0.090, 0),
    (2, 260.0, 0.060, 1),
    (3, 205.0, 0.090, 0),
    (4, 215.0, 0.075, 1),
    (5, 230.0, 0.110, 0),
    (6, 120.0, 0.065, 1),
    (7, 260.0, 0.080, 0),
)


def _kernel_embedding(ref, metric):
    weights = (
        (9.0, 0.45, 2.25, 1.0, 10.0, 0.40, 10000.0, 0.0, 0.0),
        (3.24, 0.20, 0.50, 1.0, 2.0, 0.05, 900.0, 0.0, 0.0),
        (25.0, 1.0, 4.0, 1.0, 16.0, 0.75, 22500.0, 0.0, 0.0),
        (7.0, 0.45, 1.50, 1.0, 12.0, 0.30, 90000.0, 0.0, 0.0),
        (4.0, 0.65, 0.0, 1.0, 4.0, 0.0, 6400.0, 3000.0, 3.0),
        (10.0, 1.20, 4.0, 0.25, 30.0, 1.50, 25000.0, 0.0, 0.0),
        (2.0, 0.95, 0.35, 1.0, 0.75, 0.03, 250.0, 0.0, 0.0),
        (13.0, 0.30, 0.0, 1.0, 8.0, 0.15, 4900.0, 0.0, 7.0),
    )
    e, h, v, g, s, l, t, o, z = weights[metric]
    factors = np.sqrt(np.array([
        e, h, v, g, g, s, l, l, l, o, o, z
    ], dtype=np.float64))
    coords = ref[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13]]
    soil = np.eye(40, dtype=np.float64)[ref[:, 10].astype(np.int64)]
    return np.ascontiguousarray(
        np.column_stack((coords * factors, soil * np.sqrt(t * 0.5))),
        dtype=np.float64,
    )


def _fit_kernels(ref, y):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    target = np.eye(7, dtype=np.float64)[y]
    with torch.inference_mode():
        for w in range(4):
            ids = np.flatnonzero(ref[:, 9] == w)
            if len(ids) == 0:
                continue
            local = ref[ids]
            labels = target[ids]
            prior = labels.mean(axis=0)
            rhs = torch.as_tensor(
                np.ascontiguousarray(labels - prior),
                device=device,
                dtype=torch.float64,
            )
            coefs = []
            last_metric = -1
            for metric, scale, ridge, kind in _KERNELS:
                if metric != last_metric:
                    vec = _kernel_embedding(local, metric)
                    vec -= vec.mean(axis=0, keepdims=True)
                    z = torch.as_tensor(vec, device=device, dtype=torch.float64)
                    square = (z * z).sum(dim=1)
                    dist = torch.mm(z, z.T)
                    dist.mul_(-2.0)
                    dist.add_(square[:, None])
                    dist.add_(square[None, :])
                    dist.clamp_min_(0.0)
                    dist.fill_diagonal_(0.0)
                    dist.sqrt_()
                    last_metric = metric
                if kind == 0:
                    kernel = torch.exp(dist * (-1.0 / scale))
                else:
                    u = dist * (1.7320508075688772 / scale)
                    kernel = torch.exp(-u)
                    kernel.mul_(u.add_(1.0))
                    del u
                kernel.diagonal().add_(ridge)
                chol = torch.linalg.cholesky(kernel)
                alpha = torch.cholesky_solve(rhs, chol)
                coefs.append(
                    np.ascontiguousarray(alpha.cpu().numpy(), dtype=np.float64)
                )
                del kernel, chol, alpha
            models.append((w, ids, prior, coefs))
            del dist, z, square, rhs
    return models


def _kernel_features(q, ref, models):
    outputs = np.zeros((len(q), 7, len(_KERNELS)), dtype=np.float64)
    for w, ids, prior, coefs in models:
        rows = np.flatnonzero(q[:, 9] == w)
        if not len(rows):
            continue
        local = ref[ids]
        for start in range(0, len(rows), 48):
            selected = rows[start:start + 48]
            query = q[selected]
            parts = _metric_components(
                query.astype(np.float64), local.astype(np.float64)
            )
            distances = _distances(parts)
            index = 0
            for metric, d in enumerate(distances):
                root = np.sqrt(np.maximum(d, 0.0))
                while index < len(_KERNELS) and _KERNELS[index][0] == metric:
                    _, scale, _, kind = _KERNELS[index]
                    if kind == 0:
                        kernel = np.exp(-root / scale)
                    else:
                        u = root * (1.7320508075688772 / scale)
                        kernel = (1.0 + u) * np.exp(-u)
                    score = np.einsum(
                        "ij,jk->ik", kernel, coefs[index], optimize=False
                    )
                    outputs[selected, :, index] = score + prior
                    index += 1
            del parts, distances
    average = outputs.mean(axis=2)
    median = np.median(outputs, axis=2)
    extra = [
        average,
        median,
        outputs.std(axis=2),
        outputs.min(axis=2),
        outputs.max(axis=2),
        np.mean(outputs == outputs.max(axis=1, keepdims=True), axis=2),
        _normalize(np.maximum(average, 0.0) + 0.002),
        average - _strongest_other(average),
    ]
    return np.concatenate(
        (outputs, np.stack(extra, axis=2)), axis=2
    ).astype(np.float32)


def _strongest_other(p):
    best = np.max(p, axis=1, keepdims=True)
    second = np.partition(p, -2, axis=1)[:, -2, None]
    return np.where(p == best, second, best)


def _meta_features(geo, predictions, neighbors, kernels):
    base = np.stack(predictions, axis=2).astype(np.float64)
    forest = base[:, :, :5].mean(axis=2)
    boost = base[:, :, 5:].mean(axis=2)
    average = 0.72 * forest + 0.28 * boost
    gp = kernels[:, :, -2].astype(np.float64)
    knn = neighbors[:, :, -5].astype(np.float64)
    blend = 0.58 * average + 0.23 * gp + 0.19 * knn
    output = []
    for p in predictions:
        other = _strongest_other(p)
        output.extend((
            p,
            p - other,
            np.log((p + 0.002) / (other + 0.002)),
        ))

    output.extend((
        forest,
        boost,
        average,
        base.std(axis=2),
        base.max(axis=2),
        base.min(axis=2),
        forest - boost,
        forest - _strongest_other(forest),
        boost - _strongest_other(boost),
        average - _strongest_other(average),
        np.log((average + 0.001) / (_strongest_other(average) + 0.001)),
        np.mean(base == base.max(axis=1, keepdims=True), axis=2),
        np.sum(average[:, :, None] < average[:, None, :], axis=2),
        gp - forest,
        gp - boost,
        knn - gp,
        knn - forest,
        blend,
        blend - _strongest_other(blend),
        np.log((blend + 0.001) / (_strongest_other(blend) + 0.001)),
    ))

    transforms = [np.stack(output, axis=2), neighbors, kernels]
    context = [
        geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3],
        geo[:, 4], geo[:, 5], geo[:, 9], geo[:, 10],
        geo[:, 13], geo[:, 11], geo[:, 12],
        np.max(average, axis=1),
        np.max(forest, axis=1),
        np.max(boost, axis=1),
        np.sum(average * average, axis=1),
        -np.sum(average * np.log(average + 1e-12), axis=1),
        np.max(neighbors[:, :, 0], axis=1),
        np.max(gp, axis=1),
        np.max(knn, axis=1),
        np.sum(np.abs(forest - gp), axis=1),
        np.sum(np.abs(forest - knn), axis=1),
        np.sum(np.abs(forest - boost), axis=1),
    ]
    context = np.column_stack(context)
    transforms.append(
        np.broadcast_to(context[:, None, :], (len(geo), 7, context.shape[1]))
    )
    class_id = np.broadcast_to(
        np.arange(7, dtype=np.float32)[None, :, None], (len(geo), 7, 1)
    )
    transforms.append(class_id)
    transforms.append(
        np.broadcast_to(
            np.eye(7, dtype=np.float32)[None, :, :], (len(geo), 7, 7)
        )
    )

    order = np.argsort(-blend, axis=1, kind="stable")
    candidate = np.arange(7)[None, :]
    opponent = np.where(
        candidate == order[:, :1], order[:, 1:2], order[:, :1]
    )
    row = np.arange(len(geo))[:, None]
    rival = [
        opponent,
        forest[row, opponent],
        boost[row, opponent],
        average[row, opponent],
        gp[row, opponent],
        knn[row, opponent],
        blend[row, opponent],
    ]
    for values in (
        forest, boost, average, gp, knn,
        neighbors[:, :, 0], neighbors[:, :, 2],
        neighbors[:, :, 3], neighbors[:, :, 4],
    ):
        rival.append(values - values[row, opponent])
    transforms.append(np.stack(rival, axis=2))
    transforms.append(np.eye(7, dtype=np.float32)[opponent])
    result = np.concatenate(transforms, axis=2)
    return np.ascontiguousarray(
        result.reshape(len(geo) * 7, -1), dtype=np.float32
    ), blend


def _fit_meta(meta_x, y, seed):
    target = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
    settings = (
        (13, 0.050, 165, 55, 4.0, 0.55),
        (23, 0.042, 180, 80, 7.0, 0.67),
        (9, 0.060, 150, 45, 3.0, 0.83),
        (17, 0.042, 200, 100, 10.0, 0.40),
    )
    models = []
    for i, (leaves, rate, iters, minimum, l2, fraction) in enumerate(settings):
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            learning_rate=rate,
            max_iter=iters,
            min_samples_leaf=minimum,
            l2_regularization=l2,
            max_features=fraction,
            early_stopping=False,
            random_state=seed + 701 + i * 31,
        )
        model.fit(meta_x, target)
        models.append(model)
    return models


class Classifier:
    def __init__(self):
        self.models = []
        self.meta = []
        self.kernels = []

    def fit(self, X_train, y_train, seed):
        seed = int(seed)
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            y = np.asarray(y_train, dtype=np.int64).reshape(-1)
            geo, features = _features(X_train)
            geo = np.ascontiguousarray(geo)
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
                pair_models = _fit_pair(ref, labels, fold_seed, self.grid)
                neighbors = _neighbor_features(
                    geo[valid], ref, labels, pair_models, self.grid
                )
                del pair_models
                kernel_models = _fit_kernels(ref, labels)
                kernels = _kernel_features(geo[valid], ref, kernel_models)
                del kernel_models
                fold_meta, _ = _meta_features(
                    geo[valid], predictions, neighbors, kernels
                )
                if meta_x is None:
                    meta_x = np.empty(
                        (len(y), 7, fold_meta.shape[1]), dtype=np.float32
                    )
                meta_x[valid] = fold_meta.reshape(len(valid), 7, -1)
                del neighbors, kernels, fold_meta, predictions

            meta_x = meta_x.reshape(len(y) * 7, -1)
            self.meta = _fit_meta(meta_x, y, seed)
            del meta_x

            self.ref = geo
            self.y = y.copy()
            self.pair_models = _fit_pair(
                self.ref, self.y, seed + 9001, self.grid
            )
            self.kernels = _fit_kernels(self.ref, self.y)
            self.models, _ = _fit_base(
                features, self.y, seed + 12007, True
            )
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            geo, features = _features(X)
            predictions = _predict_base(self.models, features)
            neighbors = _neighbor_features(
                geo, self.ref, self.y, self.pair_models, self.grid
            )
            kernels = _kernel_features(geo, self.ref, self.kernels)
            meta_x, blend = _meta_features(
                geo, predictions, neighbors, kernels
            )
            probabilities = np.zeros((len(geo), 7), dtype=np.float64)
            for model in self.meta:
                probabilities += model.predict_proba(meta_x)[:, 1].reshape(
                    len(geo), 7
                )
            probabilities /= len(self.meta)
            probabilities = _normalize(probabilities)
            scores = 0.92 * probabilities + 0.08 * blend
            return np.argmax(scores, axis=1).astype(np.int64)
