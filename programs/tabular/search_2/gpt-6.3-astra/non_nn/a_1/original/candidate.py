import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


def _cols(*args):
    return np.ascontiguousarray(np.column_stack(args), dtype=np.float32)


def _normalize(a):
    return a / np.maximum(a.sum(axis=1, keepdims=True), 1e-30)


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
    tx = sn * np.tan(sr)
    ty = cs * np.tan(sr)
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
    geo = _cols(
        e, h, v, r, f, s, m, n, p, w, t, east, north,
        water, tx, ty, cs, sn,
    )

    raw = _cols(
        x, water, dh, rf, drf, h + r, h + f, r - h, f - h,
        angle, east, north, contrast, shade, av,
    )

    compact = _cols(
        e, r, f, h, v, water, s, m, n, p, east, north,
        dh, rf, drf, w, t, x[:, 10:14],
    )

    rich = _cols(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, e + v, dh, terrain, np.abs(terrain), av,
        cs, sn, east, north, angle, shade, contrast, shade_range,
        m - n, n - p, m + p, m + n, n + p,
        rf, drf, np.abs(drf), r + h, f + h, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        (r + f + h) / 3.0, np.hypot(r, f),
        e - 0.15 * h, e + 0.15 * h,
        e - 0.1 * r, e + 0.1 * r,
        e - 0.1 * f, e + 0.1 * f,
        e - 2.0 * s, e + 2.0 * s,
        h * east, h * north,
        v - h * np.tan(sr), v + h * np.tan(sr),
        np.log1p(h), np.log1p(r), np.log1p(f),
    )

    projected = _cols(
        e, e, r, f, h, v, water, dh, s, east, north,
        m, n, p, contrast, w, t, x[:, 10:14], x[:, 14:54],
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
        e + 0.06 * rf, e - 0.06 * rf,
        e + 0.06 * drf, e - 0.06 * drf,
    )

    boost = _cols(
        x[:, :10], w, t, x[:, 10:14], x[:, 14:54],
        water, dh, av, terrain, east, north, cs, sn,
        angle, shade, contrast, shade_range,
        rf, drf, h + r, h + f, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        e + 0.15 * r, e - 0.15 * r,
        e + 0.15 * f, e - 0.15 * f,
        e + 0.15 * h, e - 0.15 * h,
        v - h * np.tan(sr), v + h * np.tan(sr),
    )

    spatial = _cols(
        e, e, e, r, r, f, f, h, v, water, s, east, north,
        w, t, x[:, 10:14], x[:, 14:54],
        rf, drf, np.hypot(r, f),
        r + h, r - h, f + h, f - h,
        e + 0.4 * h, e - 0.4 * h,
        e + 0.08 * r, e - 0.08 * r,
        e + 0.08 * f, e - 0.08 * f,
        water + 0.12 * h, water - 0.12 * h,
        r + 2 * e, r - 2 * e, f + 2 * e, f - 2 * e,
        np.hypot(r, h), np.hypot(f, h),
    )
    return geo, (raw, compact, rich, projected, boost, spatial)


def _forest_probability(model, X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    result = np.zeros((len(X), 7), dtype=np.float64)
    for tree in model.estimators_:
        result += tree.tree_.predict(X).reshape(len(X), 7)
    return result / len(model.estimators_)


def _base_models(seed, final):
    scale = 2 if final else 1
    specs = (
        (0, ExtraTreesClassifier, 300, 0.24, "gini", 11),
        (1, ExtraTreesClassifier, 280, 0.58, "entropy", 23),
        (2, RandomForestClassifier, 240, 0.19, "gini", 37),
        (3, ExtraTreesClassifier, 300, 0.30, "gini", 41),
        (5, ExtraTreesClassifier, 300, 0.39, "entropy", 47),
    )
    models = []
    for fid, cls, count, fraction, criterion, offset in specs:
        models.append((
            fid,
            cls(
                n_estimators=count * scale,
                max_features=fraction,
                criterion=criterion,
                min_samples_leaf=1,
                random_state=seed + offset,
                n_jobs=1,
            ),
        ))
    for fid, rate, iters, leaves, minimum, l2, fraction, offset in (
        (4, 0.103, 340, 31, 10, 0.18, 0.80, 53),
        (1, 0.085, 390, 23, 13, 0.35, 0.88, 67),
    ):
        models.append((
            fid,
            HistGradientBoostingClassifier(
                learning_rate=rate,
                max_iter=iters,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=l2,
                max_features=fraction,
                early_stopping=False,
                random_state=seed + offset,
            ),
        ))
    return models


def _model_probability(model, X):
    if isinstance(model, HistGradientBoostingClassifier):
        return model.predict_proba(X)
    return _forest_probability(model, X)


def _fit_base(features, y, seed, final, validation=None):
    trained = []
    predictions = []
    for fid, model in _base_models(seed, final):
        model.fit(features[fid], y)
        if validation is not None:
            predictions.append(_model_probability(model, validation[fid]))
        if final:
            trained.append((fid, model))
    return trained, predictions


def _predict_base(models, features):
    return [_model_probability(model, features[fid]) for fid, model in models]


class _Lattice:
    def __init__(self, geo):
        self.radius = 14
        self.limit = self.radius * 30 + 1
        self.maximum = int(np.max(geo[:, [1, 3, 4]])) + 90
        offsets = []
        for i in range(1, self.radius + 1):
            for j in range(i + 1):
                if i * i + j * j <= self.radius * self.radius:
                    offsets.append((i, j))
        offsets.sort(key=lambda z: z[0] ** 2 + z[1] ** 2)
        self.dx = np.array([a * 30 for a, b in offsets], dtype=np.float32)
        self.dy = np.array([b * 30 for a, b in offsets], dtype=np.float32)
        self.dist = np.hypot(self.dx, self.dy)
        self.decay = np.exp(-self.dist / 95.0).astype(np.float32)
        side = self.maximum // 30 + 2
        axis = np.arange(-side, side + 1, dtype=np.int32)
        u, v = np.meshgrid(axis, axis)
        u = u.ravel()
        v = v.ravel()
        d = 30.0 * np.sqrt((u * u + v * v).astype(np.float64))
        observed = geo[:, [1, 3, 4]].astype(np.int32).ravel()
        rounded = np.rint(d).astype(np.int32)
        floored = np.floor(d).astype(np.int32)
        round_hits = np.isin(observed, np.unique(rounded)).sum()
        floor_hits = np.isin(observed, np.unique(floored)).sum()
        self.rounding = round_hits >= floor_hits
        first = rounded if self.rounding else floored
        keep = first <= self.maximum
        first = first[keep]
        u = u[keep]
        v = v[keep]
        self.multiplicity = np.bincount(
            first, minlength=self.maximum + 1
        ).astype(np.float32)
        stride = self.limit + 1
        size = (self.maximum + 1) * stride
        table = np.zeros((len(offsets), size), dtype=np.uint8)
        for k, (i, j) in enumerate(offsets):
            d2 = 30.0 * np.sqrt(
                ((u + i) ** 2 + (v + j) ** 2).astype(np.float64)
            )
            if self.rounding:
                second = np.rint(d2).astype(np.int32)
            else:
                second = np.floor(d2).astype(np.int32)
            delta = second - first
            good = (delta >= 0) & (delta <= self.limit)
            keys = first[good] * stride + delta[good]
            table[k, keys] = 1
        self.table = np.ascontiguousarray(table.T)

    def _lookup(self, a, b):
        low = np.minimum(a, b).astype(np.int32)
        delta = np.abs(a - b).astype(np.int32)
        valid = (low <= self.maximum) & (delta <= self.limit)
        keys = np.where(valid, low * (self.limit + 1) + delta, 0)
        result = self.table[keys].astype(bool)
        result[~valid] = False
        return result

    def features(self, a, b):
        r = self._lookup(a[:, 3], b[:, 3])
        f = self._lookup(a[:, 4], b[:, 4])
        h = self._lookup(a[:, 1], b[:, 1])
        rf = r & f
        rh = r & h
        fh = f & h
        all_three = rf & h
        any_two = rf | rh | fh
        lower = np.maximum.reduce((
            np.abs(a[:, 3] - b[:, 3]),
            np.abs(a[:, 4] - b[:, 4]),
            np.abs(a[:, 1] - b[:, 1]),
        ))
        possible = self.dist[None, :] >= lower[:, None] - 1.1
        e = np.abs(a[:, 0] - b[:, 0])
        gx = np.abs(a[:, 14] + b[:, 14])[:, None] * 0.5
        gy = np.abs(a[:, 15] + b[:, 15])[:, None] * 0.5
        dx = self.dx[None, :]
        dy = self.dy[None, :]
        target = e[:, None]
        err = np.minimum(
            np.abs(target - (gx * dx + gy * dy)),
            np.abs(target - np.abs(gx * dx - gy * dy)),
        )
        err = np.minimum(
            err,
            np.minimum(
                np.abs(target - (gx * dy + gy * dx)),
                np.abs(target - np.abs(gx * dy - gy * dx)),
            ),
        )
        turn = np.hypot(a[:, 14] - b[:, 14], a[:, 15] - b[:, 15])
        scale = 2.0 + self.dist[None, :] * (
            0.027 + 0.12 * turn[:, None]
        )
        scaled_err = err / scale
        plausibility = self.decay[None, :] * np.exp(
            -np.minimum(scaled_err, 15.0)
        )
        out = []
        for mask in (r, f, h, rf, rh, fh, any_two, all_three):
            mask = mask & possible
            nearest = np.where(
                mask.any(axis=1),
                self.dist[np.argmax(mask, axis=1)],
                600.0,
            )
            out.append(nearest)
            out.append((mask * self.decay[None, :]).sum(axis=1))
            out.append(np.max(plausibility * mask, axis=1))
            if mask is not None and len(out) >= 12:
                out.append(np.min(np.where(mask, scaled_err, 30.0), axis=1))
        for col in (1, 3, 4):
            aa = np.minimum(a[:, col].astype(np.int32), self.maximum)
            bb = np.minimum(b[:, col].astype(np.int32), self.maximum)
            out.append(np.minimum(self.multiplicity[aa], self.multiplicity[bb]))
            out.append(np.maximum(self.multiplicity[aa], self.multiplicity[bb]))
        return _cols(*out)


def _metric_components(q, ref):
    def squared(i):
        z = q[:, i, None] - ref[None, :, i]
        return z * z

    e = squared(0)
    h = squared(1)
    v = squared(2)
    r = squared(3)
    f = squared(4)
    slope = squared(5)
    light = squared(6) + squared(7) + squared(8)
    wild = (q[:, 9, None] != ref[None, :, 9]).astype(np.float32)
    soil = (q[:, 10, None] != ref[None, :, 10]).astype(np.float32)
    orient = squared(11) + squared(12)
    water = squared(13)
    return e, h, v, r, f, slope, light, wild, soil, orient, water


def _distances(parts):
    e, h, v, r, f, s, l, w, t, o, z = parts
    g = r + f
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
        np.maximum(np.maximum(r, f), h) + 4.0 * e
        + 0.15 * g + 0.7 * v + 1800.0 * o
        + 2500.0 * t + 6250000.0 * w
    )
    yield (
        0.45 * g + 20.0 * e + 0.65 * h + 2.0 * v
        + 10000.0 * o + 360000.0 * t + 6250000.0 * w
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


def _pair_ids(first, second, third, geometric):
    ids = np.concatenate((
        _nearest(first, 30)[0],
        _nearest(second, 16)[0],
        _nearest(third, 12)[0],
        _nearest(geometric, 16)[0],
    ), axis=1)
    ids.sort(axis=1)
    valid = np.ones(ids.shape, dtype=bool)
    valid[:, 1:] = ids[:, 1:] != ids[:, :-1]
    return ids, valid


def _pair_features(a, b, lattice):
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
        10.0 + common * np.tan(np.deg2rad(np.minimum(slope_mean, 70.0)))
    )
    avg_h = 0.5 * (a[:, 1] + b[:, 1])
    min_h = np.minimum(a[:, 1], b[:, 1])
    avg_v = 0.5 * (np.abs(a[:, 2]) + np.abs(b[:, 2]))
    sign_v = (a[:, 2] < 0.0) != (b[:, 2] < 0.0)
    min_rf = np.minimum(r, f)
    max_rf = np.maximum(r, f)
    turn = np.hypot(delta[:, 14], delta[:, 15])
    aspect = np.hypot(delta[:, 16], delta[:, 17])
    gradient = 0.5 * np.hypot(
        a[:, 14] + b[:, 14], a[:, 15] + b[:, 15]
    )
    required = e / (gradient + 0.035)
    basic = _cols(
        e, h, v, r, f, s, m, n, p, wild, soil, orient, water,
        planar, light, distance, slope_mean, slope_max, common,
        vertical_ratio, slope_ratio, avg_h, min_h, avg_v, sign_v,
        r == 0.0, f == 0.0, h == 0.0, min_rf, max_rf,
        np.abs(r - f), np.abs(e - water),
        e / (planar + 25.0), h / (planar + 25.0),
        np.maximum(common, 3.0 * e),
        np.sqrt(planar * planar + 4.0 * e * e + 0.25 * h * h),
        np.sqrt(planar * planar + 16.0 * e * e + h * h),
        turn, aspect, gradient, required,
        np.maximum(common, required),
        required / (common + 30.0),
        np.abs(e - common * gradient),
        water == 0.0,
        np.minimum(a[:, 3], b[:, 3]),
        np.minimum(a[:, 4], b[:, 4]),
        np.abs((a[:, 0] - b[:, 0]) + (a[:, 2] - b[:, 2])),
        np.abs((a[:, 3] - b[:, 3]) + (a[:, 4] - b[:, 4])),
        np.abs((a[:, 3] - b[:, 3]) - (a[:, 4] - b[:, 4])),
    )
    return np.ascontiguousarray(
        np.concatenate((basic, lattice.features(a, b)), axis=1),
        dtype=np.float32,
    )


def _fit_pair(ref, y, seed, lattice):
    features = []
    targets = []
    for start in range(0, len(ref), 64):
        stop = min(start + 64, len(ref))
        q = ref[start:stop]
        parts = _metric_components(q, ref)
        selected = []
        rows = np.arange(len(q))
        cols = np.arange(start, stop)
        for j, d in enumerate(_distances(parts)):
            if j in (0, 1, 2, 6):
                d[rows, cols] = np.inf
                selected.append(d)
            if j == 6:
                break
        ids, mask = _pair_ids(*selected)
        ii, jj = np.nonzero(mask)
        ia = ii + start
        ib = ids[ii, jj]
        keep = ia < ib
        if np.any(keep):
            ia = ia[keep]
            ib = ib[keep]
            features.append(_pair_features(ref[ia], ref[ib], lattice))
            targets.append(y[ia] == y[ib])
        del parts, selected, d
    xp = np.concatenate(features, axis=0)
    yp = np.concatenate(targets, axis=0)
    del features, targets
    model = HistGradientBoostingClassifier(
        learning_rate=0.078,
        max_iter=175,
        max_leaf_nodes=19,
        min_samples_leaf=80,
        l2_regularization=6.0,
        max_features=0.78,
        early_stopping=False,
        random_state=seed + 101,
    )
    model.fit(xp, yp)
    return model


def _class_sum(weights, labels):
    return np.column_stack([
        np.sum(weights * (labels == c), axis=1) for c in range(7)
    ])


def _neighbor_features(q, ref, y, pair_model, lattice):
    chunks = []
    class_indices = [np.flatnonzero(y == c) for c in range(7)]
    for start in range(0, len(q), 64):
        query = q[start:start + 64]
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
                ids, values = _nearest(d[:, indices], 12)
                near.append(np.sqrt(values + 1.0))
                closest.append(indices[ids[:, 0]])
            near = np.stack(near, axis=1).astype(np.float64)
            closest = np.column_stack(closest)
            d1 = near[:, :, 0]
            d3 = near[:, :, 2]
            d8 = near[:, :, 7]
            first_distances.append(d1)
            scale = np.maximum(np.min(d1, axis=1, keepdims=True), 18.0)
            local_scale = np.maximum(np.min(d3, axis=1, keepdims=True), 35.0)
            inv = (near + 12.0) ** -3.5
            prob = _normalize(inv.sum(axis=2))
            kernel = np.exp(
                -np.minimum(
                    (near / (local_scale[:, :, None] * 0.93)) ** 2, 65.0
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
            if metric_id in (0, 1, 2, 3, 6):
                out.extend((
                    np.log1p(d3),
                    np.log1p(d8),
                    np.log1p(near[:, :, 1] / d1),
                    np.log1p(near[:, :, 4] / d1),
                ))
            if metric_id in (0, 1):
                other = ref[closest]
                diff = np.abs(query[:, None, :] - other)
                out.extend((
                    diff[:, :, 0], diff[:, :, 1], diff[:, :, 2],
                    np.hypot(diff[:, :, 3], diff[:, :, 4]),
                    diff[:, :, 5], diff[:, :, 9] != 0,
                    diff[:, :, 10] != 0, diff[:, :, 13],
                    query[:, None, 0] - other[:, :, 0],
                ))
            if metric_id in (0, 6):
                global_ids, global_dist = _nearest(d, 40)
                global_labels = y[global_ids]
                gd = np.sqrt(global_dist.astype(np.float64) + 1.0)
                for k in (1, 3, 5, 11, 21, 40):
                    out.append(
                        _class_sum(
                            np.ones((len(query), k), dtype=np.float64),
                            global_labels[:, :k],
                        ) / k
                    )
                for power in (1.5, 5.0):
                    weights = (gd + 10.0) ** -power
                    out.append(_normalize(_class_sum(weights, global_labels)))
                for k in (1, 3, 8, 20):
                    out.append(np.broadcast_to(
                        np.log1p(gd[:, k - 1, None]), d1.shape
                    ))

        ids, valid = _pair_ids(*selected)
        ii, jj = np.nonzero(valid)
        pair_x = _pair_features(query[ii], ref[ids[ii, jj]], lattice)
        pair_prob = np.zeros(ids.shape, dtype=np.float64)
        pair_prob[ii, jj] = np.clip(
            pair_model.predict_proba(pair_x)[:, 1], 0.005, 0.995
        )
        pair_y = y[ids]
        odds = pair_prob / (1.0 - pair_prob)
        pair_votes = []
        for power in (0.7, 1.3, 2.3, 4.0):
            vote = _normalize(_class_sum(odds ** power, pair_y))
            pair_votes.append(vote)
            out.append(vote)

        sorted_scores = []
        for c in range(7):
            scores = np.where((pair_y == c) & valid, pair_prob, 0.0)
            sorted_scores.append(np.sort(scores, axis=1)[:, -8:])
        sorted_scores = np.stack(sorted_scores, axis=1)
        out.extend((
            sorted_scores[:, :, -1],
            sorted_scores[:, :, -2],
            sorted_scores[:, :, -3],
            sorted_scores[:, :, -5],
            sorted_scores[:, :, -8],
            sorted_scores[:, :, -3:].mean(axis=2),
            sorted_scores.mean(axis=2),
        ))
        for cutoff in (0.45, 0.65, 0.80, 0.90):
            counts = _class_sum(
                ((pair_prob >= cutoff) & valid).astype(np.float64), pair_y
            )
            out.append(counts)
            out.append(_normalize(counts))
        for k in (1, 3, 7, 15):
            order = np.argsort(-pair_prob, axis=1, kind="stable")[:, :k]
            labels = np.take_along_axis(pair_y, order, axis=1)
            values = np.take_along_axis(odds, order, axis=1)
            out.append(_normalize(_class_sum(values, labels)))
        for scale in (0.0, 0.5, 0.75):
            weights = np.maximum(pair_prob - scale, 0.0) ** 2
            out.append(_normalize(_class_sum(weights, pair_y)))
        pair_best = np.max(pair_prob, axis=1, keepdims=True)
        out.append(np.broadcast_to(pair_best, (len(query), 7)))
        out.append(np.broadcast_to(
            np.sum(pair_prob >= 0.75, axis=1, keepdims=True),
            (len(query), 7),
        ))
        kp = np.stack(knn_probs, axis=2)
        out.extend((
            kp.mean(axis=2), kp.std(axis=2), kp.max(axis=2),
            kp.min(axis=2), np.mean(np.stack(pair_votes, axis=2), axis=2),
        ))
        fd = np.stack(first_distances, axis=2)
        out.append(np.mean(fd == fd.min(axis=1, keepdims=True), axis=2))
        chunks.append(
            np.ascontiguousarray(np.stack(out, axis=2), dtype=np.float32)
        )
        del parts, selected, pair_x, d
    return np.concatenate(chunks, axis=0)


_KERNEL_SPECS = (
    (
        (68.0, 300.0, 95.0, 210.0, 210.0, 28.0, 0.48, 0.48, 130.0),
        0.65, 0.040, 0,
    ),
    (
        (135.0, 510.0, 180.0, 330.0, 330.0, 52.0, 0.90, 0.90, 240.0),
        0.32, 0.018, 1,
    ),
    (
        (45.0, 175.0, 70.0, 340.0, 340.0, 19.0, 0.31, 0.31, 90.0),
        1.10, 0.075, 0,
    ),
    (
        (105.0, 240.0, 140.0, 175.0, 175.0, 40.0, 0.65, 0.65, 155.0),
        0.18, 0.055, 2,
    ),
)


def _kernel_coordinates(geo, scales):
    indices = [0, 1, 2, 3, 4, 5, 11, 12, 13]
    return np.ascontiguousarray(
        geo[:, indices].astype(np.float64) /
        np.asarray(scales, dtype=np.float64)[None, :]
    )


def _torch_kernel(x, soil, penalty, kind):
    n = len(x)
    result = torch.empty((n, n), dtype=torch.float64, device=x.device)
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        d = torch.cdist(
            x[start:stop], x, p=2,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        d.square_()
        d.add_(
            (soil[start:stop, None] != soil[None, :]).to(torch.float64),
            alpha=penalty * penalty,
        )
        d.sqrt_()
        if kind == 0:
            k = torch.exp(-d)
        elif kind == 1:
            k = (1.0 + d) * torch.exp(-d)
        else:
            k = (1.0 + d.square() * 0.5).reciprocal()
        result[start:stop] = k
    return result


def _numpy_kernel(x, ref, soil, ref_soil, penalty, kind):
    d = cdist(x, ref, metric="sqeuclidean")
    d += (soil[:, None] != ref_soil[None, :]) * (penalty * penalty)
    np.sqrt(d, out=d)
    if kind == 0:
        return np.exp(-d)
    if kind == 1:
        return (1.0 + d) * np.exp(-d)
    return 1.0 / (1.0 + 0.5 * d * d)


class _KernelBank:
    def __init__(self):
        self.groups = {}

    def fit(self, geo, y):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.groups = {}
        for region in range(4):
            idx = np.flatnonzero(geo[:, 9] == region)
            if len(idx) == 0:
                continue
            g = geo[idx]
            labels = np.eye(7, dtype=np.float64)[y[idx]]
            prior = labels.mean(axis=0)
            soil = np.ascontiguousarray(g[:, 10], dtype=np.int64)
            ts = torch.as_tensor(soil, device=device)
            target = np.column_stack((
                labels - prior[None, :],
                np.ones(len(g), dtype=np.float64),
            ))
            ty = torch.as_tensor(target, dtype=torch.float64, device=device)
            fitted = []
            for scales, penalty, ridge, kind in _KERNEL_SPECS:
                coords = _kernel_coordinates(g, scales)
                tx = torch.as_tensor(coords, dtype=torch.float64, device=device)
                k = _torch_kernel(tx, ts, penalty, kind)
                k.diagonal().add_(ridge)
                factor = torch.linalg.cholesky(k)
                alpha = torch.cholesky_solve(ty, factor)
                coef = np.ascontiguousarray(alpha.cpu().numpy().T)
                fitted.append((coords, coef))
                del tx, k, factor, alpha
            self.groups[region] = (soil, prior, fitted)
            del ts, ty
        return self

    def predict(self, geo):
        n = len(geo)
        results = [
            np.zeros((n, 7), dtype=np.float64) for _ in _KERNEL_SPECS
        ]
        details = [
            np.zeros((n, 7), dtype=np.float64)
            for _ in range(3 * len(_KERNEL_SPECS))
        ]
        for region, (soil, prior, fitted) in self.groups.items():
            idx = np.flatnonzero(geo[:, 9] == region)
            if not len(idx):
                continue
            for j, spec in enumerate(_KERNEL_SPECS):
                scales, penalty, ridge, kind = spec
                coords, coef = fitted[j]
                for start in range(0, len(idx), 96):
                    rows = idx[start:start + 96]
                    q = geo[rows]
                    x = _kernel_coordinates(q, scales)
                    k = _numpy_kernel(
                        x, coords, q[:, 10], soil, penalty, kind
                    )
                    values = np.column_stack([
                        np.sum(k * coef[c][None, :], axis=1)
                        for c in range(8)
                    ])
                    raw = values[:, :7] + prior[None, :]
                    support = values[:, 7, None]
                    adjusted = raw - (1.0 - support) * prior[None, :]
                    results[j][rows] = _normalize(
                        np.maximum(raw, 0.0) + 0.001
                    )
                    details[j * 3][rows] = raw
                    details[j * 3 + 1][rows] = adjusted
                    details[j * 3 + 2][rows] = np.broadcast_to(
                        support, (len(rows), 7)
                    )
        return results, details


def _strongest_other(p):
    best = np.max(p, axis=1, keepdims=True)
    second = np.partition(p, -2, axis=1)[:, -2, None]
    return np.where(p == best, second, best)


def _meta_features(geo, predictions, neighbors, kernels, kernel_details):
    base = np.stack(predictions, axis=2).astype(np.float64)
    forest = base[:, :, :5].mean(axis=2)
    boost = base[:, :, 5:].mean(axis=2)
    kernel = np.stack(kernels, axis=2)
    kp = kernel.mean(axis=2)
    average = 0.62 * forest + 0.23 * boost + 0.15 * kp
    output = []
    for p in predictions + kernels:
        other = _strongest_other(p)
        output.extend((
            p, p - other, np.log((p + 0.002) / (other + 0.002)),
        ))
    output.extend((
        forest, boost, kp, average,
        base.std(axis=2), base.max(axis=2), base.min(axis=2),
        kernel.std(axis=2), kernel.max(axis=2), kernel.min(axis=2),
        forest - boost, forest - kp, boost - kp,
        forest - _strongest_other(forest),
        boost - _strongest_other(boost),
        kp - _strongest_other(kp),
        average - _strongest_other(average),
        np.log((average + 0.001) / (_strongest_other(average) + 0.001)),
        np.mean(base == base.max(axis=1, keepdims=True), axis=2),
        np.mean(kernel == kernel.max(axis=1, keepdims=True), axis=2),
        np.sum(average[:, :, None] < average[:, None, :], axis=2),
    ))
    output.extend(kernel_details)
    spatial = neighbors[:, :, -2]
    knn = neighbors[:, :, -6]
    consensus = (
        0.49 * average + 0.26 * spatial + 0.17 * knn + 0.08 * kp
    )
    for p in (spatial, knn, consensus):
        output.extend((
            p, p - _strongest_other(p),
            np.log((p + 0.002) / (_strongest_other(p) + 0.002)),
            p - average,
        ))

    transforms = [np.stack(output, axis=2), neighbors]
    context = _cols(
        geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3],
        geo[:, 4], geo[:, 5], geo[:, 9], geo[:, 10],
        geo[:, 13], geo[:, 11], geo[:, 12],
        np.max(average, axis=1),
        np.max(forest, axis=1),
        np.max(boost, axis=1),
        np.max(kp, axis=1),
        np.max(spatial, axis=1),
        np.sum(average * average, axis=1),
        -np.sum(average * np.log(average + 1e-12), axis=1),
        np.max(neighbors[:, :, 0], axis=1),
        np.max(consensus, axis=1),
        np.sum(np.abs(forest - boost), axis=1),
        np.sum(np.abs(forest - spatial), axis=1),
        np.sum(np.abs(forest - kp), axis=1),
    )
    transforms.append(
        np.broadcast_to(context[:, None, :], (len(geo), 7, context.shape[1]))
    )
    transforms.append(np.broadcast_to(
        np.arange(7, dtype=np.float32)[None, :, None], (len(geo), 7, 1)
    ))
    transforms.append(np.broadcast_to(
        np.eye(7, dtype=np.float32)[None, :, :], (len(geo), 7, 7)
    ))
    result = np.ascontiguousarray(
        np.concatenate(transforms, axis=2), dtype=np.float32
    )
    compact = np.stack((
        forest, boost, kp, average, spatial, knn, consensus,
        base.std(axis=2), kernel.std(axis=2),
        neighbors[:, :, 0], neighbors[:, :, 1],
        neighbors[:, :, 2], neighbors[:, :, 3],
        neighbors[:, :, 4], neighbors[:, :, 5],
        neighbors[:, :, 6], neighbors[:, :, 7],
        neighbors[:, :, -1], neighbors[:, :, -5],
        neighbors[:, :, -4], neighbors[:, :, -3],
        *predictions, *kernels,
    ), axis=2)
    return result, average, consensus, np.asarray(compact, dtype=np.float32)


def _comparison_features(compact, geo, rows, left, right):
    a = compact[rows, left]
    b = compact[rows, right]
    diff = a - b
    ratios = np.log((a[:, :11] + 0.003) / (b[:, :11] + 0.003))
    return _cols(
        a, b, diff, ratios,
        left, right,
        np.eye(7, dtype=np.float32)[left],
        np.eye(7, dtype=np.float32)[right],
        geo[rows, :14],
    )


def _fit_comparisons(compact, consensus, geo, y, seed):
    order = np.argsort(-consensus, axis=1, kind="stable")[:, :3]
    row_list = []
    left_list = []
    right_list = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        mask = (order[:, i] == y) | (order[:, j] == y)
        rows = np.flatnonzero(mask)
        row_list.extend((rows, rows))
        left_list.extend((order[rows, i], order[rows, j]))
        right_list.extend((order[rows, j], order[rows, i]))
    rows = np.concatenate(row_list)
    left = np.concatenate(left_list)
    right = np.concatenate(right_list)
    x = _comparison_features(compact, geo, rows, left, right)
    target = y[rows] == left
    models = []
    for j, (leaves, rate, iterations, minimum, l2) in enumerate((
        (9, 0.055, 140, 100, 8.0),
        (15, 0.042, 165, 120, 12.0),
    )):
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            learning_rate=rate,
            max_iter=iterations,
            min_samples_leaf=minimum,
            l2_regularization=l2,
            max_features=0.68,
            early_stopping=False,
            random_state=seed + 131 * j,
        )
        model.fit(x, target)
        models.append(model)
    return models


def _compare(models, compact, consensus, geo, scores):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    candidates = np.argsort(-consensus, axis=1, kind="stable")[:, :3]
    eligible = (
        np.any(candidates == order[:, 0, None], axis=1)
        & np.any(candidates == order[:, 1, None], axis=1)
    )
    rows = np.flatnonzero(eligible)
    if len(rows) == 0:
        return scores
    left = order[rows, 0]
    right = order[rows, 1]
    x = _comparison_features(
        compact, geo,
        np.concatenate((rows, rows)),
        np.concatenate((left, right)),
        np.concatenate((right, left)),
    )
    p = np.zeros(len(rows), dtype=np.float64)
    for model in models:
        pred = model.predict_proba(x)[:, 1]
        p += 0.5 * (pred[:len(rows)] + 1.0 - pred[len(rows):])
    p /= len(models)
    total = scores[rows, left] + scores[rows, right]
    current = scores[rows, left] / np.maximum(total, 1e-15)
    adjusted = 0.73 * current + 0.27 * p
    scores[rows, left] = total * adjusted
    scores[rows, right] = total * (1.0 - adjusted)
    return scores


class Classifier:
    def __init__(self):
        self.models = []
        self.meta = []
        self.comparisons = []

    def fit(self, X_train, y_train, seed):
        seed = int(seed)
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            y = np.asarray(y_train, dtype=np.int64).reshape(-1)
            geo, features = _features(X_train)
            self.lattice = _Lattice(geo)
            splitter = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=seed
            )
            meta_x = None
            compact_x = None
            consensus_x = np.empty((len(y), 7), dtype=np.float64)
            for fold, (train, valid) in enumerate(splitter.split(geo, y)):
                fold_seed = seed + 1009 * (fold + 1)
                train_features = tuple(a[train] for a in features)
                valid_features = tuple(a[valid] for a in features)
                _, predictions = _fit_base(
                    train_features, y[train], fold_seed, False, valid_features
                )
                del train_features, valid_features
                ref = geo[train]
                pair_model = _fit_pair(
                    ref, y[train], fold_seed, self.lattice
                )
                neighbors = _neighbor_features(
                    geo[valid], ref, y[train], pair_model, self.lattice
                )
                del pair_model
                bank = _KernelBank().fit(ref, y[train])
                kernels, details = bank.predict(geo[valid])
                del bank
                fold_meta, _, consensus, compact = _meta_features(
                    geo[valid], predictions, neighbors, kernels, details
                )
                if meta_x is None:
                    meta_x = np.empty(
                        (len(y), 7, fold_meta.shape[2]), dtype=np.float32
                    )
                    compact_x = np.empty(
                        (len(y), 7, compact.shape[2]), dtype=np.float32
                    )
                meta_x[valid] = fold_meta
                compact_x[valid] = compact
                consensus_x[valid] = consensus
                del neighbors, fold_meta, predictions, kernels, details, compact

            self.comparisons = _fit_comparisons(
                compact_x, consensus_x, geo, y, seed + 817
            )
            del compact_x, consensus_x
            meta_x = meta_x.reshape(len(y) * 7, -1)
            meta_y = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
            self.meta = []
            settings = (
                (13, 0.055, 160, 55, 4.0, 0.57),
                (23, 0.045, 180, 80, 7.0, 0.69),
                (9, 0.065, 145, 45, 3.0, 0.82),
                (15, 0.047, 170, 95, 9.0, 0.43),
            )
            for i, (leaves, rate, iters, minimum, l2, fraction) in enumerate(
                settings
            ):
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
                model.fit(meta_x, meta_y)
                self.meta.append(model)
            del meta_x, meta_y

            self.ref = geo
            self.y = y.copy()
            self.pair_model = _fit_pair(
                self.ref, self.y, seed + 9001, self.lattice
            )
            self.bank = _KernelBank().fit(self.ref, self.y)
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
                geo, self.ref, self.y, self.pair_model, self.lattice
            )
            kernels, details = self.bank.predict(geo)
            meta_x, average, consensus, compact = _meta_features(
                geo, predictions, neighbors, kernels, details
            )
            meta_x = meta_x.reshape(len(geo) * 7, -1)
            probabilities = np.zeros((len(geo), 7), dtype=np.float64)
            for model in self.meta:
                probabilities += model.predict_proba(meta_x)[:, 1].reshape(
                    len(geo), 7
                )
            probabilities = _normalize(probabilities / len(self.meta))
            scores = 0.91 * probabilities + 0.09 * average
            scores = _compare(
                self.comparisons, compact, consensus, geo, scores
            )
            return np.argmax(scores, axis=1).astype(np.int64)
