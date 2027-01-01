import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


def _columns(*arrays):
    return np.ascontiguousarray(np.column_stack(arrays), dtype=np.float32)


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
    shade_range = np.maximum(np.maximum(m, n), p) - np.minimum(
        np.minimum(m, n), p
    )
    terrain = np.arctan2(v, h + 1.0)
    ah = np.abs(terrain)
    angle = (a + 180.0) % 360.0
    geo = _columns(e, h, v, r, f, s, m, n, p, w, t, east, north, water)

    raw = _columns(
        x,
        water,
        dh,
        rf,
        drf,
        h + r,
        h + f,
        r - h,
        f - h,
        angle,
        east,
        north,
        contrast,
        shade,
        av,
    )

    compact = _columns(
        e, r, f, h, v, water, s, m, n, p,
        east, north, dh, rf, drf,
        w, t, x[:, 10:14],
    )

    rich = _columns(
        x[:, :10],
        w, t, x[:, 10:14], x[:, 14:54],
        water, e + v, dh, terrain, ah, av,
        cs, sn, east, north, angle,
        shade, contrast, shade_range,
        m - n, n - p, m + p, m + n, n + p,
        rf, drf, np.abs(drf),
        r + h, f + h, r - h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        (r + f + h) / 3.0,
        np.hypot(r, f),
        e - 0.15 * h, e + 0.15 * h,
        e - 0.1 * r, e + 0.1 * r,
        e - 0.1 * f, e + 0.1 * f,
        e - 2.0 * s, e + 2.0 * s,
        h * east, h * north,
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
    )
    return geo, (raw, compact, rich, projected, boost)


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
                n_estimators=360 * scale,
                max_features=0.24,
                criterion="gini",
                min_samples_leaf=1,
                random_state=seed + 11,
                n_jobs=1,
            ),
        ),
        (
            1,
            ExtraTreesClassifier(
                n_estimators=320 * scale,
                max_features=0.58,
                criterion="entropy",
                min_samples_leaf=1,
                random_state=seed + 23,
                n_jobs=1,
            ),
        ),
        (
            2,
            RandomForestClassifier(
                n_estimators=300 * scale,
                max_features=0.19,
                criterion="gini",
                min_samples_leaf=1,
                random_state=seed + 37,
                n_jobs=1,
            ),
        ),
        (
            3,
            ExtraTreesClassifier(
                n_estimators=360 * scale,
                max_features=0.30,
                criterion="gini",
                min_samples_leaf=1,
                random_state=seed + 41,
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


def _fit_base(features, y, seed, final, validation=None):
    trained = []
    predictions = []
    for feature_id, model in _base_models(seed, final):
        model.fit(features[feature_id], y)
        if validation is not None:
            vx = validation[feature_id]
            if isinstance(model, HistGradientBoostingClassifier):
                prob = model.predict_proba(vx)
            else:
                prob = _forest_probability(model, vx)
            predictions.append(prob)
        if final:
            trained.append((feature_id, model))
    return trained, predictions


def _predict_base(models, features):
    predictions = []
    for feature_id, model in models:
        vx = features[feature_id]
        if isinstance(model, HistGradientBoostingClassifier):
            prob = model.predict_proba(vx)
        else:
            prob = _forest_probability(model, vx)
        predictions.append(prob)
    return predictions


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


def _nearest(d, k):
    k = min(k, d.shape[1])
    ids = np.argpartition(d, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(d, ids, axis=1)
    order = np.lexsort((ids, values), axis=1)
    return (
        np.take_along_axis(ids, order, axis=1),
        np.take_along_axis(values, order, axis=1),
    )


def _pair_features(q, ref, ids):
    b = ref[ids]
    a = q[:, None, :]
    delta = np.abs(a - b)
    e, h, v, r, f, s, m, n, p = [
        delta[:, :, i] for i in range(9)
    ]
    wild = a[:, :, 9] != b[:, :, 9]
    soil = a[:, :, 10] != b[:, :, 10]
    orient = np.hypot(delta[:, :, 11], delta[:, :, 12])
    water = delta[:, :, 13]
    planar = np.hypot(r, f)
    light = np.sqrt(m * m + n * n + p * p)
    distance = np.sqrt(
        planar * planar + 9.0 * e * e + 0.45 * h * h
        + 2.25 * v * v + 10.0 * s * s + 0.40 * light * light
    )
    slope_mean = (a[:, :, 5] + b[:, :, 5]) * 0.5
    slope_max = np.maximum(a[:, :, 5], b[:, :, 5])
    common = np.maximum(np.maximum(r, f), h)
    vertical_ratio = e / (common + 30.0)
    slope_ratio = e / (10.0 + common * np.tan(
        np.deg2rad(np.minimum(slope_mean, 70.0))
    ))
    avg_h = 0.5 * (a[:, :, 1] + b[:, :, 1])
    min_h = np.minimum(a[:, :, 1], b[:, :, 1])
    avg_v = 0.5 * (np.abs(a[:, :, 2]) + np.abs(b[:, :, 2]))
    sign_v = (a[:, :, 2] < 0.0) != (b[:, :, 2] < 0.0)
    same_r = r == 0.0
    same_f = f == 0.0
    same_h = h == 0.0
    min_rf = np.minimum(r, f)
    max_rf = np.maximum(r, f)
    components = (
        e, h, v, r, f, s, m, n, p, wild, soil, orient, water,
        planar, light, distance, slope_mean, slope_max, common,
        vertical_ratio, slope_ratio, avg_h, min_h, avg_v, sign_v,
        same_r, same_f, same_h, min_rf, max_rf,
        np.abs(r - f), np.abs(e - water),
        e / (planar + 25.0),
        h / (planar + 25.0),
        np.maximum(common, 3.0 * e),
        np.sqrt(planar * planar + 4.0 * e * e + 0.25 * h * h),
        np.sqrt(planar * planar + 16.0 * e * e + h * h),
    )
    return np.ascontiguousarray(
        np.stack(components, axis=2).reshape(-1, len(components)),
        dtype=np.float32,
    )


def _pair_ids(d0, d1, d2):
    i0, _ = _nearest(d0, 24)
    i1, _ = _nearest(d1, 12)
    i2, _ = _nearest(d2, 12)
    ids = np.concatenate((i0, i1, i2), axis=1)
    sorted_ids = np.sort(ids, axis=1)
    valid = np.ones(sorted_ids.shape, dtype=bool)
    valid[:, 1:] = sorted_ids[:, 1:] != sorted_ids[:, :-1]
    return sorted_ids, valid


def _fit_pair(ref, y, seed):
    features = []
    targets = []
    for start in range(0, len(ref), 80):
        stop = min(start + 80, len(ref))
        q = ref[start:stop]
        parts = _metric_components(q, ref)
        iterator = _distances(parts)
        d0 = next(iterator)
        d1 = next(iterator)
        d2 = next(iterator)
        rows = np.arange(len(q))
        cols = np.arange(start, stop)
        d0[rows, cols] = np.inf
        d1[rows, cols] = np.inf
        d2[rows, cols] = np.inf
        ids, mask = _pair_ids(d0, d1, d2)
        pf = _pair_features(q, ref, ids)
        features.append(pf[mask.ravel()])
        targets.append((y[start:stop, None] == y[ids])[mask])
        del parts, iterator, d0, d1, d2
    Xp = np.concatenate(features, axis=0)
    yp = np.concatenate(targets, axis=0)
    del features, targets
    model = HistGradientBoostingClassifier(
        learning_rate=0.085,
        max_iter=145,
        max_leaf_nodes=19,
        min_samples_leaf=100,
        l2_regularization=5.0,
        max_features=0.85,
        early_stopping=False,
        random_state=seed + 101,
    )
    model.fit(Xp, yp)
    return model


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-20)


def _class_sum(weights, labels):
    return np.column_stack([
        np.sum(weights * (labels == c), axis=1) for c in range(7)
    ])


def _neighbor_features(q, ref, y, pair_model):
    chunks = []
    class_indices = [np.flatnonzero(y == c) for c in range(7)]
    for start in range(0, len(q), 80):
        query = q[start:start + 80]
        parts = _metric_components(query, ref)
        out = []
        knn_probs = []
        first_distances = []
        first_three = []
        for metric_id, d in enumerate(_distances(parts)):
            if metric_id < 3:
                first_three.append(d)
            near = []
            closest = []
            for indices in class_indices:
                sub = d[:, indices]
                ids, values = _nearest(sub, 12)
                near.append(np.sqrt(values + 1.0))
                closest.append(indices[ids[:, 0]])
            near = np.stack(near, axis=1).astype(np.float64)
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
                out.extend((
                    diff[:, :, 0],
                    diff[:, :, 1],
                    diff[:, :, 2],
                    np.hypot(diff[:, :, 3], diff[:, :, 4]),
                    diff[:, :, 5],
                    diff[:, :, 9] != 0,
                    diff[:, :, 10] != 0,
                    diff[:, :, 13],
                ))
            if metric_id == 0:
                global_ids, global_dist = _nearest(d, 32)
                global_labels = y[global_ids]
                for k in (1, 3, 5, 11, 21, 32):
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

        ids, valid = _pair_ids(*first_three)
        pair_x = _pair_features(query, ref, ids)
        pair_prob = pair_model.predict_proba(pair_x)[:, 1].reshape(ids.shape)
        pair_prob = np.clip(pair_prob, 0.005, 0.995)
        pair_y = y[ids]
        odds = pair_prob / (1.0 - pair_prob)
        pair_votes = []
        for power in (1.0, 2.0, 3.5):
            weights = (odds ** power) * valid
            vote = _normalize(_class_sum(weights, pair_y))
            pair_votes.append(vote)
            out.append(vote)

        sorted_scores = []
        for c in range(7):
            scores = np.where((pair_y == c) & valid, pair_prob, 0.0)
            sorted_scores.append(np.sort(scores, axis=1)[:, -5:])
        sorted_scores = np.stack(sorted_scores, axis=1)
        out.extend((
            sorted_scores[:, :, -1],
            sorted_scores[:, :, -2],
            sorted_scores[:, :, -3],
            sorted_scores[:, :, -5],
            sorted_scores.mean(axis=2),
        ))
        for cutoff in (0.50, 0.70, 0.85):
            counts = _class_sum(
                ((pair_prob >= cutoff) & valid).astype(np.float64), pair_y
            )
            out.append(counts)

        kp = np.stack(knn_probs, axis=2)
        out.extend((
            kp.mean(axis=2),
            kp.std(axis=2),
            kp.max(axis=2),
            kp.min(axis=2),
            np.mean(np.stack(pair_votes, axis=2), axis=2),
        ))
        fd = np.stack(first_distances, axis=2)
        out.append(
            np.mean(fd == fd.min(axis=1, keepdims=True), axis=2)
        )
        chunks.append(
            np.ascontiguousarray(np.stack(out, axis=2), dtype=np.float32)
        )
        del parts, first_three, d
    return np.concatenate(chunks, axis=0)


def _strongest_other(p):
    best = np.max(p, axis=1, keepdims=True)
    second = np.partition(p, -2, axis=1)[:, -2, None]
    return np.where(p == best, second, best)


def _meta_features(geo, predictions, neighbors):
    base = np.stack(predictions, axis=2).astype(np.float64)
    forest = base[:, :, :4].mean(axis=2)
    boost = base[:, :, 4:].mean(axis=2)
    average = 0.72 * forest + 0.28 * boost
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
    ))

    transforms = [np.stack(output, axis=2), neighbors]
    context = [
        geo[:, 0], geo[:, 1], geo[:, 2], geo[:, 3],
        geo[:, 4], geo[:, 5], geo[:, 9], geo[:, 10],
        geo[:, 13],
        np.max(average, axis=1),
        np.max(forest, axis=1),
        np.max(boost, axis=1),
        np.sum(average * average, axis=1),
        -np.sum(average * np.log(average + 1e-12), axis=1),
        np.max(neighbors[:, :, 0], axis=1),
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
            y = np.asarray(y_train, dtype=np.int64).reshape(-1)
            geo, features = _features(X_train)
            geo = np.ascontiguousarray(geo)
            splitter = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=int(seed)
            )
            meta_x = None
            for fold, (train, valid) in enumerate(splitter.split(geo, y)):
                fold_seed = int(seed) + 1009 * (fold + 1)
                train_features = tuple(a[train] for a in features)
                valid_features = tuple(a[valid] for a in features)
                _, predictions = _fit_base(
                    train_features, y[train], fold_seed, False, valid_features
                )
                del train_features, valid_features
                ref = geo[train]
                pair_model = _fit_pair(ref, y[train], fold_seed)
                neighbors = _neighbor_features(
                    geo[valid], ref, y[train], pair_model
                )
                fold_meta, _ = _meta_features(
                    geo[valid], predictions, neighbors
                )
                if meta_x is None:
                    meta_x = np.empty(
                        (len(y), 7, fold_meta.shape[1]), dtype=np.float32
                    )
                meta_x[valid] = fold_meta.reshape(len(valid), 7, -1)
                del pair_model, neighbors, fold_meta, predictions

            meta_x = meta_x.reshape(len(y) * 7, -1)
            meta_y = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
            self.meta = []
            settings = (
                (13, 0.055, 155, 55, 4.0, 0.60),
                (23, 0.045, 180, 80, 7.0, 0.72),
                (9, 0.065, 145, 45, 3.0, 0.85),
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
                    random_state=int(seed) + 701 + i * 31,
                )
                model.fit(meta_x, meta_y)
                self.meta.append(model)
            del meta_x, meta_y

            self.ref = geo
            self.y = y.copy()
            self.pair_model = _fit_pair(self.ref, self.y, int(seed) + 9001)
            self.models, _ = _fit_base(
                features, self.y, int(seed) + 12007, True
            )
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            geo, features = _features(X)
            predictions = _predict_base(self.models, features)
            neighbors = _neighbor_features(
                geo, self.ref, self.y, self.pair_model
            )
            meta_x, average = _meta_features(geo, predictions, neighbors)
            probabilities = np.zeros((len(geo), 7), dtype=np.float64)
            for model in self.meta:
                probabilities += model.predict_proba(meta_x)[:, 1].reshape(
                    len(geo), 7
                )
            probabilities /= len(self.meta)
            probabilities = _normalize(probabilities)
            scores = 0.88 * probabilities + 0.12 * average
            return np.argmax(scores, axis=1).astype(np.int64)
