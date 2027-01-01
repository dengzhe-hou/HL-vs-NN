import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold


def _features(X):
    X = np.asarray(X, dtype=np.float32, order="C")
    e, a, s, h, v, r, m, n, p, f = X[:, :10].T
    wild = X[:, 10:14]
    soil = X[:, 14:54]
    wi = wild.argmax(axis=1).astype(np.float32)
    si = soil.argmax(axis=1).astype(np.float32)

    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    east = np.sin(ar)
    north = np.cos(ar)
    sx = east * s
    sy = north * s
    water = e - v
    hd = np.hypot(h, v)
    av = np.abs(v)
    shade = (m + n + p) / 3.0

    compact = np.column_stack((
        e, a, s, h, v, r, m, n, p, f,
        water, hd, e + v, av,
        r + f, r - f, np.abs(r - f),
        h + r, h - r, h + f, h - f,
        r + f + h, np.minimum(r, f), np.maximum(r, f),
        east, north, sx, sy,
        shade, m - p, n - m, n - p,
        si, wi, wild, soil,
    )).astype(np.float32, copy=False)

    rich = np.column_stack((
        compact,
        np.abs(h - r), np.abs(h - f),
        np.minimum(h, r), np.minimum(h, f),
        np.maximum(h, r), np.maximum(h, f),
        r + f - h, r - f + h, f - r + h,
        r + hd, r - hd, f + hd, f - hd,
        r + 2.0 * f, r - 2.0 * f,
        2.0 * r + f, 2.0 * r - f,
        r + 2.0 * h, r - 2.0 * h,
        f + 2.0 * h, f - 2.0 * h,
        np.hypot(r, f), np.hypot(h, r), np.hypot(h, f),
        (r - f) / (r + f + 1.0),
        (h - r) / (h + r + 1.0),
        (h - f) / (h + f + 1.0),
        v / (h + 1.0), v / (hd + 1.0),
        np.arctan2(v, h + 0.1),
        e + 0.25 * h, e - 0.25 * h,
        e + 0.1 * r, e - 0.1 * r,
        e + 0.1 * f, e - 0.1 * f,
        water + 0.1 * r, water - 0.1 * r,
        water + 0.1 * f, water - 0.1 * f,
        e + 0.5 * v, e - 0.5 * v,
        e + 0.5 * hd, e - 0.5 * hd,
        e + 4.0 * s, e - 4.0 * s,
        m + n, n + p, m + p,
        m - 2.0 * n + p,
        np.maximum(np.maximum(m, n), p),
        np.minimum(np.minimum(m, n), p),
        np.hypot(m - n, p - n),
        np.abs(m - p), np.abs(n - m), np.abs(n - p),
        np.cos(sr), np.sin(sr) * east, np.sin(sr) * north,
        np.cos(ar - np.pi / 4.0),
        np.sin(ar - np.pi / 4.0),
        np.mod(a + 180.0, 360.0),
        np.mod(a + 90.0, 360.0),
        h * np.tan(sr), v - h * np.tan(sr),
        v + h * np.tan(sr),
        si + 40.0 * wi,
    )).astype(np.float32, copy=False)

    spatial = np.column_stack((
        e, r, f, h, v, sx, sy, water, m, n, p,
    )).astype(np.float64, copy=False)

    return (
        np.ascontiguousarray(X),
        np.ascontiguousarray(compact),
        np.ascontiguousarray(rich),
        np.ascontiguousarray(spatial),
        si.astype(np.int32),
        wi.astype(np.int32),
    )


class _Forest:
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y)
        self.trees = tuple(est.tree_ for est in self.model.estimators_)
        self.scale = 1.0 / len(self.trees)
        self.model = None
        return self

    def predict(self, X):
        out = np.zeros((len(X), 7), dtype=np.float64)
        for tree in self.trees:
            out += tree.predict(X)
        out *= self.scale
        return out


class _Neighborhood:
    metrics = (
        ((42., 185., 185., 95., 32., 18., 18., 90., 0., 0., 0.),
         1.45, 7.0),
        ((36., 92., 92., 95., 42., 38., 38., 120., 0., 0., 0.),
         0.60, 10.0),
        ((62., 350., 350., 160., 41., 16., 16., 100., 65., 65., 65.),
         3.2, 6.0),
        ((29., 260., 260., 135., 40., 26., 26., 65., 0., 0., 0.),
         1.8, 8.0),
    )

    def fit(self, features, y):
        self.y = np.asarray(y, dtype=np.int32)
        self.si = features[4]
        self.wi = features[5]
        self.data = []
        for scales, soil_penalty, wild_penalty in self.metrics:
            scales = np.asarray(scales, dtype=np.float64)
            use = scales > 0
            z = np.ascontiguousarray(features[3][:, use] / scales[use])
            self.data.append((
                use, scales[use], z, soil_penalty ** 2, wild_penalty ** 2
            ))
        return self

    def predict(self, features):
        size = len(features[3])
        k = 40
        result = []
        for use, scales, z, sp, wp in self.data:
            q = np.ascontiguousarray(features[3][:, use] / scales)
            indices = np.empty((size, k), dtype=np.int32)
            distances = np.empty((size, k), dtype=np.float64)

            for start in range(0, size, 192):
                stop = min(start + 192, size)
                d = cdist(q[start:stop], z, metric="sqeuclidean")
                d += sp * (features[4][start:stop, None] != self.si[None, :])
                d += wp * (features[5][start:stop, None] != self.wi[None, :])
                idx = np.argpartition(d, k - 1, axis=1)[:, :k]
                vals = np.take_along_axis(d, idx, axis=1)
                order = np.lexsort((idx, vals), axis=1)
                indices[start:stop] = np.take_along_axis(idx, order, axis=1)
                distances[start:stop] = np.take_along_axis(vals, order, axis=1)

            labels = self.y[indices]
            same = labels[:, :, None] == np.arange(7)[None, None, :]
            d = np.sqrt(distances + 1e-12)
            d0 = d[:, :1]
            radius = d[:, 9:10] + 0.05

            w1 = (distances + 0.18) ** -1.5
            w2 = np.exp(-3.0 * (d - d0) / radius)
            w3 = np.exp(-1.4 * (d - d0))

            def weighted(w):
                return np.einsum("ij,ijk->ik", w, same, optimize=False) / (
                    w.sum(axis=1, keepdims=True) + 1e-15
                )

            p1 = weighted(w1)
            p2 = weighted(w2)
            p3 = weighted(w3)
            nearest = np.where(same, d[:, :, None], np.inf).min(axis=1)
            nearest = np.minimum(nearest, d[:, -1:] + 1.0)
            rel = (nearest - d0) / radius
            result.append((
                p1, p2, p3,
                same[:, :5].mean(axis=1),
                same[:, :15].mean(axis=1),
                same[:, 0].astype(np.float64),
                nearest, rel,
                np.broadcast_to(d0, p1.shape),
                np.broadcast_to(radius, p1.shape),
            ))
        return result


class _Base:
    def __init__(self, seed, final=False):
        self.seed = int(seed)
        self.final = final

    def fit(self, features, y):
        raw, compact, rich = features[:3]
        seed = self.seed
        mult = 1.5 if self.final else 1.0

        configs = (
            (1, ExtraTreesClassifier(
                n_estimators=int(400 * mult),
                max_features=0.24,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 11,
            )),
            (2, ExtraTreesClassifier(
                n_estimators=int(400 * mult),
                max_features=0.17,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 23,
            )),
            (1, RandomForestClassifier(
                n_estimators=int(300 * mult),
                max_features=0.29,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=True,
                n_jobs=1,
                random_state=seed + 37,
            )),
            (0, ExtraTreesClassifier(
                n_estimators=int(320 * mult),
                max_features=0.35,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 47,
            )),
            (2, RandomForestClassifier(
                n_estimators=int(240 * mult),
                max_features=0.15,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=True,
                n_jobs=1,
                random_state=seed + 59,
            )),
        )

        self.forests = []
        for i, model in configs:
            self.forests.append((i, _Forest(model).fit(features[i], y)))

        self.boost = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=340,
            max_leaf_nodes=27,
            min_samples_leaf=12,
            l2_regularization=1.2,
            max_bins=255,
            max_features=0.85,
            early_stopping=False,
            random_state=seed + 71,
        )
        self.boost.fit(rich, y)

        self.boost2 = HistGradientBoostingClassifier(
            learning_rate=0.105,
            max_iter=285,
            max_leaf_nodes=19,
            min_samples_leaf=9,
            l2_regularization=0.7,
            max_bins=255,
            max_features=0.9,
            early_stopping=False,
            random_state=seed + 83,
        )
        self.boost2.fit(compact, y)
        self.neighbors = _Neighborhood().fit(features, y)
        return self

    def predict(self, features):
        probabilities = [
            forest.predict(features[i]) for i, forest in self.forests
        ]
        probabilities.append(self.boost.predict_proba(features[2]))
        probabilities.append(self.boost2.predict_proba(features[1]))
        neighbors = self.neighbors.predict(features)
        return probabilities, neighbors


def _competitor(p):
    winner = p.argmax(axis=1)
    top = p.max(axis=1)
    second = np.partition(p, -2, axis=1)[:, -2]
    return np.where(
        np.arange(7)[None, :] == winner[:, None],
        second[:, None],
        top[:, None],
    )


def _meta_features(features, probabilities, neighbors):
    n = len(features[0])
    cols = []

    def add(x):
        cols.append(np.asarray(x, dtype=np.float32).reshape(n * 7))

    def global_feature(x):
        add(np.broadcast_to(np.asarray(x).reshape(n, 1), (n, 7)))

    def probability_features(p):
        other = _competitor(p)
        add(p)
        add(p - other)
        add(np.log((p + 0.0005) / (other + 0.0005)))
        global_feature(p.max(axis=1))

    et = (probabilities[0] + probabilities[1] + probabilities[3]) / 3.0
    rf = (probabilities[2] + probabilities[4]) / 2.0
    gb = (probabilities[5] + probabilities[6]) / 2.0
    trees = 0.67 * et + 0.33 * rf
    base = 0.72 * trees + 0.28 * gb

    for p in probabilities:
        probability_features(p)
    for p in (et, rf, gb, trees, base):
        probability_features(p)

    stacked = np.stack(probabilities, axis=0)
    add(stacked.std(axis=0))
    add(stacked.min(axis=0))
    add(stacked.max(axis=0))
    add(et - rf)
    add(gb - trees)
    add(np.mean(
        stacked.argmax(axis=2)[:, :, None] == np.arange(7)[None, None, :],
        axis=0,
    ))
    global_feature(-np.sum(base * np.log(base + 1e-12), axis=1))

    knn_mean = np.zeros_like(base)
    for neighborhood in neighbors:
        for value in neighborhood:
            add(value)
        p = 0.5 * neighborhood[0] + 0.5 * neighborhood[1]
        add(p - _competitor(p))
        add(p - trees)
        knn_mean += p / len(neighbors)

    probability_features(knn_mean)
    add(knn_mean - base)
    add(knn_mean * trees)
    add(np.sqrt((knn_mean + 1e-6) * (base + 1e-6)))

    raw = features[0]
    for j in (0, 2, 3, 4, 5, 9):
        global_feature(raw[:, j])
    global_feature(raw[:, 0] - raw[:, 4])
    global_feature(features[4])
    global_feature(features[5])

    classes = np.broadcast_to(np.arange(7)[None, :], (n, 7))
    add(classes)
    for j in range(7):
        add(classes == j)

    return np.ascontiguousarray(np.column_stack(cols)), base


class Classifier:
    def fit(self, X_train, y_train, seed):
        X_train = np.asarray(X_train, dtype=np.float32, order="C")
        y = np.asarray(y_train, dtype=np.int64)
        seed = int(seed)
        features = _features(X_train)
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        meta = None

        for fold, (train, valid) in enumerate(folds.split(X_train, y)):
            ft = tuple(np.ascontiguousarray(x[train]) for x in features)
            fv = tuple(np.ascontiguousarray(x[valid]) for x in features)
            model = _Base(seed + 1009 * (fold + 1)).fit(ft, y[train])
            probabilities, neighbors = model.predict(fv)
            block, _ = _meta_features(fv, probabilities, neighbors)
            if meta is None:
                meta = np.empty((len(y), 7, block.shape[1]), dtype=np.float32)
            meta[valid] = block.reshape(len(valid), 7, -1)
            del model, ft, fv, probabilities, neighbors, block

        meta = meta.reshape(len(y) * 7, -1)
        target = (y[:, None] == np.arange(7)[None, :]).reshape(-1).astype(np.int32)

        self.stack1 = HistGradientBoostingClassifier(
            learning_rate=0.055,
            max_iter=145,
            max_leaf_nodes=12,
            min_samples_leaf=65,
            l2_regularization=4.0,
            max_features=0.67,
            max_bins=127,
            early_stopping=False,
            random_state=seed + 40001,
        )
        self.stack2 = HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=175,
            max_leaf_nodes=8,
            min_samples_leaf=95,
            l2_regularization=6.0,
            max_features=0.85,
            max_bins=127,
            early_stopping=False,
            random_state=seed + 40003,
        )
        self.stack1.fit(meta, target)
        self.stack2.fit(meta, target)
        del meta, target

        self.base = _Base(seed + 50021, final=True).fit(features, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32, order="C")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        features = _features(X)
        probabilities, neighbors = self.base.predict(features)
        meta, base = _meta_features(features, probabilities, neighbors)
        logits = (
            0.55 * self.stack1.decision_function(meta)
            + 0.45 * self.stack2.decision_function(meta)
        ).reshape(len(X), 7)
        logits *= 0.72
        logits -= logits.max(axis=1, keepdims=True)
        posterior = np.exp(logits)
        posterior /= posterior.sum(axis=1, keepdims=True)
        score = 0.78 * posterior + 0.22 * base
        return np.argmax(score, axis=1).astype(np.int64)
