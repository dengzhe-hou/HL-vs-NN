import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


_N_CLASSES = 7


def _features(X):
    X = np.asarray(X, dtype=np.float32, order="C")
    e, a, s, h, v, r, m, n, p, f = X[:, :10].T

    wild = np.argmax(X[:, 10:14], axis=1).astype(np.float32)
    soil = np.argmax(X[:, 14:54], axis=1).astype(np.float32) + 1

    angle = np.deg2rad(a)
    slope = np.deg2rad(s)
    ca = np.cos(angle)
    sa = np.sin(angle)
    ss = np.sin(slope)
    cs = np.cos(slope)

    water = e - v
    hydro = np.hypot(h, v)
    av = np.abs(v)

    shade = (m + n + p) / 3
    shade_range = np.maximum(np.maximum(m, n), p) - np.minimum(
        np.minimum(m, n), p
    )

    dmin = np.minimum(np.minimum(h, r), f)
    dmax = np.maximum(np.maximum(h, r), f)
    dmean = (h + r + f) / 3

    basic = np.column_stack((
        X,
        soil,
        wild,
        water,
        hydro,
        r + f,
        r - f,
        e + v,
        ca,
        sa,
    )).astype(np.float32, copy=False)

    engineered = np.column_stack((
        X,
        soil,
        wild,
        water,
        e + v,
        hydro,
        av,
        v / (h + 10),
        np.arctan2(v, h + 1),
        np.sign(v),
        h + v,
        h - v,
        e + h,
        e - h,
        e + r,
        e - r,
        e + f,
        e - f,
        e + 0.25 * r,
        e - 0.25 * r,
        e + 0.25 * f,
        e - 0.25 * f,
        r + f,
        r - f,
        np.abs(r - f),
        r + h,
        r - h,
        np.abs(r - h),
        f + h,
        f - h,
        np.abs(f - h),
        np.minimum(r, f),
        np.maximum(r, f),
        dmin,
        dmax,
        dmean,
        dmax - dmin,
        r / (f + 30),
        h / (r + 30),
        h / (f + 30),
        np.hypot(r, f),
        np.hypot(r, h),
        np.hypot(f, h),
        ca,
        sa,
        ss * ca,
        ss * sa,
        cs,
        np.abs(a - 180),
        shade,
        shade_range,
        m - p,
        m - n,
        n - p,
        m + p,
        m + n,
        n + p,
        2 * n - m - p,
        s * ca,
        s * sa,
        h * np.tan(slope),
        v - h * np.tan(slope),
        v + h * np.tan(slope),
    )).astype(np.float32, copy=False)

    compact = np.column_stack((
        X[:, :14],
        soil,
        wild,
        water,
        hydro,
        av,
        r + f,
        r - f,
        r + h,
        r - h,
        f + h,
        f - h,
        e + 0.25 * r,
        e - 0.25 * r,
        e + 0.25 * f,
        e - 0.25 * f,
        e + h,
        e - h,
        ca,
        sa,
        ss * ca,
        ss * sa,
        shade,
        m - p,
        2 * n - m - p,
        v / (h + 10),
        np.minimum(r, f),
    )).astype(np.float32, copy=False)

    spatial = np.column_stack((
        e,
        h,
        v,
        r,
        f,
        water,
        hydro,
        r + f,
        r - f,
        r + h,
        r - h,
        f + h,
        f - h,
        e + 0.2 * r,
        e - 0.2 * r,
        e + 0.2 * f,
        e - 0.2 * f,
        e + 0.5 * h,
        e - 0.5 * h,
        wild,
        X[:, 10:14],
        soil,
    )).astype(np.float32, copy=False)

    neighbor = np.column_stack((
        e,
        h,
        v,
        r,
        f,
        water,
        s,
        ss * ca,
        ss * sa,
        m,
        n,
        p,
        wild,
        soil,
        ca,
        sa,
    )).astype(np.float32, copy=False)

    return tuple(
        np.ascontiguousarray(z)
        for z in (basic, engineered, compact, spatial, neighbor)
    )


class _PackedForest:
    def __init__(self, model):
        trees = [est.tree_ for est in model.estimators_]
        counts = np.asarray([t.node_count for t in trees], dtype=np.int32)
        self.roots = np.empty(len(trees), dtype=np.int32)
        self.roots[0] = 0
        self.roots[1:] = np.cumsum(counts[:-1], dtype=np.int32)

        size = int(counts.sum())
        self.left = np.empty(size, dtype=np.int32)
        self.right = np.empty(size, dtype=np.int32)
        self.feature = np.empty(size, dtype=np.int16)
        self.threshold = np.empty(size, dtype=np.float64)
        self.leaf = np.empty(size, dtype=np.int32)

        leaf_count = sum(int(t.n_leaves) for t in trees)
        self.values = np.empty((leaf_count, _N_CLASSES), dtype=np.float32)

        pos = 0
        for t, root in zip(trees, self.roots):
            root = int(root)
            end = root + t.node_count
            sl = slice(root, end)
            is_leaf = t.children_left < 0
            indices = np.arange(root, end, dtype=np.int32)

            self.left[sl] = np.where(
                is_leaf, indices, t.children_left + root
            )
            self.right[sl] = np.where(
                is_leaf, indices, t.children_right + root
            )
            self.feature[sl] = np.maximum(t.feature, 0)
            self.threshold[sl] = t.threshold
            self.leaf[sl] = -1

            count = int(is_leaf.sum())
            self.leaf[indices[is_leaf]] = np.arange(
                pos, pos + count, dtype=np.int32
            )

            values = t.value[is_leaf, 0, :]
            values = values / values.sum(axis=1, keepdims=True)
            self.values[pos:pos + count] = values
            pos += count

    def predict_proba(self, X):
        out = np.empty((len(X), _N_CLASSES), dtype=np.float64)
        nt = len(self.roots)

        for start in range(0, len(X), 128):
            z = X[start:start + 128]
            rows = np.repeat(np.arange(len(z), dtype=np.int32), nt)
            nodes = np.tile(self.roots, len(z))
            active = np.arange(len(nodes), dtype=np.int32)

            while active.size:
                current = nodes[active]
                branch = (
                    z[rows[active], self.feature[current]]
                    <= self.threshold[current]
                )
                nxt = np.where(
                    branch, self.left[current], self.right[current]
                )
                nodes[active] = nxt
                active = active[self.leaf[nxt] < 0]

            pred = self.values[self.leaf[nodes]].reshape(
                len(z), nt, _N_CLASSES
            )
            out[start:start + len(z)] = pred.sum(
                axis=1, dtype=np.float64
            ) / nt

        return out


class _Neighborhood:
    def __init__(self, X, y):
        order = np.argsort(y, kind="stable")
        self.x = np.ascontiguousarray(X[order].T)
        self.y = np.asarray(y[order], dtype=np.int32)
        self.starts = np.searchsorted(
            self.y, np.arange(_N_CLASSES)
        ).astype(np.int32)
        self.ends = np.r_[self.starts[1:], len(y)]

    def _summarize(self, d, outputs, detailed):
        nearest = np.minimum.reduceat(d, self.starts, axis=1)
        global_min = nearest.min(axis=1, keepdims=True)

        kth = (2, 7, 23) if detailed else (5, 19)
        partition = np.partition(d, kth, axis=1)

        outputs.append(np.log1p(nearest))
        outputs.append(
            np.log((nearest + 1.0) / (global_min + 1.0))
        )

        if detailed:
            third = np.empty_like(nearest)
            for c, (lo, hi) in enumerate(zip(self.starts, self.ends)):
                third[:, c] = np.partition(
                    d[:, lo:hi], 2, axis=1
                )[:, 2]
            outputs.append(np.log1p(third))
            outputs.append(
                np.log((third + 1.0) / (nearest + 1.0))
            )

        for k in kth:
            scale = partition[:, k:k + 1] + 1.0
            w = np.exp(-d / scale)
            mass = np.add.reduceat(
                w, self.starts, axis=1, dtype=np.float64
            )
            mass /= mass.sum(axis=1, keepdims=True)
            outputs.append(mass)

            if k == kth[0]:
                outputs.append(
                    np.log((nearest + 1.0) / scale)
                )

        if detailed:
            scale = partition[:, 7:8] + 1.0
            w = np.square(1.0 / (1.0 + d / scale))
            mass = np.add.reduceat(
                w, self.starts, axis=1, dtype=np.float64
            )
            mass /= mass.sum(axis=1, keepdims=True)
            outputs.append(mass)

            for k in (3, 11, 31):
                threshold = np.partition(
                    d, k - 1, axis=1
                )[:, k - 1:k]
                votes = np.add.reduceat(
                    (d <= threshold).astype(np.float32),
                    self.starts,
                    axis=1,
                )
                outputs.append(votes / votes.sum(axis=1, keepdims=True))

    def _block(self, q):
        ref = self.x

        def sq(i):
            return np.square(q[:, i:i + 1] - ref[i])

        de = sq(0)
        dh = sq(1)
        dv = sq(2)
        dr = sq(3)
        df = sq(4)
        dw = sq(5)
        ds = sq(6)
        direction = sq(7) + sq(8)
        shading = sq(9) + sq(10) + sq(11)

        wilderness = (
            q[:, 12:13] != ref[12]
        ).astype(np.float32)
        soil = (q[:, 13:14] != ref[13]).astype(np.float32)

        outputs = []

        geo = (
            dr + df + 1.4 * dh + 12.0 * de
            + 2.0 * dv + 2.0 * dw
            + 4000000.0 * wilderness
        )
        self._summarize(geo, outputs, True)

        local = (
            dr + df + 1.2 * dh + 7.0 * de
            + 5.0 * dv + 3.0 * dw
            + 55.0 * ds + 28000.0 * direction
            + 0.35 * shading + 22500.0 * soil
            + 4000000.0 * wilderness
        )
        self._summarize(local, outputs, True)

        terrain = (
            0.09 * (dr + df) + dh + 18.0 * de
            + 10.0 * dv + 4.0 * dw
            + 180.0 * ds + 75000.0 * direction
            + 1.25 * shading + 40000.0 * soil
            + 2500000.0 * wilderness
        )
        self._summarize(terrain, outputs, True)

        location = (
            dr + df + dh + 3.0 * de
            + 0.5 * dv + 4000000.0 * wilderness
        )
        self._summarize(location, outputs, False)

        ecological = (
            0.012 * (dr + df) + 0.25 * dh + 8.0 * de
            + 3.0 * dv + 2.0 * dw
            + 120.0 * ds + 60000.0 * direction
            + 0.8 * shading + 30000.0 * soil
            + 1000000.0 * wilderness
        )
        self._summarize(ecological, outputs, False)

        return np.stack(outputs, axis=2).astype(np.float32)

    def transform(self, X):
        if len(X) == 0:
            return np.empty((0, _N_CLASSES, 36), dtype=np.float32)
        return np.concatenate(
            [self._block(X[i:i + 48]) for i in range(0, len(X), 48)],
            axis=0,
        )


def _make_forest(index, seed, full):
    scale = 1.0 if full else 0.65

    if index == 0:
        return ExtraTreesClassifier(
            n_estimators=int(720 * scale),
            max_features=12,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            random_state=seed,
            n_jobs=1,
        )

    if index == 1:
        return ExtraTreesClassifier(
            n_estimators=int(760 * scale),
            max_features=23,
            min_samples_leaf=1,
            criterion="entropy",
            bootstrap=False,
            random_state=seed,
            n_jobs=1,
        )

    if index == 2:
        return RandomForestClassifier(
            n_estimators=int(520 * scale),
            max_features=15,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            random_state=seed,
            n_jobs=1,
        )

    if index == 3:
        return ExtraTreesClassifier(
            n_estimators=int(520 * scale),
            max_features=7,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            random_state=seed,
            n_jobs=1,
        )

    return RandomForestClassifier(
        n_estimators=int(420 * scale),
        max_features=7,
        min_samples_leaf=1,
        criterion="entropy",
        bootstrap=True,
        random_state=seed,
        n_jobs=1,
    )


_FOREST_VIEWS = (0, 1, 1, 3, 2)


def _make_booster(index, seed):
    if index == 0:
        return HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=310,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=0.8,
            max_features=0.8,
            early_stopping=False,
            random_state=seed,
        )

    return HistGradientBoostingClassifier(
        learning_rate=0.065,
        max_iter=360,
        max_leaf_nodes=19,
        min_samples_leaf=10,
        l2_regularization=0.45,
        max_features=0.9,
        early_stopping=False,
        random_state=seed,
    )


_BOOST_VIEWS = (1, 2)


def _other_max(p):
    winner = np.argmax(p, axis=1)
    best = np.max(p, axis=1, keepdims=True)
    second = np.partition(p, -2, axis=1)[:, -2:-1]
    return np.where(
        np.arange(_N_CLASSES)[None, :] == winner[:, None],
        second,
        best,
    )


def _meta_features(probs, neighbors, X):
    n = len(X)
    parts = []

    def add(z):
        parts.append(np.asarray(z, dtype=np.float32))

    def shared(z):
        z = np.asarray(z, dtype=np.float32).reshape(n, 1)
        parts.append(np.broadcast_to(z, (n, _N_CLASSES)))

    for p in probs:
        rival = _other_max(p)
        add(p)
        add(p - rival)
        add(np.log(p + 1e-7) - np.log(rival + 1e-7))

    stack = np.stack(probs, axis=0)
    mean = stack.mean(axis=0)
    tree_mean = stack[:5].mean(axis=0)
    boost_mean = stack[5:].mean(axis=0)

    add(mean)
    add(tree_mean)
    add(boost_mean)
    add(tree_mean - boost_mean)
    add(stack.std(axis=0))
    add(stack.max(axis=0))
    add(stack.min(axis=0))
    add(mean - _other_max(mean))
    add(np.log(mean + 1e-7) - np.log(_other_max(mean) + 1e-7))
    add(np.mean(
        stack == stack.max(axis=2, keepdims=True), axis=0
    ))

    shared(mean.max(axis=1))
    shared(-np.sum(mean * np.log(mean + 1e-9), axis=1))
    shared(np.max(tree_mean, axis=1))
    shared(np.max(boost_mean, axis=1))

    for j in range(neighbors.shape[2]):
        add(neighbors[:, :, j])

    for j in (4, 6, 7, 16, 18, 19, 28, 30, 31):
        if j < neighbors.shape[2]:
            z = neighbors[:, :, j]
            add(z - _other_max(z))
            add(z - mean)

    classes = np.broadcast_to(
        np.arange(_N_CLASSES, dtype=np.float32),
        (n, _N_CLASSES),
    )
    add(classes)

    for c in range(_N_CLASSES):
        add(classes == c)
        shared(mean[:, c])

    shared(X[:, 0])
    shared(X[:, 2])
    shared(X[:, 3])
    shared(X[:, 4])
    shared(X[:, 5])
    shared(X[:, 9])
    shared(X[:, 0] - X[:, 4])
    shared(np.argmax(X[:, 10:14], axis=1))
    shared(np.argmax(X[:, 14:54], axis=1))

    return np.stack(parts, axis=2).reshape(n * _N_CLASSES, -1)


class Classifier:
    def __init__(self):
        self.forests = []
        self.boosters = []
        self.meta = []

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            self._fit(X_train, y_train, int(seed))
        return self

    def _fit(self, X_train, y_train, seed):
        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        views = _features(X)
        count = len(X)

        self.forests = []
        self.boosters = []
        self.meta = []

        oof = [
            np.empty((count, _N_CLASSES), dtype=np.float64)
            for _ in range(len(_FOREST_VIEWS) + len(_BOOST_VIEWS))
        ]
        neighbor_oof = None

        folds = StratifiedKFold(
            n_splits=6, shuffle=True, random_state=seed + 127
        )

        for fold, (tr, va) in enumerate(folds.split(X, y)):
            base_seed = seed + 1000 * (fold + 1)

            for j, view in enumerate(_FOREST_VIEWS):
                model = _make_forest(j, base_seed + 17 * j, False)
                model.fit(views[view][tr], y[tr])
                oof[j][va] = model.predict_proba(views[view][va])
                del model

            for j, view in enumerate(_BOOST_VIEWS):
                model = _make_booster(j, base_seed + 301 + j)
                model.fit(views[view][tr], y[tr])
                oof[len(_FOREST_VIEWS) + j][va] = model.predict_proba(
                    views[view][va]
                )
                del model

            neighborhood = _Neighborhood(views[4][tr], y[tr])
            z = neighborhood.transform(views[4][va])
            if neighbor_oof is None:
                neighbor_oof = np.empty(
                    (count, _N_CLASSES, z.shape[2]), dtype=np.float32
                )
            neighbor_oof[va] = z
            del neighborhood, z

        meta_X = _meta_features(oof, neighbor_oof, X)
        meta_y = (
            y[:, None] == np.arange(_N_CLASSES)[None, :]
        ).astype(np.int32).ravel()

        configurations = (
            (11, 150, 0.055, 45, 2.0, 0.75),
            (17, 125, 0.055, 55, 3.0, 0.65),
            (9, 190, 0.045, 35, 1.5, 0.85),
            (15, 150, 0.045, 40, 2.5, 0.55),
        )

        for j, (leaves, iterations, lr, min_leaf, reg, fraction) in enumerate(
            configurations
        ):
            model = HistGradientBoostingClassifier(
                learning_rate=lr,
                max_iter=iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=min_leaf,
                l2_regularization=reg,
                max_features=fraction,
                early_stopping=False,
                random_state=seed + 17001 + j,
            )
            model.fit(meta_X, meta_y)
            self.meta.append(model)

        del meta_X, meta_y, oof, neighbor_oof

        for j, view in enumerate(_FOREST_VIEWS):
            model = _make_forest(j, seed + 23001 + 37 * j, True)
            model.fit(views[view], y)
            self.forests.append(_PackedForest(model))
            del model

        for j, view in enumerate(_BOOST_VIEWS):
            model = _make_booster(j, seed + 26001 + j)
            model.fit(views[view], y)
            self.boosters.append(model)

        self.neighborhood = _Neighborhood(views[4], y)

    def _predict_block(self, X):
        views = _features(X)

        probs = [
            model.predict_proba(views[view])
            for model, view in zip(self.forests, _FOREST_VIEWS)
        ]

        probs.extend(
            model.predict_proba(views[view])
            for model, view in zip(self.boosters, _BOOST_VIEWS)
        )

        neighbors = self.neighborhood.transform(views[4])
        meta_X = _meta_features(probs, neighbors, X)

        score = np.zeros(len(meta_X), dtype=np.float64)
        for model in self.meta:
            score += model.decision_function(meta_X)
        score = score.reshape(len(X), _N_CLASSES) / len(self.meta)

        ensemble = (
            0.19 * probs[0]
            + 0.21 * probs[1]
            + 0.15 * probs[2]
            + 0.08 * probs[3]
            + 0.12 * probs[4]
            + 0.13 * probs[5]
            + 0.12 * probs[6]
        )
        prior_score = np.log(ensemble + 1e-7) - np.log(
            1.0 - ensemble + 1e-7
        )

        score = 0.94 * score + 0.06 * prior_score
        return np.argmax(score, axis=1).astype(np.int64, copy=False)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        with _get_threadpool_controller().limit(limits=1):
            if len(X) <= 512:
                return self._predict_block(X)
            return np.concatenate([
                self._predict_block(X[i:i + 512])
                for i in range(0, len(X), 512)
            ])
