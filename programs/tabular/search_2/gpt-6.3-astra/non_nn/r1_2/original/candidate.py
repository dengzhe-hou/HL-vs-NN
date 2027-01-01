import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import softmax, expit
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


def _features(X):
    x = np.asarray(X, dtype=np.float64, order="C")
    e, a, s, h, v, r, m, n, t, f = x[:, :10].T
    w = x[:, 10:14]
    soil = x[:, 14:54]

    angle = np.deg2rad(a)
    slope = np.deg2rad(s)
    ca = np.round(np.cos(angle), 9)
    sa = np.round(np.sin(angle), 9)
    dx = np.round(s * ca, 8)
    dy = np.round(s * sa, 8)
    gx = np.round(np.sin(slope) * ca, 9)
    gy = np.round(np.sin(slope) * sa, 9)

    water = e - v
    hyd = np.hypot(h, v)
    soil_id = np.argmax(soil, axis=1) + 1
    wild_id = np.argmax(w, axis=1) + 1

    common = np.column_stack((
        e, a, s, h, v, r, m, n, t, f,
        water, hyd, dx, dy, ca, sa,
        soil_id, wild_id,
        e + v, e - 0.5 * v,
        r + f, r - f, np.abs(r - f),
        h + r, h - r, h + f, h - f,
        np.minimum(r, f), np.maximum(r, f),
        (h + r + f) / 3.0,
        np.minimum(h, np.minimum(r, f)),
        np.abs(v), v / (h + 30.0),
        np.arctan2(v, h + 1.0),
        m + n + t, m - t, m - n, n - t,
        np.maximum(m, t), np.minimum(m, t),
        gx, gy,
        e + 0.1 * h, e - 0.1 * h,
        e + 0.025 * r, e - 0.025 * r,
        e + 0.025 * f, e - 0.025 * f,
        np.log1p(h), np.log1p(r), np.log1p(f),
    ))

    compact = np.column_stack((
        x[:, :10], water, hyd, dx, dy, ca, sa,
        soil_id, wild_id, r + f, r - f,
        h + r, h + f, np.abs(v),
        v / (h + 30.0), m - t, m + n + t,
        np.minimum(r, f), e - 0.5 * v,
        x[:, 10:],
    )).astype(np.float32)

    expanded = np.column_stack((common, x[:, 10:])).astype(np.float32)
    raw = x.astype(np.float32)

    spatial = np.ascontiguousarray(np.column_stack((
        e / 28.0, water / 42.0, h / 105.0,
        r / 125.0, f / 125.0, v / 65.0,
        w * 8.0,
    )))
    terrain = np.ascontiguousarray(np.column_stack((
        e / 70.0, water / 120.0, h / 200.0,
        v / 65.0, r / 450.0, f / 450.0,
        dx / 19.0, dy / 19.0, s / 35.0,
        w * 3.5, soil * 0.85,
    )))
    local = np.ascontiguousarray(np.column_stack((
        e / 50.0, h / 150.0, v / 70.0,
        r / 275.0, f / 275.0,
        dx / 35.0, dy / 35.0,
        w * 5.0, soil * 0.36,
    )))
    environmental = np.ascontiguousarray(np.column_stack((
        e / 130.0, water / 220.0,
        h / 300.0, v / 95.0,
        r / 950.0, f / 950.0,
        dx / 25.0, dy / 25.0,
        s / 30.0, m / 110.0,
        n / 110.0, t / 135.0,
        w * 2.0, soil * 0.82,
    )))
    geo = np.ascontiguousarray(np.column_stack((
        e / 75.0, water / 110.0,
        h / 240.0, v / 105.0,
        r / 410.0, f / 410.0,
        dx / 42.0, dy / 42.0,
        w * 4.0, soil * 0.42,
    )))

    pair = np.ascontiguousarray(np.column_stack((
        e, h, v, r, f, water, dx, dy, s,
        m, n, t, ca, sa, soil_id, wild_id,
        hyd, v / (h + 30.0),
    )))
    return {
        "raw": raw,
        "compact": compact,
        "expanded": expanded,
        "spatial": spatial,
        "terrain": terrain,
        "local": local,
        "environmental": environmental,
        "geo": geo,
        "pair": pair,
    }


def _subset(data, indices):
    return {k: np.ascontiguousarray(v[indices]) for k, v in data.items()}


class _KernelRegressor:
    def __init__(self, kind, ridge):
        self.kind = kind
        self.ridge = ridge

    def _gpu_kernel(self, d):
        if self.kind == 0:
            return 0.65 * torch.exp(-0.85 * d) + 0.35 * torch.exp(-0.13 * d.square())
        if self.kind == 1:
            z = 1.35 * d
            return (1.0 + z) * torch.exp(-z)
        return 0.55 * torch.exp(-0.55 * d) + 0.45 * torch.exp(-0.48 * d.square())

    def _cpu_kernel(self, d):
        if self.kind == 0:
            return 0.65 * np.exp(-0.85 * d) + 0.35 * np.exp(-0.13 * d * d)
        if self.kind == 1:
            z = 1.35 * d
            return (1.0 + z) * np.exp(-z)
        return 0.55 * np.exp(-0.55 * d) + 0.45 * np.exp(-0.48 * d * d)

    def fit(self, x, y):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        target = np.eye(7, dtype=np.float64)[y]
        self.mean = target.mean(axis=0)
        target -= self.mean
        if torch.cuda.is_available():
            device = torch.device("cuda")
            z = torch.as_tensor(self.x, dtype=torch.float64, device=device)
            size = len(x)
            kernel = torch.empty((size, size), dtype=torch.float64, device=device)
            for i in range(0, size, 1536):
                d = torch.cdist(
                    z[i:i + 1536], z, p=2.0,
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                kernel[i:i + 1536] = self._gpu_kernel(d)
                del d
            kernel.diagonal().add_(self.ridge)
            factor = torch.linalg.cholesky(kernel)
            del kernel
            rhs = torch.as_tensor(target, dtype=torch.float64, device=device)
            self.alpha = torch.cholesky_solve(rhs, factor).cpu().numpy().copy()
            del factor, rhs, z
        else:
            from scipy.linalg import cho_factor, cho_solve
            kernel = self._cpu_kernel(cdist(self.x, self.x))
            kernel.flat[::len(self.x) + 1] += self.ridge
            factor = cho_factor(kernel, overwrite_a=True, check_finite=False)
            self.alpha = cho_solve(factor, target, check_finite=False)
        self.alpha = np.ascontiguousarray(self.alpha)
        return self

    def predict(self, x):
        out = np.empty((len(x), 7), dtype=np.float64)
        for i in range(0, len(x), 256):
            d = cdist(x[i:i + 256], self.x)
            k = self._cpu_kernel(d)
            out[i:i + 256] = np.einsum(
                "ij,jk->ik", k, self.alpha, optimize=False
            ) + self.mean
        return out


def _nearest(query, reference, k, training=False):
    nq = len(query["pair"])
    indices = np.empty((nq, k), dtype=np.int32)
    distances = np.empty((nq, k, 3), dtype=np.float64)
    for start in range(0, nq, 192):
        end = min(start + 192, nq)
        d0 = cdist(query["spatial"][start:end], reference["spatial"], "sqeuclidean")
        d1 = cdist(query["terrain"][start:end], reference["terrain"], "sqeuclidean")
        d2 = cdist(query["local"][start:end], reference["local"], "sqeuclidean")
        combined = np.minimum(np.minimum(d0 * 0.16, d1), d2 * 0.77)
        rows = np.arange(end - start)[:, None]
        if training:
            combined[np.arange(end - start), np.arange(start, end)] = np.inf
        idx = np.argpartition(combined, k - 1, axis=1)[:, :k]
        order = np.lexsort((idx, combined[rows, idx]), axis=1)
        idx = idx[rows, order]
        indices[start:end] = idx
        distances[start:end, :, 0] = np.sqrt(d0[rows, idx])
        distances[start:end, :, 1] = np.sqrt(d1[rows, idx])
        distances[start:end, :, 2] = np.sqrt(d2[rows, idx])
    return indices, distances


def _combined_distance(dist):
    return np.minimum(
        np.minimum(dist[:, :, 0] * 0.4, dist[:, :, 1]),
        dist[:, :, 2] * np.sqrt(0.77),
    )


def _pair_features(q, ref, idx, distances, reference_density):
    count, k = idx.shape
    left = q[:, None, :]
    right = ref[idx]
    delta = left - right
    ad = np.abs(delta)
    d = _combined_distance(distances)
    aspect = left[:, :, 12] * right[:, :, 12] + left[:, :, 13] * right[:, :, 13]
    dslope = np.hypot(delta[:, :, 6], delta[:, :, 7])
    drf = np.hypot(delta[:, :, 3], delta[:, :, 4])
    dhf = np.hypot(delta[:, :, 1], delta[:, :, 4])
    dhr = np.hypot(delta[:, :, 1], delta[:, :, 3])
    lower_bound = np.maximum(np.maximum(ad[:, :, 3], ad[:, :, 4]), ad[:, :, 1])
    mean_slope = (left[:, :, 8] + right[:, :, 8]) * 0.5
    mean_h = (left[:, :, 1] + right[:, :, 1]) * 0.5
    mean_v = (left[:, :, 2] + right[:, :, 2]) * 0.5
    elevation = (left[:, :, 0] + right[:, :, 0]) * 0.5
    density = reference_density[idx]
    columns = [
        ad[:, :, 0], ad[:, :, 1], ad[:, :, 2], ad[:, :, 3],
        ad[:, :, 4], ad[:, :, 5], ad[:, :, 6], ad[:, :, 7],
        ad[:, :, 8], ad[:, :, 9], ad[:, :, 10], ad[:, :, 11],
        ad[:, :, 16], ad[:, :, 17],
        (ad[:, :, 14] == 0.0), (ad[:, :, 15] == 0.0),
        ad[:, :, 14], aspect, dslope, drf, dhf, dhr,
        lower_bound, mean_slope, mean_h, mean_v, elevation,
        ad[:, :, 0] / (lower_bound + 30.0),
        ad[:, :, 5] / (lower_bound + 30.0),
        ad[:, :, 0] / (mean_slope + 3.0),
        ad[:, :, 0] / (1.0 + dslope),
        ad[:, :, 2] / (ad[:, :, 1] + 30.0),
        np.abs(delta[:, :, 3] - delta[:, :, 4]),
        np.abs(delta[:, :, 3] + delta[:, :, 4]),
        np.abs(delta[:, :, 0] + delta[:, :, 2]),
        np.minimum(left[:, :, 1], right[:, :, 1]),
        np.minimum(left[:, :, 3], right[:, :, 3]),
        np.minimum(left[:, :, 4], right[:, :, 4]),
        distances[:, :, 0], distances[:, :, 1], distances[:, :, 2],
        d, d / (d[:, :1] + 0.05), d / (d[:, -1:] + 0.05),
        density, d / (density + 0.05),
        np.broadcast_to(d[:, :1], (count, k)),
        np.broadcast_to(d[:, -1:], (count, k)),
        np.broadcast_to(np.arange(k), (count, k)),
    ]
    result = np.empty((count * k, len(columns)), dtype=np.float32)
    for j, column in enumerate(columns):
        result[:, j] = column.reshape(-1)
    return result


def _votes(labels, weights):
    result = np.zeros((len(labels), 7), dtype=np.float64)
    rows = np.arange(len(labels))
    for j in range(labels.shape[1]):
        result[rows, labels[:, j]] += weights[:, j]
    return result / np.maximum(result.sum(axis=1, keepdims=True), 1e-30)


class _Neighborhood:
    def __init__(self, seed):
        self.seed = seed
        self.k = 28

    def fit(self, data, y):
        self.ref = {
            key: data[key] for key in ("pair", "spatial", "terrain", "local")
        }
        self.y = y
        idx, distances = _nearest(self.ref, self.ref, self.k, True)
        d = _combined_distance(distances)
        self.density = d[:, 8].copy()
        parts = []
        for start in range(0, len(y), 1024):
            end = min(start + 1024, len(y))
            parts.append(_pair_features(
                self.ref["pair"][start:end], self.ref["pair"],
                idx[start:end], distances[start:end], self.density,
            ))
        train = np.concatenate(parts, axis=0)
        del parts
        target = (y[:, None] == y[idx]).astype(np.int32).reshape(-1)
        self.model = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=145,
            max_leaf_nodes=23,
            min_samples_leaf=110,
            l2_regularization=3.0,
            max_features=0.82,
            early_stopping=False,
            random_state=self.seed,
        )
        self.model.fit(train, target)
        return self

    def predict(self, data):
        idx, distances = _nearest(data, self.ref, self.k)
        labels = self.y[idx]
        d = _combined_distance(distances)
        pair_x = _pair_features(
            data["pair"], self.ref["pair"], idx, distances, self.density
        )
        p = self.model.predict_proba(pair_x)[:, 1].reshape(idx.shape)
        p = np.clip(p, 0.002, 0.998)
        odds = p / (1.0 - p)
        spatial = distances[:, :, 0]
        terrain = distances[:, :, 1]
        local = distances[:, :, 2]

        scores = [
            _votes(labels, (d + 0.075) ** -2.5),
            _votes(labels, (spatial + 0.15) ** -2.4),
            _votes(labels, (terrain + 0.08) ** -3.0),
            _votes(labels, (local + 0.08) ** -3.0),
            _votes(labels, p ** 4),
            _votes(labels, odds ** 1.35),
            _votes(labels, p ** 2 / (d + 0.12)),
            _votes(labels[:, :5], np.ones_like(d[:, :5])),
        ]
        best = np.zeros((len(idx), 7), dtype=np.float64)
        second = np.zeros_like(best)
        nearest = np.full_like(best, 9.0)
        counts = np.zeros_like(best)
        rows = np.arange(len(idx))
        for j in range(self.k):
            lab = labels[:, j]
            pj = p[:, j]
            current = best[rows, lab]
            second[rows, lab] = np.maximum(
                second[rows, lab], np.minimum(current, pj)
            )
            best[rows, lab] = np.maximum(current, pj)
            nearest[rows, lab] = np.minimum(nearest[rows, lab], d[:, j])
            counts[rows, lab] += 1.0
        scores.extend((
            best,
            second,
            np.exp(-nearest),
            counts / self.k,
        ))
        extra = np.column_stack((
            d[:, 0], d[:, 2], d[:, 8], d[:, -1],
            np.min(spatial, axis=1),
            np.min(terrain, axis=1),
            p.max(axis=1),
            p.mean(axis=1),
            p.std(axis=1),
            d[:, 0] / (d[:, 8] + 0.05),
        ))
        return scores, extra


class _Forest:
    def __init__(self, model):
        self.model = model

    def fit(self, x, y):
        self.model.fit(x, y)
        self.trees = []
        for estimator in self.model.estimators_:
            tree = estimator.tree_
            values = tree.value[:, 0, :]
            self.trees.append(tree)
        return self

    def predict(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        result = np.zeros((len(x), 7), dtype=np.float64)
        for tree in self.trees:
            result += tree.predict(x)
        result /= len(self.trees)
        result /= np.maximum(result.sum(axis=1, keepdims=True), 1e-30)
        return result


class _Boost:
    def __init__(self, **kwargs):
        self.model = HistGradientBoostingClassifier(**kwargs)

    def fit(self, x, y):
        self.model.fit(x, y)
        self.baseline = self.model._baseline_prediction.reshape(-1).copy()
        predictors = self.model._predictors
        self.n_classes = len(predictors[0])
        trees = [p.nodes for iteration in predictors for p in iteration]
        offsets = np.cumsum([0] + [len(t) for t in trees[:-1]], dtype=np.int64)
        self.roots = offsets.astype(np.int32)
        self.feature = np.concatenate([t["feature_idx"] for t in trees]).astype(np.int32)
        self.threshold = np.concatenate([t["num_threshold"] for t in trees])
        self.value = np.concatenate([t["value"] for t in trees])
        self.leaf = np.concatenate([t["is_leaf"] for t in trees]).astype(bool)
        self.left = np.concatenate([
            t["left"].astype(np.int64) + o for t, o in zip(trees, offsets)
        ]).astype(np.int32)
        self.right = np.concatenate([
            t["right"].astype(np.int64) + o for t, o in zip(trees, offsets)
        ]).astype(np.int32)
        positions = np.flatnonzero(self.leaf).astype(np.int32)
        self.left[positions] = positions
        self.right[positions] = positions
        self.feature[positions] = 0
        self.max_depth = max(int(t["depth"].max()) for t in trees)
        return self

    def decision(self, x):
        if len(x) > 12:
            return self.model.decision_function(x)
        x = np.asarray(x, dtype=np.float64)
        out = np.empty((len(x), self.n_classes), dtype=np.float64)
        for i, row in enumerate(x):
            node = self.roots.copy()
            for _ in range(self.max_depth):
                node = np.where(
                    row[self.feature[node]] <= self.threshold[node],
                    self.left[node], self.right[node],
                )
            values = self.value[node].reshape(-1, self.n_classes)
            out[i] = self.baseline + np.sum(values, axis=0)
        if self.n_classes == 1:
            return out[:, 0]
        return out


class _Base:
    def __init__(self, seed, final=False):
        self.seed = int(seed)
        self.final = final

    def fit(self, data, y):
        seed = self.seed
        mult = 1.35 if self.final else 1.0
        self.forests = []
        specs = [
            ("raw", ExtraTreesClassifier(
                n_estimators=int(420 * mult),
                max_features=12, min_samples_leaf=1,
                criterion="entropy", n_jobs=1,
                random_state=seed + 11,
            )),
            ("compact", ExtraTreesClassifier(
                n_estimators=int(420 * mult),
                max_features=18, min_samples_leaf=1,
                criterion="gini", n_jobs=1,
                random_state=seed + 12,
            )),
            ("expanded", ExtraTreesClassifier(
                n_estimators=int(330 * mult),
                max_features=0.43, min_samples_leaf=1,
                criterion="entropy", n_jobs=1,
                random_state=seed + 13,
            )),
            ("compact", RandomForestClassifier(
                n_estimators=int(340 * mult),
                max_features=13, min_samples_leaf=1,
                bootstrap=True, n_jobs=1,
                random_state=seed + 14,
            )),
            ("expanded", RandomForestClassifier(
                n_estimators=int(270 * mult),
                max_features=0.32, min_samples_leaf=1,
                criterion="entropy", bootstrap=True, n_jobs=1,
                random_state=seed + 15,
            )),
        ]
        for key, model in specs:
            self.forests.append((key, _Forest(model).fit(data[key], y)))

        self.boosts = []
        for key, params in [
            ("expanded", dict(
                max_iter=360, learning_rate=0.085, max_leaf_nodes=31,
                min_samples_leaf=12, l2_regularization=0.9,
                max_features=0.78, random_state=seed + 21,
            )),
            ("compact", dict(
                max_iter=310, learning_rate=0.09, max_leaf_nodes=47,
                min_samples_leaf=9, l2_regularization=1.4,
                max_features=0.66, random_state=seed + 22,
            )),
        ]:
            model = _Boost(early_stopping=False, **params)
            model.fit(data[key], y)
            self.boosts.append((key, model))

        self.kernels = []
        for key, kind, ridge in [
            ("environmental", 0, 0.065),
            ("geo", 1, 0.085),
            ("terrain", 2, 0.105),
        ]:
            model = _KernelRegressor(kind, ridge).fit(data[key], y)
            self.kernels.append((key, model))

        self.svms = []
        for key, c, gamma in [
            ("environmental", 11.0, 0.32),
            ("geo", 7.0, 0.40),
        ]:
            svm = SVC(
                C=c, gamma=gamma, kernel="rbf",
                cache_size=1100, tol=0.001,
                decision_function_shape="ovr",
                random_state=seed + 31,
            )
            svm.fit(data[key], y)
            self.svms.append((key, svm))

        self.neighborhood = _Neighborhood(seed + 41).fit(data, y)
        return self

    def predict(self, data):
        scores = []
        forest_scores = []
        for key, model in self.forests:
            p = model.predict(data[key])
            scores.append(p)
            forest_scores.append(p)
        forest_mean = np.mean(np.stack(forest_scores, axis=0), axis=0)
        scores.append(forest_mean)

        boost_scores = []
        for key, model in self.boosts:
            logits = model.decision(data[key])
            p = softmax(logits / 2.2, axis=1)
            scores.append(p)
            scores.append(np.clip(
                (logits - logits.max(axis=1, keepdims=True)) / 12.0, -3.0, 0.0
            ))
            boost_scores.append(p)
        boost_mean = np.mean(np.stack(boost_scores, axis=0), axis=0)
        scores.append(boost_mean)

        kernel_scores = []
        for key, model in self.kernels:
            p = model.predict(data[key])
            scores.append(p)
            kernel_scores.append(p)
        kernel_mean = np.mean(np.stack(kernel_scores, axis=0), axis=0)
        scores.append(kernel_mean)

        svm_scores = []
        for key, model in self.svms:
            decision = model.decision_function(data[key])
            scores.append(decision / 6.0)
            p = softmax(decision * 1.65, axis=1)
            scores.append(p)
            svm_scores.append(p)
        svm_mean = np.mean(np.stack(svm_scores, axis=0), axis=0)

        neighbor_scores, extra = self.neighborhood.predict(data)
        scores.extend(neighbor_scores)

        kernel_prob = softmax(kernel_mean * 5.0, axis=1)
        forest_prob = forest_mean ** 1.65
        forest_prob /= np.maximum(forest_prob.sum(axis=1, keepdims=True), 1e-30)
        blend = (
            0.30 * forest_prob
            + 0.28 * boost_mean
            + 0.15 * kernel_prob
            + 0.09 * svm_mean
            + 0.10 * neighbor_scores[5]
            + 0.08 * neighbor_scores[6]
        )
        scores.append(blend)

        return _meta_features(scores, extra, data["pair"]), blend


def _meta_features(scores, extra, raw):
    n = len(raw)
    columns = []
    for score in scores:
        score = np.asarray(score, dtype=np.float64)
        best_idx = np.argmax(score, axis=1)
        rows = np.arange(n)
        top = score[rows, best_idx]
        second = np.partition(score, -2, axis=1)[:, -2]
        other = np.broadcast_to(top[:, None], score.shape).copy()
        other[rows, best_idx] = second
        columns.append(score)
        columns.append(score - other)
        columns.append(np.broadcast_to(top[:, None], score.shape))

    raw_columns = np.column_stack((
        raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4],
        raw[:, 5], raw[:, 8], raw[:, 14], raw[:, 15],
        extra,
    ))
    for j in range(raw_columns.shape[1]):
        columns.append(np.broadcast_to(raw_columns[:, j:j + 1], (n, 7)))

    class_ids = np.broadcast_to(np.arange(7), (n, 7))
    columns.append(class_ids)
    for j in range(7):
        columns.append(class_ids == j)

    result = np.empty((n * 7, len(columns)), dtype=np.float32)
    for j, col in enumerate(columns):
        result[:, j] = col.reshape(-1)
    return result


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        seed = int(seed)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        data = _features(X_train)
        n = len(y)
        folds = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed)
        oof = None

        for fold, (train_idx, valid_idx) in enumerate(folds.split(data["raw"], y)):
            train_data = _subset(data, train_idx)
            valid_data = _subset(data, valid_idx)
            base = _Base(seed + 1000 * (fold + 1))
            base.fit(train_data, y[train_idx])
            for start in range(0, len(valid_idx), 384):
                end = min(start + 384, len(valid_idx))
                block = {k: v[start:end] for k, v in valid_data.items()}
                features, _ = base.predict(block)
                if oof is None:
                    oof = np.empty((n, 7, features.shape[1]), dtype=np.float32)
                oof[valid_idx[start:end]] = features.reshape(end - start, 7, -1)
            del base, train_data, valid_data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        meta_x = oof.reshape(n * 7, -1)
        meta_y = (y[:, None] == np.arange(7)[None, :]).astype(np.int32).reshape(-1)

        self.meta_models = []
        for params in [
            dict(
                max_iter=155, learning_rate=0.06, max_leaf_nodes=11,
                min_samples_leaf=85, l2_regularization=5.0,
                max_features=0.72, random_state=seed + 701,
            ),
            dict(
                max_iter=120, learning_rate=0.065, max_leaf_nodes=19,
                min_samples_leaf=115, l2_regularization=7.0,
                max_features=0.55, random_state=seed + 702,
            ),
            dict(
                max_iter=190, learning_rate=0.055, max_leaf_nodes=7,
                min_samples_leaf=65, l2_regularization=3.5,
                max_features=0.88, random_state=seed + 703,
            ),
        ]:
            model = _Boost(early_stopping=False, **params)
            model.fit(meta_x, meta_y)
            self.meta_models.append(model)

        del oof, meta_x
        self.base = _Base(seed + 9000, final=True).fit(data, y)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 384):
            end = min(start + 384, len(X))
            data = _features(X[start:end])
            features, blend = self.base.predict(data)
            meta_logits = np.zeros(len(features), dtype=np.float64)
            for model in self.meta_models:
                meta_logits += model.decision(features)
            meta_logits = meta_logits.reshape(-1, 7) / len(self.meta_models)
            meta_prob = expit(meta_logits)
            meta_prob /= np.maximum(meta_prob.sum(axis=1, keepdims=True), 1e-30)
            final = 0.88 * meta_prob + 0.12 * blend
            result[start:end] = np.argmax(final, axis=1)
        return result
