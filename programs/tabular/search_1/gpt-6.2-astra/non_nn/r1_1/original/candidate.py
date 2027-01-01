import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


def _features(X):
    x = np.asarray(X, dtype=np.float32, order="C")
    elev, aspect, slope, water, vertical, road, h9, h12, h15, fire = x[:, :10].T
    a = np.deg2rad(aspect)
    s = np.sin(np.deg2rad(slope))
    soil = np.argmax(x[:, 14:54], axis=1)
    wild = np.argmax(x[:, 10:14], axis=1)
    soil_codes = np.array([
        2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502, 4201, 4703,
        4704, 4744, 4758, 5101, 5151, 6101, 6102, 6731, 7101, 7102,
        7103, 7201, 7202, 7700, 7701, 7702, 7709, 7710, 7745, 7746,
        7755, 7756, 7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
    ])
    code = soil_codes[soil]
    east = s * np.sin(a)
    north = s * np.cos(a)
    terrain = np.column_stack([
        np.sin(a), np.cos(a), east, north, east + north, east - north,
        elev - vertical, elev + vertical, np.hypot(water, vertical),
        vertical / (water + 15), road + fire, road - fire,
        road + water, road - water, fire + water, fire - water,
        np.minimum(road, fire), h9 - h15, h9 + h15, h12 - (h9 + h15) / 2,
        code // 1000, (code // 100) % 10, soil, wild
    ])
    trees = np.ascontiguousarray(np.column_stack([x, terrain]), dtype=np.float32)
    metric = np.column_stack([
        elev / 160, east / .34, north / .34, water / 250,
        vertical / 85, road / 800, fire / 800,
        (elev - vertical) / 240
    ])
    return trees, np.ascontiguousarray(metric, dtype=np.float64), soil, wild, code // 1000


class _TerrainKernel:
    def fit(self, features, y, classes):
        _, self.points, self.soil, self.wild, self.zone = features
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        points = torch.as_tensor(self.points, device=device)
        soil, wild, zone = [torch.as_tensor(t, device=device)
                            for t in (self.soil, self.wild, self.zone)]
        n = len(y)
        D = torch.empty((n, n), dtype=torch.float64, device=device)
        local = torch.empty(n, dtype=torch.float64, device=device)
        k = min(n, 10)
        for i in range(0, n, 256):
            sl = slice(i, min(i + 256, n))
            d = torch.cdist(points[sl], points, compute_mode="donot_use_mm_for_euclid_dist").square_()
            d += .85 * (soil[sl, None] != soil).double()
            d += 3.0 * (wild[sl, None] != wild).double()
            d += .32 * (zone[sl, None] != zone).double()
            D[sl] = d
            local[sl] = torch.sqrt(torch.topk(d, k, largest=False).values[:, -1]).clamp(.35, 2.8)
        self.local = local.cpu().numpy()
        self.k = k
        for i in range(0, n, 256):
            sl = slice(i, min(i + 256, n))
            d = D[sl].sqrt()
            u = d / torch.sqrt(local[sl, None] * local)
            D[sl] = .55 * (1 + 1.5 * u) * torch.exp(-1.5 * u) + .45 * torch.exp(-.65 * d)
        D.diagonal().add_(.055)
        target = torch.as_tensor((y[:, None] == classes).astype(np.float64), device=device)
        target -= 1.0 / len(classes)
        factor, info = torch.linalg.cholesky_ex(D)
        if int(info.item()) == 0:
            weights = torch.cholesky_solve(target, factor)
        else:
            del factor
            weights = torch.linalg.solve(D, target)
        self.weights = np.ascontiguousarray(weights.cpu().numpy())

    def predict(self, features):
        _, points, soil, wild, zone = features
        out = []
        for i in range(0, len(points), 96):
            sl = slice(i, i + 96)
            d = cdist(points[sl], self.points, metric="sqeuclidean")
            d += .85 * (soil[sl, None] != self.soil)
            d += 3.0 * (wild[sl, None] != self.wild)
            d += .32 * (zone[sl, None] != self.zone)
            np.sqrt(d, out=d)
            local = np.clip(np.partition(d, self.k - 1, axis=1)[:, self.k - 1], .35, 2.8)
            u = 1.5 * d / np.sqrt(local[:, None] * self.local)
            kernel = .55 * (1 + u) * np.exp(-u) + .45 * np.exp(-.65 * d)
            score = np.einsum("ij,jk->ik", kernel, self.weights, optimize=False)
            out.append(softmax(5.3 * score, axis=1))
        return np.vstack(out)


class Classifier:
    def _train(self, X, y, seed):
        features = _features(X)
        self.kernel = _TerrainKernel()
        self.kernel.fit(features, y, self.classes)
        self.forest = ExtraTreesClassifier(
            n_estimators=560, max_features=.82, min_samples_leaf=1,
            criterion="gini", n_jobs=1, random_state=seed)
        self.forest.fit(features[0], y)
        self.boost = HistGradientBoostingClassifier(
            learning_rate=.07, max_iter=650, max_leaf_nodes=31,
            min_samples_leaf=12, l2_regularization=1.2,
            early_stopping=False, random_state=seed)
        self.boost.fit(features[0], y)
        nodes = [tree.nodes for stage in self.boost._predictors for tree in stage]
        offsets = np.cumsum([0] + [len(t) for t in nodes[:-1]], dtype=np.int32)
        packed = np.concatenate(nodes)
        bases = np.repeat(offsets, [len(t) for t in nodes])
        leaves = packed["is_leaf"].astype(bool)
        ids = np.arange(len(packed), dtype=np.int32)
        self._roots = offsets
        self._left = np.where(leaves, ids, bases + packed["left"]).astype(np.int32)
        self._right = np.where(leaves, ids, bases + packed["right"]).astype(np.int32)
        self._feat = packed["feature_idx"].astype(np.int32)
        self._cut = packed["num_threshold"].copy()
        self._value = packed["value"].copy()
        self._missing = packed["missing_go_to_left"].astype(bool)
        self._depth = int(packed["depth"].max())

    def _probabilities(self, X):
        f = _features(X)
        a = self.kernel.predict(f)
        b = self.forest.predict_proba(f[0])
        if len(X) > 8:
            c = self.boost.predict_proba(f[0])
        else:
            scores = []
            for row in f[0]:
                pos = self._roots
                for _ in range(self._depth):
                    v = row[self._feat[pos]]
                    left = np.where(np.isnan(v), self._missing[pos], v <= self._cut[pos])
                    nxt = np.where(left, self._left[pos], self._right[pos])
                    if np.array_equal(nxt, pos):
                        break
                    pos = nxt
                raw = self._value[pos].reshape(len(self.boost._predictors), -1).sum(axis=0)
                raw = raw + self.boost._baseline_prediction.ravel()
                if len(raw) == 1:
                    raw = np.array([0., raw[0]])
                scores.append(softmax(raw))
            c = np.asarray(scores)
        return a, b, c

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train)
        self.classes = np.unique(y)
        train, valid = train_test_split(np.arange(len(y)), test_size=.16,
                                       stratify=y, random_state=seed)
        self._train(X[train], y[train], seed)
        a, b, c = self._probabilities(X[valid])
        target = np.searchsorted(self.classes, y[valid])
        candidates = []
        for i in range(1, 19):
            for j in range(1, 20 - i):
                w = np.array([i, j, 20 - i - j]) / 20.
                p = w[0] * a + w[1] * b + w[2] * c
                acc = np.mean(p.argmax(axis=1) == target)
                loss = -np.log(np.maximum(1e-12, p[np.arange(len(target)), target])).mean()
                candidates.append((acc - .025 * loss, w))
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        self.weights = np.mean([w for _, w in candidates[:12]], axis=0)
        del self.forest, self.boost, self.kernel
        self._train(X, y, seed)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32).reshape(-1, 54)
        if len(X) == 0:
            return self.classes[:0].copy()
        a, b, c = self._probabilities(X)
        w = self.weights
        return self.classes[np.argmax(w[0] * a + w[1] * b + w[2] * c, axis=1)]
