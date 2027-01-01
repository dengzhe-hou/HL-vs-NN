import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


def _features(x):
    x = np.asarray(x, dtype=np.float32, order="C")
    elevation, aspect, slope, water, vertical, road, h9, h12, h15, fire = x[:, :10].T
    angle = np.deg2rad(aspect)
    incline = np.deg2rad(slope)
    east = np.sin(angle) * np.sin(incline)
    north = np.cos(angle) * np.sin(incline)
    soil = np.argmax(x[:, 14:54], axis=1)
    wilderness = np.argmax(x[:, 10:14], axis=1)
    # The first two digits of each USFS soil code describe climate and geology.
    climate = np.array([2]*6 + [3]*3 + [4]*8 + [5] + [7]*16 + [8]*6)
    geology = np.array([7,7,7,7,7,7,5,5,5,7,7,7,7,7,7,7,7,7,
                        1,1,1,2,2,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7])
    extra = np.column_stack((
        east, north, np.sin(angle), np.cos(angle),
        elevation - vertical, np.hypot(water, vertical),
        vertical / (water + 10), water * np.tan(incline) - vertical,
        road + fire, road - fire, road + water, fire + water,
        np.minimum(road, fire), road / (fire + road + 10),
        h9 - h15, h12 - (h9 + h15) * .5,
        soil, wilderness, climate[soil], geology[soil]
    ))
    trees = np.ascontiguousarray(np.column_stack((x, extra)), dtype=np.float32)
    terrain = np.column_stack((
        elevation, road, fire, water, vertical, elevation - vertical,
        east, north, slope, h9, h12, h15,
        np.sqrt(water), np.sqrt(road), np.sqrt(fire)
    )).astype(np.float64)
    return trees, terrain, soil, wilderness


class _Kernel:
    def __init__(self, spatial):
        self.spatial = spatial

    def fit(self, f, y):
        _, raw, self.soil, self.area = f
        if self.spatial:
            scales = [145, 550, 550, 240, 100, 320, .50, .50, 34,
                      170, 170, 170, 32, 80, 80]
            self.soil_cost = 1.05
            self.area_cost = 4.
        else:
            scales = [175, 1100, 1100, 300, 75, 390, .30, .30, 23,
                      100, 100, 100, 18, 57, 57]
            self.soil_cost = 1.8
            self.area_cost = 3.
        self.scales = np.asarray(scales)
        self.train = np.ascontiguousarray(raw / self.scales)
        device = torch.device("cuda")
        t = torch.as_tensor(self.train, device=device)
        s = torch.as_tensor(self.soil, device=device)
        a = torch.as_tensor(self.area, device=device)
        n = len(y)
        k = torch.empty((n, n), device=device, dtype=torch.float64)
        for start in range(0, n, 512):
            sl = slice(start, start + 512)
            r = torch.cdist(t[sl], t).square_()
            r.add_((s[sl, None] != s[None, :]) * self.soil_cost)
            r.add_((a[sl, None] != a[None, :]) * self.area_cost)
            r.sqrt_()
            k[sl] = (1 + r) * torch.exp(-r) * .75 + .25 * torch.exp(-2 * r)
        k.diagonal().fill_(1.035 if self.spatial else 1.065)
        target = np.eye(7)[y]
        self.prior = target.mean(axis=0)
        rhs = torch.as_tensor(target - self.prior, device=device)
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(k)).cpu().numpy()

    def predict(self, f):
        _, raw, soil, area = f
        t = np.ascontiguousarray(raw / self.scales)
        result = np.empty((len(raw), 7))
        for start in range(0, len(raw), 64):
            sl = slice(start, start + 64)
            r = cdist(t[sl], self.train, "sqeuclidean")
            r += (soil[sl, None] != self.soil) * self.soil_cost
            r += (area[sl, None] != self.area) * self.area_cost
            np.sqrt(r, out=r)
            k = .75 * (1 + r) * np.exp(-r) + .25 * np.exp(-2 * r)
            result[sl] = np.einsum("ij,jk->ik", k, self.coef, optimize=False)
        return result + self.prior


class _Forest:
    def fit(self, x, y, seed):
        model = ExtraTreesClassifier(n_estimators=480, max_features=.82,
                                     random_state=seed, n_jobs=1)
        model.fit(x, y)
        self.classes = model.classes_
        self.offsets = np.cumsum([0] + [e.tree_.node_count for e in model.estimators_[:-1]])
        feat, threshold, left, right, values = [], [], [], [], []
        for offset, est in zip(self.offsets, model.estimators_):
            t = est.tree_
            feat.append(np.maximum(t.feature, 0).astype(np.uint8))
            threshold.append(t.threshold)
            indices = np.arange(t.node_count)
            left.append((np.where(t.children_left < 0, indices, t.children_left) + offset).astype(np.int32))
            right.append((np.where(t.children_right < 0, indices, t.children_right) + offset).astype(np.int32))
            # Fully grown leaves are pure except for repeated conflicting rows.
            v = t.value[:, 0]
            values.append((v / v.sum(axis=1, keepdims=True)).astype(np.float32))
        self.feat, self.threshold, self.left, self.right, self.values = map(
            np.concatenate, (feat, threshold, left, right, values))

    def predict(self, x):
        result = np.zeros((len(x), 7))
        for start in range(0, len(x), 64):
            xb = x[start:start+64]
            rows = np.arange(len(xb))[:, None]
            node = np.broadcast_to(self.offsets, (len(xb), len(self.offsets)))
            while True:
                nxt = np.where(xb[rows, self.feat[node]] <= self.threshold[node],
                               self.left[node], self.right[node])
                if np.array_equal(nxt, node):
                    break
                node = nxt
            result[start:start+len(xb), self.classes] = self.values[node].mean(axis=1, dtype=np.float64)
        return result


class _Boost:
    def fit(self, x, y, seed, rounds=None):
        model = HistGradientBoostingClassifier(
            learning_rate=.075, max_iter=850 if rounds is None else rounds,
            max_leaf_nodes=31, min_samples_leaf=10, l2_regularization=1.2,
            early_stopping=rounds is None, n_iter_no_change=65,
            validation_fraction=.10, random_state=seed)
        model.fit(x, y)
        self.rounds = model.n_iter_
        self.classes = model.classes_
        self.base = model._baseline_prediction.ravel().copy()
        nodes = [p.nodes for stage in model._predictors for p in stage]
        self.roots = np.cumsum([0] + [len(n) for n in nodes[:-1]])
        all_nodes = np.concatenate(nodes)
        self.feature = all_nodes["feature_idx"]
        self.threshold = all_nodes["num_threshold"]
        offset = np.repeat(self.roots, [len(n) for n in nodes])
        leaf = all_nodes["is_leaf"].astype(bool)
        ix = np.arange(len(all_nodes))
        self.left = np.where(leaf, ix, offset + all_nodes["left"]).astype(np.int32)
        self.right = np.where(leaf, ix, offset + all_nodes["right"]).astype(np.int32)
        self.value = all_nodes["value"]

    def predict(self, x):
        result = np.zeros((len(x), 7))
        for start in range(0, len(x), 16):
            xb = x[start:start+16]
            rows = np.arange(len(xb))[:, None]
            node = np.broadcast_to(self.roots, (len(xb), len(self.roots)))
            while True:
                nxt = np.where(xb[rows, self.feature[node]] <= self.threshold[node],
                               self.left[node], self.right[node])
                if np.array_equal(nxt, node):
                    break
                node = nxt
            z = self.value[node].reshape(len(xb), self.rounds, -1).sum(axis=1) + self.base
            if z.shape[1] == 1:
                z = np.column_stack((np.zeros(len(xb)), z[:, 0]))
            p = np.exp(z - z.max(axis=1, keepdims=True))
            result[start:start+len(xb), self.classes] = p / p.sum(axis=1, keepdims=True)
        return result


class Classifier:
    def _fit_models(self, f, y, seed, rounds=None):
        self.kernels = [_Kernel(True), _Kernel(False)]
        for k in self.kernels:
            k.fit(f, y)
        self.forest = _Forest()
        self.forest.fit(f[0], y, seed)
        self.boost = _Boost()
        self.boost.fit(f[0], y, seed, rounds)

    def _scores(self, f):
        return [k.predict(f) for k in self.kernels] + [
            self.forest.predict(f[0]), self.boost.predict(f[0])]

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        f = _features(X_train)
        tr, va = train_test_split(np.arange(len(y)), test_size=.15,
                                  stratify=y, random_state=seed)
        self._fit_models(tuple(v[tr] for v in f), y[tr], seed)
        rounds = min(1000, int(self.boost.rounds * 1.10) + 1)
        scores = self._scores(tuple(v[va] for v in f))
        candidates = []
        target = y[va]
        for i in range(9):
            for j in range(9-i):
                for k in range(9-i-j):
                    weights = np.array([i, j, k, 8-i-j-k]) / 8.
                    p = sum(w * s for w, s in zip(weights, scores))
                    margins = p[np.arange(len(va)), target].copy()
                    p[np.arange(len(va)), target] = -np.inf
                    margins -= p.max(axis=1)
                    quality = np.mean(.5 * (margins > 0) +
                                      .5 / (1 + np.exp(-18 * margins)))
                    candidates.append((quality, weights))
        candidates.sort(key=lambda item: item[0], reverse=True)
        self.weights = np.mean([w for _, w in candidates[:12]], axis=0)
        self._fit_models(f, y, seed, rounds)
        return self

    def predict(self, X):
        scores = self._scores(_features(X))
        return np.argmax(sum(w * s for w, s in zip(self.weights, scores)), axis=1)
