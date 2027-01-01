import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.utils.parallel import _get_threadpool_controller


_SOIL_CODES = np.array([
    2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502, 4201, 4703,
    4704, 4744, 4758, 5101, 5151, 6101, 6102, 6731, 7101, 7102,
    7103, 7201, 7202, 7700, 7701, 7702, 7709, 7710, 7745, 7746,
    7755, 7756, 7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
], dtype=np.int32)


def _features(x):
    x = np.asarray(x, dtype=np.float32)
    elev, aspect, slope, water, height, road, morning, noon, evening, fire = x[:, :10].T
    soil = np.argmax(x[:, 14:], axis=1)
    wilderness = np.argmax(x[:, 10:14], axis=1)
    code = _SOIL_CODES[soil]
    angle = np.deg2rad(aspect)
    tilt = np.deg2rad(slope)
    east, north = np.sin(angle), np.cos(angle)
    dx, dy = east * np.sin(tilt), north * np.sin(tilt)
    water3 = np.hypot(water, height)
    extra = [
        soil, wilderness, code // 1000, (code // 100) % 10, code % 100,
        east, north, dx, dy, dx + dy, dx - dy,
        elev - height, water3, height / (water + 10),
        road + fire, road - fire, road + water, road - water,
        fire + water, fire - water, np.minimum(road, fire),
        np.maximum(road, fire), np.log1p(road) - np.log1p(fire),
        morning - evening, noon - (morning + evening) * 0.5,
        elev + water * 0.35, elev - water * 0.35,
        elev + road * 0.08, elev - road * 0.08,
        elev + fire * 0.08, elev - fire * 0.08
    ]
    return np.ascontiguousarray(np.column_stack([x] + extra), dtype=np.float32)


def _metric_features(x):
    x = np.asarray(x, dtype=np.float64)
    angle = np.deg2rad(x[:, 1])
    tilt = np.deg2rad(x[:, 2])
    code = _SOIL_CODES[np.argmax(x[:, 14:], axis=1)]
    climate = np.eye(10)[code // 1000]
    rock = np.eye(10)[(code // 100) % 10]
    return np.ascontiguousarray(np.column_stack([
        x[:, 0] / 125, x[:, 3] / 270, x[:, 4] / 65,
        x[:, 5] / 720, x[:, 9] / 680, (x[:, 0] - x[:, 4]) / 250,
        np.sin(angle) * np.sin(tilt) * 2.4,
        np.cos(angle) * np.sin(tilt) * 2.4, x[:, 2] / 35,
        x[:, 10:14] * 1.8, x[:, 14:] * 0.78, climate * 0.55, rock * 0.35
    ]))


class _PackedTrees:
    def __init__(self, model, forest):
        self.forest = forest
        if forest:
            trees = [t.tree_ for t in model.estimators_]
        else:
            trees = [t.nodes for stage in model._predictors for t in stage]
            self.bias = model._baseline_prediction.ravel().copy()
        self.classes = len(model.classes_)
        sizes = [t.node_count if forest else len(t) for t in trees]
        self.roots = np.cumsum([0] + sizes[:-1], dtype=np.int32)
        total = sum(sizes)
        self.feature = np.zeros(total, dtype=np.int16)
        self.threshold = np.zeros(total, dtype=np.float64)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        if forest:
            self.values = np.empty((total, self.classes), dtype=np.float32)
        else:
            self.values = np.empty(total, dtype=np.float64)
        self.depth = 0
        for t, root, size in zip(trees, self.roots, sizes):
            sl = slice(root, root + size)
            if forest:
                leaf = t.children_left < 0
                left, right = t.children_left, t.children_right
                feature, threshold = t.feature, t.threshold
                values = t.value[:, 0, :]
                self.values[sl] = values / values.sum(axis=1, keepdims=True)
                self.depth = max(self.depth, t.max_depth)
            else:
                leaf = t["is_leaf"].astype(bool)
                left, right = t["left"], t["right"]
                feature, threshold = t["feature_idx"], t["num_threshold"]
                self.values[sl] = t["value"]
                self.depth = max(self.depth, int(t["depth"].max()))
            indices = np.arange(size, dtype=np.int32)
            self.left[sl] = root + np.where(leaf, indices, left)
            self.right[sl] = root + np.where(leaf, indices, right)
            self.feature[sl] = np.where(leaf, 0, feature)
            self.threshold[sl] = threshold

    def predict(self, x):
        chunks = []
        step = max(1, min(128, 70000 // len(self.roots)))
        for offset in range(0, len(x), step):
            block = x[offset:offset + step]
            rows = np.arange(len(block))[:, None]
            nodes = np.broadcast_to(self.roots, (len(block), len(self.roots)))
            for _ in range(self.depth):
                left = block[rows, self.feature[nodes]] <= self.threshold[nodes]
                next_nodes = np.where(left, self.left[nodes], self.right[nodes])
                if np.array_equal(next_nodes, nodes):
                    break
                nodes = next_nodes
            values = self.values[nodes]
            if self.forest:
                chunks.append(values.mean(axis=1, dtype=np.float64))
            else:
                logits = values.reshape(len(block), -1, self.classes).sum(axis=1)
                chunks.append(softmax(logits + self.bias, axis=1))
        return np.concatenate(chunks)


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        x = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_, y = np.unique(labels, return_inverse=True)
        features = _features(x)
        self.boosters = []
        with _get_threadpool_controller().limit(limits=1):
            for leaves, rate, min_leaf, rounds, fraction in [
                (31, 0.065, 12, 440, 0.90),
                (63, 0.050, 8, 420, 0.75)
            ]:
                model = HistGradientBoostingClassifier(
                    learning_rate=rate, max_iter=rounds, max_leaf_nodes=leaves,
                    max_depth=13, min_samples_leaf=min_leaf, l2_regularization=1.5,
                    max_features=fraction, early_stopping=False,
                    random_state=int(seed) + leaves
                ).fit(features, y)
                self.boosters.append(_PackedTrees(model, False))
                del model
            forest = ExtraTreesClassifier(
                n_estimators=480, max_features=0.68, min_samples_leaf=1,
                n_jobs=1, random_state=int(seed)
            ).fit(features, y)
            self.forest = _PackedTrees(forest, True)
            del forest

        self.reference = _metric_features(x)
        device = torch.device("cuda")
        with torch.inference_mode():
            ref = torch.as_tensor(self.reference, device=device)
            count = len(ref)
            kernel = torch.empty((count, count), device=device, dtype=torch.float64)
            for start in range(0, count, 512):
                d = torch.cdist(ref[start:start + 512], ref)
                kernel[start:start + 512] = (
                    0.65 * torch.exp(-d * 1.1) + 0.35 * torch.exp(-d.square() * 0.60)
                )
            kernel.diagonal().add_(0.055)
            targets = torch.as_tensor(np.eye(len(self.classes_))[y], device=device)
            self.prior = targets.mean(dim=0).cpu().numpy()
            targets -= targets.mean(dim=0)
            factor = torch.linalg.cholesky(kernel)
            self.alpha = torch.cholesky_solve(targets, factor).cpu().numpy()
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=np.float32)
        if len(x) == 0:
            return np.empty(0, dtype=self.classes_.dtype)
        features = _features(x)
        votes = 0.29 * self.forest.predict(features)
        for booster in self.boosters:
            votes += 0.21 * booster.predict(features)
        coords = _metric_features(x)
        for start in range(0, len(x), 96):
            sl = slice(start, start + 96)
            d = cdist(coords[sl], self.reference)
            k = 0.65 * np.exp(-1.1 * d) + 0.35 * np.exp(-0.60 * np.square(d))
            local = np.einsum("ij,jk->ik", k, self.alpha, optimize=False) + self.prior
            votes[sl] += 0.29 * local
        return self.classes_[votes.argmax(axis=1)]
