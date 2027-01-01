import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.utils.parallel import _get_threadpool_controller


_SOIL_CODES = np.array([
    2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502, 4201, 4703,
    4704, 4744, 4758, 5101, 5151, 6101, 6102, 6731, 7101, 7102,
    7103, 7201, 7202, 7700, 7701, 7702, 7709, 7710, 7745, 7746,
    7755, 7756, 7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
], dtype=np.int32)


def _features(data):
    x = np.asarray(data, dtype=np.float32)
    elevation, aspect, slope, water, drop, road, morning, noon, evening, fire = x[:, :10].T
    azimuth = np.deg2rad(aspect)
    grade = np.deg2rad(slope)
    east = np.sin(azimuth)
    north = np.cos(azimuth)
    soil = np.argmax(x[:, 14:54], axis=1)
    wilderness = np.argmax(x[:, 10:14], axis=1)
    code = _SOIL_CODES[soil]
    hydro = np.hypot(water, drop)

    derived = [
        soil, wilderness, code // 1000, (code // 100) % 10,
        elevation - drop, elevation + drop, hydro,
        drop / (water + 10), water * np.tan(grade) - drop,
        east, north, east * np.sin(grade), north * np.sin(grade),
        morning - evening, morning + evening - 2 * noon,
        road + fire, road - fire, np.minimum(road, fire),
        road + water, road - water, fire + water, fire - water,
    ]
    return np.ascontiguousarray(np.column_stack([x] + derived), dtype=np.float32)


class _TreeBlock:
    def __init__(self, trees, boosted):
        self.boosted = boosted
        sizes = [len(t.nodes) if boosted else t.node_count for t in trees]
        self.roots = np.cumsum([0] + sizes[:-1], dtype=np.int32)
        size = sum(sizes)
        self.feature = np.zeros(size, np.uint8)
        self.threshold = np.zeros(size, np.float64)
        self.left = np.empty(size, np.int32)
        self.right = np.empty(size, np.int32)
        self.value = (np.empty(size, np.float64) if boosted else
                      np.empty((size, trees[0].value.shape[-1]), np.float32))
        self.depth = 0
        for tree, start, count in zip(trees, self.roots, sizes):
            if boosted:
                nodes = tree.nodes
                leaf = nodes["is_leaf"].astype(bool)
                feature = nodes["feature_idx"]
                threshold = nodes["num_threshold"]
                left, right = nodes["left"], nodes["right"]
                depth = int(nodes["depth"].max())
                value = nodes["value"]
            else:
                left, right = tree.children_left, tree.children_right
                leaf = left < 0
                feature, threshold = tree.feature, tree.threshold
                depth = tree.max_depth
                counts = tree.value[:, 0, :]
                value = counts / counts.sum(axis=1, keepdims=True)
            target = slice(start, start + count)
            indices = np.arange(count, dtype=np.int32)
            self.left[target] = start + np.where(leaf, indices, left)
            self.right[target] = start + np.where(leaf, indices, right)
            self.feature[target] = np.where(leaf, 0, feature)
            self.threshold[target] = threshold
            self.value[target] = value
            self.depth = max(self.depth, depth)

    def evaluate(self, x):
        row = np.arange(len(x))[:, None]
        node = self.roots[None, :]
        for _ in range(self.depth):
            go_left = x[row, self.feature[node]] <= self.threshold[node]
            node = np.where(go_left, self.left[node], self.right[node])
        return self.value[node]


class Classifier:
    def fit(self, X_train, y_train, seed):
        x = _features(X_train)
        y = np.asarray(y_train)
        self.classes = np.unique(y)
        self.forests = []
        self.boosters = []
        with _get_threadpool_controller().limit(limits=1):
            for i, (features, leaf) in enumerate([(0.48, 1), (0.88, 1)]):
                model = ExtraTreesClassifier(
                    n_estimators=256, max_features=features,
                    min_samples_leaf=leaf, random_state=int(seed) + i,
                    n_jobs=1,
                ).fit(x, y)
                self.forests.append(_TreeBlock(
                    [t.tree_ for t in model.estimators_], False
                ))
                del model

            for i, (leaves, minimum, rate) in enumerate([
                (31, 11, 0.075), (63, 7, 0.065)
            ]):
                settings = dict(
                    max_leaf_nodes=leaves, min_samples_leaf=minimum,
                    learning_rate=rate, l2_regularization=0.65,
                    max_features=0.85, random_state=int(seed) + 19 + i,
                    categorical_features=None,
                )
                pilot = HistGradientBoostingClassifier(
                    **settings, max_iter=950, early_stopping=True,
                    validation_fraction=0.12, n_iter_no_change=65,
                    tol=0.0001,
                ).fit(x, y)
                rounds = min(1000, max(100, int(np.argmax(pilot.validation_score_) * 1.10)))
                del pilot
                model = HistGradientBoostingClassifier(
                    **settings, max_iter=rounds, early_stopping=False
                ).fit(x, y)
                block = _TreeBlock(
                    [tree for stage in model._predictors for tree in stage], True
                )
                self.boosters.append((block, model._baseline_prediction.ravel().copy()))
                del model
        return self

    def predict(self, X):
        x = _features(X)
        result = np.empty(len(x), dtype=self.classes.dtype)
        for start in range(0, len(x), 64):
            batch = x[start:start + 64]
            scores = np.zeros((len(batch), len(self.classes)), dtype=np.float64)
            for forest in self.forests:
                scores += 0.20 * forest.evaluate(batch).mean(axis=1, dtype=np.float64)
            for block, bias in self.boosters:
                leaves = block.evaluate(batch).reshape(len(batch), -1, len(bias))
                logits = leaves.sum(axis=1) + bias
                if len(bias) == 1:
                    p = 1 / (1 + np.exp(-logits))
                    probabilities = np.column_stack((1 - p, p))
                else:
                    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                scores += 0.30 * probabilities
            result[start:start + len(batch)] = self.classes[np.argmax(scores, axis=1)]
        return result
