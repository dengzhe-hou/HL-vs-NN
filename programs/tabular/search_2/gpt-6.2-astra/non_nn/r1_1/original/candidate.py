import numpy as np
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC


def _features(x):
    x = np.asarray(x, dtype=np.float32, order="C")
    elev, aspect, slope, water, vertical, road, morning, noon, evening, fire = x[:, :10].T
    angle = np.deg2rad(aspect)
    grade = np.tan(np.deg2rad(slope))
    north = np.cos(angle)
    east = np.sin(angle)
    wild = np.argmax(x[:, 10:14], axis=1)
    soil = np.argmax(x[:, 14:54], axis=1)
    # The first two digits of each soil's USFS ecological land unit code.
    zone = np.array([
        2, 2, 2, 2, 2, 2, 3, 3, 3, 4,
        4, 4, 4, 5, 5, 6, 6, 6, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 8, 8, 8, 8, 8, 8
    ], dtype=np.int32)[soil]
    rock = np.array([
        7, 7, 7, 7, 7, 7, 5, 5, 5, 7,
        7, 7, 7, 1, 1, 1, 1, 7, 1, 1,
        1, 2, 2, 2, 7, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7
    ], dtype=np.int32)[soil]
    derived = np.column_stack((
        north, east, north * grade, east * grade,
        elev - vertical, np.hypot(water, vertical),
        vertical / (water + 25.0), road + fire, road - fire,
        road + water, road - water, fire + water, fire - water,
        morning - evening, noon - morning, noon - evening,
        soil, zone, rock, wild
    ))
    return np.ascontiguousarray(np.column_stack((x, derived)), dtype=np.float32)


def _kernel_features(f):
    scales = np.array([160, 230, 60, 1050, 1100, 0.32, 0.32], dtype=np.float32)
    cont = f[:, [0, 3, 4, 5, 9, 56, 57]] / scales
    return np.ascontiguousarray(np.column_stack((
        cont, f[:, 10:14] * 1.25, f[:, 14:54] * 0.90,
        f[:, 2] / 26.0, f[:, 7] / 85.0
    )), dtype=np.float32)


class _Boost:
    def __init__(self, model):
        self.base = model._baseline_prediction.ravel().copy()
        nodes = [p.nodes for stage in model._predictors for p in stage]
        starts = np.cumsum([0] + [len(n) for n in nodes[:-1]], dtype=np.int32)
        self.starts = starts
        all_nodes = np.concatenate(nodes)
        offset = np.repeat(starts, [len(n) for n in nodes])
        leaf = all_nodes["is_leaf"].astype(bool)
        idx = np.arange(len(all_nodes), dtype=np.int32)
        self.left = np.where(leaf, idx, offset + all_nodes["left"]).astype(np.int32)
        self.right = np.where(leaf, idx, offset + all_nodes["right"]).astype(np.int32)
        self.feature = all_nodes["feature_idx"].astype(np.int32)
        self.threshold = all_nodes["num_threshold"]
        self.value = all_nodes["value"]
        self.depth = int(all_nodes["depth"].max())
        self.k = len(self.base)

    def proba(self, x):
        out = np.empty((len(x), self.k))
        for start in range(0, len(x), 32):
            part = x[start:start + 32]
            rows = np.arange(len(part))[:, None]
            pos = self.starts[None, :]
            for _ in range(self.depth):
                go_left = part[rows, self.feature[pos]] <= self.threshold[pos]
                pos = np.where(go_left, self.left[pos], self.right[pos])
            scores = self.value[pos].reshape(len(part), -1, self.k).sum(axis=1)
            out[start:start + len(part)] = softmax(scores + self.base, axis=1)
        return out


class Classifier:
    def fit(self, X_train, y_train, seed):
        f = _features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        self.forests = []
        for cls, count, m, leaf in [
            (ExtraTreesClassifier, 500, 0.78, 1),
            (RandomForestClassifier, 360, 0.53, 1)
        ]:
            forest = cls(n_estimators=count, max_features=m, min_samples_leaf=leaf,
                         random_state=seed + count, n_jobs=1)
            forest.fit(f, y)
            self.forests.append(forest)

        self.boosts = []
        for leaves, min_leaf, rate, frac in [
            (31, 14, 0.065, 0.88),
            (55, 10, 0.05, 0.74)
        ]:
            params = dict(max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
                          learning_rate=rate, max_features=frac, l2_regularization=1.4,
                          random_state=seed + leaves)
            trial = HistGradientBoostingClassifier(
                **params, max_iter=900, early_stopping=True, scoring="loss",
                validation_fraction=0.12, n_iter_no_change=55, tol=0.00015
            ).fit(f, y)
            best = max(60, int(np.argmax(trial.validation_score_)))
            del trial
            model = HistGradientBoostingClassifier(
                **params, max_iter=int(best * 1.08), early_stopping=False
            ).fit(f, y)
            self.boosts.append(_Boost(model))
            del model

        z = _kernel_features(f)
        self.svms = []
        for gamma, cost in [(0.32, 12.0), (0.85, 5.0)]:
            svm = SVC(C=cost, gamma=gamma, probability=True, cache_size=720,
                      random_state=seed)
            self.svms.append(svm.fit(z, y))
        return self

    def predict(self, X):
        f = _features(X)
        if not len(f):
            return np.empty(0, dtype=np.int64)
        z = _kernel_features(f)
        scores = 0.18 * self.forests[0].predict_proba(f)
        scores += 0.13 * self.forests[1].predict_proba(f)
        for model in self.boosts:
            scores += 0.235 * model.proba(f)
        for svm in self.svms:
            scores += 0.11 * svm.predict_proba(z)
        return self.forests[0].classes_[np.argmax(scores, axis=1)]
