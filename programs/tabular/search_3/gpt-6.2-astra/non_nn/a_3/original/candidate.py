import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float32)
        elev, aspect, slope, water, drop, road, am, noon, pm, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        grade = np.tan(np.deg2rad(np.clip(slope, 0, 85)))
        east = grade * np.sin(angle)
        north = grade * np.cos(angle)
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)
        stream = elev - drop
        extra = np.column_stack((
            stream, np.hypot(water, drop), drop / (water + 10),
            east, north, np.sin(angle), np.cos(angle),
            fire + road, fire - road, np.minimum(fire, road),
            fire + water, road + water, fire - water, road - water,
            am - pm, am + pm, noon - (am + pm) * .5, soil, wild,
            np.abs(road - fire), np.maximum(road, fire),
            drop - water * grade, drop + water * grade
        ))
        trees = np.ascontiguousarray(np.column_stack((x, extra)), dtype=np.float32)
        terrain = np.column_stack((
            elev / 160, stream / 280, water / 240, drop / 90,
            road / 950, fire / 900, east / .40, north / .40, slope / 30
        ))
        spatial = np.column_stack((
            elev / 115, water / 330, drop / 140, road / 480,
            fire / 480, east / .85, north / .85
        ))
        location = np.column_stack((
            elev / 60, stream / 85, water / 150, road / 195, fire / 195
        ))
        coords = tuple(np.ascontiguousarray(arr, dtype=np.float64)
                       for arr in (terrain, spatial, location))
        return trees, coords, soil, wild

    def _distances(self, features, start, stop):
        _, coords, soil, wild = features
        terrain, spatial, location = (
            cdist(query[start:stop], train, metric="sqeuclidean")
            for query, train in zip(coords, self.coords_)
        )
        soil_diff = soil[start:stop, None] != self.soil_
        wild_diff = wild[start:stop, None] != self.wild_
        terrain += 1.25 * soil_diff + 4.0 * wild_diff
        spatial += .65 * soil_diff + 5.0 * wild_diff
        location += .40 * soil_diff + 24.0 * wild_diff
        return terrain, spatial, location

    @staticmethod
    def _kernels(terrain, spatial, location):
        broad = (.42 * np.exp(-.42 * terrain) + .19 * np.exp(-.085 * terrain)
                 + .39 * np.exp(-.72 * spatial))
        geo = np.sqrt(location)
        regional = (1 + .86 * geo) * np.exp(-.86 * geo)
        fine = np.exp(-np.sqrt(.80 * location + .45 * terrain))
        detailed = .22 * broad + .37 * regional + .26 * fine
        detailed += .15 * regional * np.exp(-.32 * terrain)
        return broad, detailed

    def _neighbors(self, dist):
        count = min(48, dist.shape[1] - 1)
        idx = np.argpartition(dist, count - 1, axis=1)[:, :count]
        near = np.take_along_axis(dist, idx, axis=1)
        order = np.lexsort((idx, near), axis=1)
        near = np.take_along_axis(near, order, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        labels = self.targets_[idx]
        result = []
        for k in (5, 16, count):
            ds = near[:, :k]
            radius = np.maximum(ds[:, -1:], .015)
            weight = np.exp(-1.6 * ds / radius) / np.sqrt(.018 + ds)
            result.append(np.einsum("ij,ijk->ik", weight, labels[:, :k])
                          / weight.sum(axis=1, keepdims=True))
        result.append(np.log1p(near[:, [0, 4, -1]]))
        return result

    def _local(self, distances, start, training):
        if training:
            rows = np.arange(len(distances[0]))
            for dist in distances:
                dist[rows, start + rows] = np.inf
        parts = []
        for dist in distances:
            parts.extend(self._neighbors(dist))
        geo = distances[-1]
        for index in self.class_indices_:
            nearest = np.partition(geo[:, index], 2, axis=1)[:, :3]
            parts.append(np.log1p(nearest.min(axis=1)))
            parts.append(np.log1p(nearest.mean(axis=1)))
        return np.column_stack(parts).astype(np.float32)

    def _ridge(self, matrix, penalty):
        matrix.diagonal().add_(penalty)
        factor = torch.linalg.cholesky(matrix)
        target = torch.as_tensor(self.targets_, dtype=matrix.dtype, device=matrix.device)
        alpha = torch.cholesky_solve(target, factor)
        inverse = torch.cholesky_inverse(factor)
        loo = target - alpha / inverse.diagonal()[:, None]
        return alpha.cpu().numpy(), loo.cpu().numpy().astype(np.float32)

    @staticmethod
    def _augment(trees, neighbors, broad, detailed):
        return np.ascontiguousarray(
            np.column_stack((trees, neighbors, broad, detailed)), dtype=np.float32
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X_train)
            trees, self.coords_, self.soil_, self.wild_ = features
            self.classes_, labels = np.unique(y_train, return_inverse=True)
            self.targets_ = np.eye(len(self.classes_), dtype=np.float64)[labels]
            self.class_indices_ = [np.flatnonzero(labels == c)
                                   for c in range(len(self.classes_))]
            n = len(trees)
            broad = np.empty((n, n), dtype=np.float64)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            detailed = torch.empty((n, n), dtype=torch.float64, device=device)
            local = []
            for start in range(0, n, 80):
                stop = min(start + 80, n)
                distances = self._distances(features, start, stop)
                broad[start:stop], part = self._kernels(*distances)
                detailed[start:stop].copy_(torch.from_numpy(part))
                local.append(self._local(distances, start, True))
            self.detail_alpha_, detail_loo = self._ridge(detailed, .065)
            del detailed
            self.svm_ = SVC(C=12, kernel="precomputed", probability=True,
                            cache_size=384, random_state=seed)
            self.svm_.fit(broad, labels)
            self.broad_alpha_, broad_loo = self._ridge(
                torch.as_tensor(broad, device=device), .13
            )
            del broad
            augmented = self._augment(trees, np.concatenate(local), broad_loo, detail_loo)
            self.forest_ = ExtraTreesClassifier(
                n_estimators=500, max_features=.77, min_samples_leaf=1,
                n_jobs=1, random_state=seed
            ).fit(trees, labels)
            self.base_ = HistGradientBoostingClassifier(
                max_iter=410, learning_rate=.06, max_leaf_nodes=30,
                min_samples_leaf=13, l2_regularization=1.7,
                early_stopping=False, random_state=seed
            ).fit(trees, labels)
            self.local_ = HistGradientBoostingClassifier(
                max_iter=230, learning_rate=.043, max_leaf_nodes=16,
                min_samples_leaf=25, l2_regularization=5,
                early_stopping=False, random_state=seed
            ).fit(augmented, labels)
            self.local_forest_ = ExtraTreesClassifier(
                n_estimators=300, max_features=.48, min_samples_leaf=4,
                n_jobs=1, random_state=seed + 1
            ).fit(augmented, labels)
            self.fast_ = [self._pack(model) for model in
                          (self.base_, self.local_, self.forest_, self.local_forest_)]
        return self

    @staticmethod
    def _pack(model):
        boosting = isinstance(model, HistGradientBoostingClassifier)
        features, limits, left, right, values = [], [], [], [], []
        roots = []
        offset = 0
        estimators = ([p for stage in model._predictors for p in stage]
                      if boosting else model.estimators_)
        for estimator in estimators:
            roots.append(offset)
            if boosting:
                nodes = estimator.nodes
                leaf = nodes["is_leaf"].astype(bool)
                f = nodes["feature_idx"]
                t = nodes["num_threshold"]
                l, r = nodes["left"], nodes["right"]
                v = nodes["value"]
            else:
                tree = estimator.tree_
                leaf = tree.children_left < 0
                f, t = tree.feature, tree.threshold
                l, r = tree.children_left, tree.children_right
                v = tree.value[:, 0, :]
                v = v / v.sum(axis=1, keepdims=True)
            size = len(f)
            ids = np.arange(size, dtype=np.int32)
            features.append(np.where(leaf, 0, f).astype(np.int32))
            limits.append(t)
            left.append(np.where(leaf, ids, l).astype(np.int32) + offset)
            right.append(np.where(leaf, ids, r).astype(np.int32) + offset)
            values.append(v)
            offset += size
        baseline = model._baseline_prediction.ravel() if boosting else None
        return (np.array(roots, dtype=np.int32), np.concatenate(features),
                np.concatenate(limits), np.concatenate(left), np.concatenate(right),
                np.concatenate(values), baseline)

    @staticmethod
    def _single(row, packed):
        idx, f, t, left, right, values, baseline = packed
        while True:
            child = np.where(row[f[idx]] <= t[idx], left[idx], right[idx])
            if np.array_equal(child, idx):
                break
            idx = child
        if baseline is None:
            return values[idx].mean(axis=0)
        raw = values[idx].reshape(-1, len(baseline)).sum(axis=0) + baseline
        probs = np.exp(raw - raw.max())
        return probs / probs.sum()

    def predict(self, X):
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X)
            trees = features[0]
            result = np.empty(len(trees), dtype=self.classes_.dtype)
            for start in range(0, len(trees), 80):
                stop = min(start + 80, len(trees))
                distances = self._distances(features, start, stop)
                broad, detailed = self._kernels(*distances)
                rb = np.einsum("ij,jk->ik", broad, self.broad_alpha_, optimize=False)
                rd = np.einsum("ij,jk->ik", detailed, self.detail_alpha_, optimize=False)
                raw = trees[start:stop]
                aug = self._augment(raw, self._local(distances, start, False), rb, rd)
                score = .12 * self.svm_.predict_proba(broad)
                models = (self.base_, self.local_, self.forest_, self.local_forest_)
                for model, pack, inputs, weight in zip(
                    models, self.fast_, (raw, aug, raw, aug), (.12, .35, .16, .25)
                ):
                    if len(raw) == 1:
                        score[0] += weight * self._single(inputs[0], pack)
                    else:
                        score += weight * model.predict_proba(inputs)
                result[start:stop] = self.classes_[score.argmax(axis=1)]
            return result
