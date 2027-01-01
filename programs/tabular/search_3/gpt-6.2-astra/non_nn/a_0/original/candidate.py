import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _features(X):
        x = np.ascontiguousarray(X, dtype=np.float32)
        z, aspect, slope, water, drop, road, am, noon, pm, fire = x[:, :10].T
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)
        angle = np.deg2rad(aspect)
        grade = np.tan(np.deg2rad(np.clip(slope, 0, 85)))
        east = grade * np.sin(angle)
        north = grade * np.cos(angle)
        base = z - drop
        extra = np.column_stack((
            base, np.hypot(water, drop), drop / (water + 10),
            east, north, np.sin(angle), np.cos(angle),
            fire + road, fire - road, np.minimum(fire, road),
            fire + water, road + water, fire - water, road - water,
            am - pm, am + pm, noon - (am + pm) * .5, soil, wild
        ))
        trees = np.ascontiguousarray(np.column_stack((x, extra)), dtype=np.float32)
        terrain = np.column_stack((
            z / 160, base / 280, water / 240, drop / 90,
            road / 950, fire / 900, east / .40, north / .40, slope / 30
        ))
        spatial = np.column_stack((
            z / 115, water / 330, drop / 140, road / 480,
            fire / 480, east / .85, north / .85
        ))
        # Road and fire distances change by at most the horizontal displacement.
        # A third search emphasizes these two coordinates on a finer scale.
        location = np.column_stack((
            road / 125, fire / 125, water / 150, z / 55,
            drop / 110, east / .95, north / .95
        ))
        pair = np.column_stack((z, water, drop, road, fire, base, east, north,
                                slope, am, noon, pm)).astype(np.float32)
        return (trees, np.ascontiguousarray(terrain, dtype=np.float64),
                np.ascontiguousarray(spatial, dtype=np.float64),
                np.ascontiguousarray(location, dtype=np.float64), soil, wild, pair)

    def _search(self, f, start, stop, training):
        tr = self.ref_
        sl = slice(start, stop)
        soil_diff = f[4][sl, None] != tr[4]
        wild_diff = f[5][sl, None] != tr[5]
        a = cdist(f[1][sl], tr[1], "sqeuclidean")
        b = cdist(f[2][sl], tr[2], "sqeuclidean")
        c = cdist(f[3][sl], tr[3], "sqeuclidean")
        a += 1.25 * soil_diff + 4.0 * wild_diff
        b += .65 * soil_diff + 5.0 * wild_diff
        c += .30 * soil_diff + 20.0 * wild_diff
        kernel = (.38 * np.exp(-.42 * a) + .17 * np.exp(-.085 * a)
                  + .32 * np.exp(-.72 * b) + .13 * np.exp(-.28 * c))
        if training:
            r = np.arange(stop - start)
            for d in (a, b, c):
                d[r, r + start] = np.inf
        summaries = []
        candidates = []
        k = min(40, len(self.y_) - 1)
        for d in (a, b, c):
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            dist = np.take_along_axis(d, idx, axis=1)
            order = np.lexsort((idx, dist), axis=1)
            idx = np.take_along_axis(idx, order, axis=1)
            dist = np.take_along_axis(dist, order, axis=1)
            candidates.append(idx[:, :24])
            labels = self.eye_[self.y_[idx]]
            for count in (6, k):
                near = dist[:, :count]
                radius = np.maximum(near[:, -1:], .025)
                w = np.exp(-near / radius) / np.sqrt(.035 + near)
                summaries.append((w[:, :, None] * labels[:, :count]).sum(axis=1)
                                 / w.sum(axis=1, keepdims=True))
            summaries.append(np.log1p(dist[:, [0, -1]]))
        return kernel, np.column_stack(summaries).astype(np.float32), np.concatenate(
            candidates, axis=1)

    def _pairs(self, f, query, ref):
        q = f[6][query]
        r = self.ref_[6][ref]
        delta = q - r
        diff = np.abs(delta)
        displacement = np.maximum.reduce((diff[:, 1], diff[:, 3], diff[:, 4]))
        soil_q = f[4][query]
        soil_r = self.ref_[4][ref]
        wild_q = f[5][query]
        wild_r = self.ref_[5][ref]
        return np.ascontiguousarray(np.column_stack((
            diff, displacement, diff[:, 0] / (30 + displacement),
            diff[:, 3] + diff[:, 4], delta[:, :6],
            q[:, :5], r[:, :5], q[:, 8], r[:, 8],
            soil_q, soil_r, soil_q == soil_r, wild_q, wild_q == wild_r
        )), dtype=np.float32)

    @staticmethod
    def _edges(candidates, start):
        idx = np.sort(candidates, axis=1)
        keep = np.ones(idx.shape, dtype=bool)
        keep[:, 1:] = idx[:, 1:] != idx[:, :-1]
        rows, cols = np.nonzero(keep)
        return (rows + start).astype(np.int32), idx[rows, cols].astype(np.int32)

    def _aggregate(self, query, ref, probability, n):
        label = self.y_[ref]
        key = query.astype(np.int64) * 7 + label
        p = np.clip(probability, .002, .998)
        odds = p / (1 - p)
        result = []
        for weight in (odds, np.sqrt(odds), odds * odds):
            votes = np.bincount(key, weights=weight, minlength=n * 7).reshape(n, 7)
            result.append(votes / np.maximum(votes.sum(axis=1, keepdims=True), 1.e-12))
        best = np.zeros(n * 7, dtype=np.float32)
        np.maximum.at(best, key, p)
        result.append(best.reshape(n, 7))
        return np.column_stack(result).astype(np.float32)

    @staticmethod
    def _pair_model(seed):
        return HistGradientBoostingClassifier(
            max_iter=190, learning_rate=.085, max_leaf_nodes=31,
            min_samples_leaf=95, l2_regularization=6, max_bins=160,
            early_stopping=False, random_state=seed)

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            self.ref_ = self._features(X_train)
            f = self.ref_
            trees = f[0]
            self.y_ = np.asarray(y_train, dtype=np.int64)
            self.classes_ = np.unique(self.y_)
            self.eye_ = np.eye(7, dtype=np.float32)
            n = len(trees)
            kernel = np.empty((n, n), dtype=np.float64)
            local = []
            queries = []
            refs = []
            for start in range(0, n, 96):
                stop = min(n, start + 96)
                kernel[start:stop], summary, candidates = self._search(
                    f, start, stop, True)
                local.append(summary)
                q, r = self._edges(candidates, start)
                queries.append(q)
                refs.append(r)
            self.svm_ = SVC(C=12, kernel="precomputed", probability=True,
                            cache_size=512, random_state=seed)
            self.svm_.fit(kernel, self.y_)
            del kernel
            query = np.concatenate(queries)
            ref = np.concatenate(refs)
            pairs = self._pairs(f, query, ref)
            target = self.y_[query] == self.y_[ref]
            folds = np.empty(n, dtype=np.int8)
            splitter = StratifiedKFold(4, shuffle=True, random_state=seed)
            for i, (_, valid) in enumerate(splitter.split(trees, self.y_)):
                folds[valid] = i
            probability = np.empty(len(ref), dtype=np.float64)
            for i in range(4):
                train = (folds[query] != i) & (folds[ref] != i)
                valid = folds[query] == i
                model = self._pair_model(seed + i)
                model.fit(pairs[train], target[train])
                probability[valid] = model.predict_proba(pairs[valid])[:, 1]
            self.pair_ = self._pair_model(seed)
            self.pair_.fit(pairs, target)
            pair_summary = self._aggregate(query, ref, probability, n)
            del pairs
            self.forest_ = ExtraTreesClassifier(
                n_estimators=500, max_features=.74, min_samples_leaf=1,
                n_jobs=1, random_state=seed)
            self.forest_.fit(trees, self.y_)
            self.base_ = HistGradientBoostingClassifier(
                max_iter=440, learning_rate=.065, max_leaf_nodes=27,
                min_samples_leaf=13, l2_regularization=1.6,
                early_stopping=False, random_state=seed)
            self.base_.fit(trees, self.y_)
            self.local_ = HistGradientBoostingClassifier(
                max_iter=255, learning_rate=.046, max_leaf_nodes=17,
                min_samples_leaf=25, l2_regularization=5,
                early_stopping=False, random_state=seed)
            self.local_.fit(np.column_stack((trees, np.concatenate(local), pair_summary)),
                            self.y_)
        return self

    def predict(self, X):
        with _get_threadpool_controller().limit(limits=1):
            f = self._features(X)
            trees = f[0]
            n = len(trees)
            if n == 0:
                return np.empty(0, dtype=np.int64)
            scores = .19 * self.forest_.predict_proba(trees)
            scores += .14 * self.base_.predict_proba(trees)
            for start in range(0, n, 96):
                stop = min(n, start + 96)
                kernel, summary, candidates = self._search(f, start, stop, False)
                scores[start:stop] += .20 * self.svm_.predict_proba(kernel)
                q, r = self._edges(candidates, start)
                p = self.pair_.predict_proba(self._pairs(f, q, r))[:, 1]
                pair_summary = self._aggregate(q - start, r, p, stop - start)
                augmented = np.column_stack((trees[start:stop], summary, pair_summary))
                scores[start:stop] += .47 * self.local_.predict_proba(augmented)
            return self.classes_[np.argmax(scores, axis=1)]
