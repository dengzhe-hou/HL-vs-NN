import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    _codes = np.array([
        2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502, 4201, 4703,
        4704, 4744, 4758, 5101, 5151, 6101, 6102, 6731, 7101, 7102,
        7103, 7201, 7202, 7700, 7701, 7702, 7709, 7710, 7745, 7746,
        7755, 7756, 7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776,
    ], dtype=np.int32)

    def _features(self, x):
        z, aspect, slope, water, vertical, road = x[:, :6].T
        fire = x[:, 9]
        az = np.deg2rad(aspect)
        inc = np.sin(np.deg2rad(slope))
        north = inc * np.cos(az)
        east = inc * np.sin(az)
        wild = x[:, 10:14].argmax(axis=1)
        soil = x[:, 14:54].argmax(axis=1)
        code = self._codes[soil]
        climate = code // 1000
        geology = code // 100 % 10
        tree = np.column_stack((
            x, north, east, z - vertical, np.hypot(water, vertical),
            vertical / (20 + water), road + fire, road - fire,
            road + water, fire + water, road - water, fire - water,
            np.minimum(road, fire), np.maximum(road, fire),
            wild, code, climate, geology, code // 100,
        )).astype(np.float32)
        loc = np.column_stack((z / 90, road / 525, fire / 525))
        land = np.column_stack((
            water / 240, vertical / 65, np.sqrt(np.maximum(0, water)) / 10,
            north / .34, east / .34, slope / 22,
        ))
        return tree, (loc, land, wild, soil, climate, geology)

    def _compare(self, query, train_ids=None, need_kernel=False):
        loc, land, wild, soil, climate, geology = query
        rl, rt, rw, rs, rc, rg = self.ref
        d = cdist(loc, rl, "sqeuclidean")
        t = cdist(land, rt, "sqeuclidean")
        sw = wild[:, None] == rw
        ss = soil[:, None] == rs
        sc = climate[:, None] == rc
        sg = geology[:, None] == rg
        dz = loc[:, 0, None] - rl[:, 0]
        kernel = None
        if need_kernel:
            sf = .42 + .32 * ss + .16 * sc + .10 * sg
            tm = np.exp(-.38 * t)
            kernel = (.12 + .88 * sw) * (
                .32 * np.exp(-.5 * d) * (.67 + .33 * tm) * (.70 + .30 * ss)
                + .46 * np.exp(-.095 * d) * sf * (.32 + .68 * tm)
                + .22 * np.exp(-.09 * dz**2 - .17 * t) * sf
            )
        dw = land[:, 0, None] - rt[:, 0]
        dv = land[:, 1, None] - rt[:, 1]
        local = d + .24 * dw**2 + .12 * dv**2 + .035 * t
        local += 18 * (~sw) + .19 * (~ss)
        ecological = .55 * d + .56 * t + .34 * dz**2
        ecological += 12 * (~sw) + 1.35 * (~ss) + .6 * (~sc) + .35 * (~sg)
        spatial = d + .07 * dw**2 + 24 * (~sw)
        metrics = (spatial, local, ecological)
        if train_ids is not None:
            rows = np.arange(len(train_ids))
            for metric in metrics:
                metric[rows, train_ids] = np.inf

        columns = []
        for metric in metrics:
            for ids in self.groups:
                ranks = np.minimum([0, 2, 7, 19], max(0, len(ids) - 2))
                distances = np.partition(metric[:, ids], np.unique(ranks), axis=1)
                columns.append(np.log1p(distances[:, ranks]))
        summary = np.column_stack(columns).astype(np.float32)

        k = min(48, len(rl) - 1)
        proximity = np.minimum(local, .72 * ecological + .08)
        candidates = np.argpartition(proximity, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(proximity, candidates, axis=1),
                           axis=1, kind="stable")
        neighbors = np.take_along_axis(candidates, order, axis=1)
        return kernel, summary, neighbors

    def _pairs(self, tree, nbr):
        cols = [0, 2, 3, 4, 5, 9, 54, 55, 56]
        q = tree[:, cols]
        r = self.raw_pair[nbr]
        delta = np.abs(q[:, None, :] - r)
        road = delta[:, :, 4]
        fire = delta[:, :, 5]
        water = delta[:, :, 2]
        horizontal = np.maximum(np.maximum(road, fire), water)
        z = delta[:, :, 0]
        slope = .5 * (q[:, None, 1] + r[:, :, 1])
        extra = [
            horizontal, np.minimum(road, fire), np.abs(road - fire),
            z / (30 + horizontal), z / (4 + horizontal * np.tan(np.deg2rad(slope))),
            np.hypot(delta[:, :, 6], delta[:, :, 7]),
            np.minimum(q[:, None, 2], r[:, :, 2]),
            np.minimum(q[:, None, 4], r[:, :, 4]),
            np.minimum(q[:, None, 5], r[:, :, 5]),
            .5 * (q[:, None, 0] + r[:, :, 0]), slope,
        ]
        for col in (67, 68, 69, 70):
            extra.append(tree[:, col, None] == self.tree_ref[nbr, col])
        return np.concatenate((delta, np.stack(extra, axis=-1)), axis=-1).astype(
            np.float32, copy=False)

    def _votes(self, probabilities, neighbors):
        labels = self.y[neighbors]
        features = []
        for c in self.classes:
            values = np.where(labels == c, probabilities, 0.)
            k = min(3, values.shape[1])
            best = np.partition(values, values.shape[1] - k, axis=1)[:, -k:]
            features.extend((best.max(axis=1), best.mean(axis=1),
                             (values**3).sum(axis=1), values.sum(axis=1)))
        return np.column_stack(features).astype(np.float32)

    def _pair_model(self, seed):
        return HistGradientBoostingClassifier(
            max_iter=190, max_leaf_nodes=25, min_samples_leaf=65,
            learning_rate=.09, l2_regularization=4, early_stopping=False,
            random_state=seed,
        )

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            return self._fit(np.asarray(X_train, dtype=np.float32),
                             np.asarray(y_train, dtype=np.int64), seed)

    def _fit(self, x, y, seed):
        self.classes = np.unique(y)
        self.y = y
        self.groups = [np.flatnonzero(y == c) for c in self.classes]
        tree, self.ref = self._features(x)
        self.tree_ref = tree
        self.raw_pair = tree[:, [0, 2, 3, 4, 5, 9, 54, 55, 56]]
        n = len(y)
        gram = np.empty((n, n), dtype=np.float64)
        summaries, adjacent, pair_blocks = [], [], []
        for start in range(0, n, 64):
            ids = np.arange(start, min(n, start + 64))
            query = tuple(a[ids] for a in self.ref)
            kernel, summary, neighbors = self._compare(query, ids, True)
            gram[ids] = kernel
            summaries.append(summary)
            adjacent.append(neighbors)
            pair_blocks.append(self._pairs(tree[ids], neighbors))
        self.svm = SVC(C=12., kernel="precomputed", probability=True,
                       random_state=seed, cache_size=512).fit(gram, y)
        del gram
        summary = np.concatenate(summaries)
        neighbors = np.concatenate(adjacent)
        pairs = np.concatenate(pair_blocks)
        del pair_blocks
        target = y[:, None] == y[neighbors]
        votes = np.empty((n, 4 * len(self.classes)), dtype=np.float32)
        folds = StratifiedKFold(4, shuffle=True, random_state=seed)
        for fit_ids, test_ids in folds.split(tree, y):
            allowed = np.zeros(n, dtype=bool)
            allowed[fit_ids] = True
            use = allowed[:, None] & allowed[neighbors]
            model = self._pair_model(seed)
            model.fit(pairs[use], target[use])
            flat = pairs[test_ids].reshape(-1, pairs.shape[-1])
            prob = model.predict_proba(flat)[:, 1].reshape(len(test_ids), -1)
            votes[test_ids] = self._votes(prob, neighbors[test_ids])
        self.pair = self._pair_model(seed)
        self.pair.fit(pairs.reshape(-1, pairs.shape[-1]), target.ravel())
        del pairs
        augmented = np.column_stack((tree, summary, votes))
        self.local_boost = HistGradientBoostingClassifier(
            max_iter=360, learning_rate=.055, max_leaf_nodes=15,
            min_samples_leaf=24, l2_regularization=4,
            early_stopping=False, random_state=seed,
        ).fit(augmented, y)
        self.forest = ExtraTreesClassifier(
            n_estimators=360, max_features=.78, n_jobs=1, random_state=seed,
        ).fit(tree, y)
        self.boost = HistGradientBoostingClassifier(
            max_iter=700, learning_rate=.065, max_leaf_nodes=25,
            min_samples_leaf=12, l2_regularization=1.4, early_stopping=True,
            validation_fraction=.1, n_iter_no_change=55, random_state=seed,
        ).fit(tree, y)
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=np.float32)
        result = np.empty(len(x), dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            for start in range(0, len(x), 64):
                sl = slice(start, start + 64)
                tree, query = self._features(x[sl])
                kernel, summary, neighbors = self._compare(query, need_kernel=True)
                pairs = self._pairs(tree, neighbors)
                prob = self.pair.predict_proba(pairs.reshape(-1, pairs.shape[-1]))
                votes = self._votes(prob[:, 1].reshape(neighbors.shape), neighbors)
                augmented = np.column_stack((tree, summary, votes))
                score = .52 * self.local_boost.predict_proba(augmented)
                score += .25 * self.svm.predict_proba(kernel)
                score += .12 * self.forest.predict_proba(tree)
                score += .11 * self.boost.predict_proba(tree)
                result[sl] = self.classes[score.argmax(axis=1)]
        return result
