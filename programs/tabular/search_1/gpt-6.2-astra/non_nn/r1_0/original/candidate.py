import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float64)
        elevation, aspect, slope, water, vertical, road = x[:, :6].T
        fire = x[:, 9]
        azimuth = np.deg2rad(aspect)
        tilt = np.deg2rad(slope)
        north = np.cos(azimuth) * np.sin(tilt)
        east = np.sin(azimuth) * np.sin(tilt)
        water_elevation = elevation - vertical
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)

        # The three horizontal distances supply complementary location cues.
        distances = np.column_stack((water, road, fire))
        tree = np.column_stack((
            x, north, east, np.cos(azimuth), np.sin(azimuth),
            water_elevation, np.hypot(water, vertical),
            vertical / (water + 30.0),
            np.mean(distances, axis=1), np.min(distances, axis=1),
            road - fire, road + fire, road - water, fire - water,
            x[:, 6] - x[:, 8], x[:, 7] - x[:, 6],
            soil, soil // 5
        )).astype(np.float32)

        # Distances in each group have their own physical units and bandwidth.
        location = np.column_stack((
            elevation / 105.0, water / 165.0, vertical / 62.0,
            road / 450.0, fire / 450.0
        ))
        terrain = np.column_stack((
            north / 0.23, east / 0.23, slope / 17.0,
            x[:, 6] / 95.0, x[:, 7] / 95.0, x[:, 8] / 110.0
        ))
        return tree, (location, terrain, wild, soil)

    @staticmethod
    def _gpu(groups):
        return tuple(torch.as_tensor(np.ascontiguousarray(a), device="cuda")
                     for a in groups)

    @staticmethod
    def _kernel(a, b, mode):
        loc = torch.cdist(a[0], b[0], compute_mode="donot_use_mm_for_euclid_dist")
        topo = torch.cdist(a[1], b[1], compute_mode="donot_use_mm_for_euclid_dist")
        wild = (a[2][:, None] != b[2][None, :])
        soil = (a[3][:, None] != b[3][None, :])
        if mode == 0:
            d = (loc.square() + 0.16 * topo.square()).sqrt()
            cat = (1.0 - 0.86 * wild.double()) * (1.0 - 0.39 * soil.double())
            return cat * (0.65 * torch.exp(-0.78 * d)
                          + 0.35 * torch.exp(-0.31 * d.square()))
        d = (0.45 * loc.square() + 0.68 * topo.square()).sqrt()
        cat = (1.0 - 0.70 * wild.double()) * (1.0 - 0.62 * soil.double())
        return cat * (0.55 * torch.exp(-0.49 * d)
                      + 0.45 * (1.0 + 0.42 * d.square()).reciprocal())

    @staticmethod
    def _take(groups, ids):
        return tuple(g[ids] for g in groups)

    def _kernel_models(self, groups, y, train, valid):
        n = len(y)
        targets = torch.as_tensor(np.eye(7)[y], device="cuda")
        train = torch.as_tensor(train, device="cuda")
        valid = torch.as_tensor(valid, device="cuda")
        self.alpha = []
        predictions = []
        for mode, ridge in enumerate((0.035, 0.055)):
            gram = torch.empty((n, n), dtype=torch.float64, device="cuda")
            for i in range(0, n, 256):
                rows = self._take(groups, slice(i, i + 256))
                gram[i:i + 256] = self._kernel(rows, groups, mode)
            gram.diagonal().add_(ridge)
            subset = gram[train[:, None], train[None, :]]
            factor = torch.linalg.cholesky(subset)
            del subset
            coef = torch.cholesky_solve(targets[train], factor)
            del factor
            p = gram[valid[:, None], train[None, :]] @ coef
            predictions.append(p.cpu().numpy())
            factor = torch.linalg.cholesky(gram)
            self.alpha.append(torch.cholesky_solve(targets, factor))
            del gram, factor
        return predictions

    @staticmethod
    def _extra(seed):
        return ExtraTreesClassifier(
            n_estimators=448, max_features=0.85, min_samples_leaf=1,
            n_jobs=1, random_state=seed
        )

    @staticmethod
    def _boost(seed, iterations):
        return HistGradientBoostingClassifier(
            max_iter=iterations, learning_rate=0.075, max_leaf_nodes=31,
            min_samples_leaf=12, l2_regularization=1.5,
            early_stopping=False, random_state=seed
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        tree, groups = self._features(X_train)
        self.groups = self._gpu(groups)
        train, valid = train_test_split(
            np.arange(len(y)), test_size=0.16, stratify=y, random_state=seed
        )
        preds = self._kernel_models(self.groups, y, train, valid)

        extra = self._extra(seed).fit(tree[train], y[train])
        preds.append(extra.predict_proba(tree[valid]))
        del extra

        boost = self._boost(seed, 550).fit(tree[train], y[train])
        best_loss = float("inf")
        for iteration, prob in enumerate(boost.staged_predict_proba(tree[valid]), 1):
            if iteration >= 100 and iteration % 25 == 0:
                loss = -np.log(np.maximum(prob[np.arange(len(valid)), y[valid]], 1e-15)).mean()
                if loss < best_loss:
                    best_loss = loss
                    best_iter = iteration
                    best_prob = prob.copy()
        preds.append(best_prob)
        del boost

        # Average nearby high-performing mixtures to stabilize holdout choices.
        candidates = []
        for a in range(0, 11):
            for b in range(0, 11 - a):
                for c in range(0, 11 - a - b):
                    w = np.array([a, b, c, 10 - a - b - c]) / 10.0
                    scores = sum(v * p for v, p in zip(w, preds))
                    accuracy = np.mean(scores.argmax(axis=1) == y[valid])
                    error = np.mean((scores - np.eye(7)[y[valid]]) ** 2)
                    candidates.append((accuracy - 0.08 * error, w))
        candidates.sort(key=lambda z: z[0], reverse=True)
        self.weights = np.mean([w for _, w in candidates[:15]], axis=0)
        self.extra = self._extra(seed).fit(tree, y)
        self.boost = self._boost(seed, best_iter).fit(tree, y)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        tree, groups = self._features(X)
        gpu = self._gpu(groups)
        scores = (self.weights[2] * self.extra.predict_proba(tree)
                  + self.weights[3] * self.boost.predict_proba(tree))
        for i in range(0, len(tree), 128):
            rows = self._take(gpu, slice(i, i + 128))
            for mode in range(2):
                if self.weights[mode] > 0:
                    k = self._kernel(rows, self.groups, mode)
                    # Fixed reduction dimension for singleton and batch calls.
                    p = torch.stack([
                        (k * self.alpha[mode][:, j]).sum(dim=1)
                        for j in range(7)
                    ], dim=1)
                    scores[i:i + 128] += self.weights[mode] * p.cpu().numpy()
        return scores.argmax(axis=1).astype(np.int64)
