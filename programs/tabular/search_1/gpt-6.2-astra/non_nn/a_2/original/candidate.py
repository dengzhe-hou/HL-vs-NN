import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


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
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)
        tree = np.column_stack((
            x, north, east, np.cos(azimuth), np.sin(azimuth),
            elevation - vertical, np.hypot(water, vertical),
            vertical / (water + 30.0), (water + road + fire) / 3.0,
            np.minimum(np.minimum(road, fire), water),
            road - fire, road + fire, road - water, fire - water,
            x[:, 6] - x[:, 8], x[:, 7] - x[:, 6], soil,
            road + water, fire + water, elevation + vertical,
            np.minimum(road, fire)
        )).astype(np.float32)
        loc = np.column_stack((
            elevation / 105.0, water / 165.0, vertical / 62.0,
            road / 450.0, fire / 450.0
        ))
        terrain = np.column_stack((
            north / 0.23, east / 0.23, slope / 17.0,
            x[:, 6] / 95.0, x[:, 7] / 95.0, x[:, 8] / 110.0
        ))
        groups = tuple(
            torch.as_tensor(np.ascontiguousarray(v), device="cuda")
            for v in (loc, terrain, wild, soil)
        )
        return tree, groups

    @staticmethod
    def _slice(groups, index):
        return tuple(v[index] for v in groups)

    @staticmethod
    def _distance(a, b):
        return torch.cdist(
            a, b, compute_mode="donot_use_mm_for_euclid_dist"
        ).square_()

    def _stationary(self, rows, mode):
        loc, terrain, wild, soil = self.groups
        dl = self._distance(rows[0], loc)
        dt = self._distance(rows[1], terrain)
        same_w = (rows[2][:, None] == wild).double()
        same_s = (rows[3][:, None] == soil).double()
        if mode == 0:
            d2 = dl + 0.16 * dt
            return ((0.14 + 0.86 * same_w) * (0.61 + 0.39 * same_s)
                    * (0.65 * torch.exp(-0.78 * d2.sqrt())
                       + 0.35 * torch.exp(-0.31 * d2)))
        d2 = 0.45 * dl + 0.68 * dt
        return ((0.30 + 0.70 * same_w) * (0.38 + 0.62 * same_s)
                * (0.55 * torch.exp(-0.49 * d2.sqrt())
                   + 0.45 / (1.0 + 0.42 * d2)))

    def _fit_local_geometry(self):
        loc, terrain, wild, soil = self.groups
        self.metric_scale = loc.new_tensor([1.25, 0.70, 0.60, 1.85, 1.85])
        self.centers = (loc - loc.mean(0)) * self.metric_scale
        self.origin = loc.mean(0)
        geometry = [[], []]
        for start in range(0, len(loc), 128):
            sl = slice(start, start + 128)
            distance = self._distance(self.centers[sl], self.centers)
            distance += 0.09 * self._distance(terrain[sl], terrain)
            distance += 1.e6 * (wild[sl, None] != wild)
            distance += 0.35 * (soil[sl, None] != soil)
            ids = distance.topk(min(100, len(loc)), largest=False).indices
            for index, count in enumerate((28, 100)):
                neighbors = self.centers[ids[:, :count]]
                delta = neighbors - neighbors.mean(dim=1, keepdim=True)
                covariance = delta.transpose(1, 2) @ delta / neighbors.shape[1]
                diagonal = covariance.diagonal(dim1=1, dim2=2)
                scale = diagonal.mean(dim=1, keepdim=True)
                covariance *= 0.84
                diagonal.add_(0.16 * scale + 0.016)
                geometry[index].append(torch.linalg.inv(covariance))
        self.precisions = [torch.cat(v).contiguous() for v in geometry]

    def _landmarks(self, rows, index):
        loc, terrain, wild, soil = rows
        positions = (loc - self.origin) * self.metric_scale
        delta = positions[:, None, :] - self.centers
        precision = self.precisions[index]
        # Apply each training site's local metric to all query offsets.
        offsets = delta.transpose(0, 1)
        rotated = torch.bmm(offsets.contiguous(), precision)
        d2 = (rotated * offsets).sum(dim=2).T.contiguous().clamp_min_(0)
        dt = self._distance(terrain, self.groups[1])
        d2 += (0.95 if index == 0 else 1.5) * dt
        affinity = (1.0 + d2 / (3.0 if index == 0 else 2.0)).pow_(-2.5)
        affinity *= 0.018 + 0.982 * (wild[:, None] == self.groups[2]).double()
        affinity *= 0.44 + 0.56 * (soil[:, None] == self.groups[3]).double()
        return affinity / affinity.square().sum(dim=1, keepdim=True).sqrt()

    def _design(self, mode):
        n = len(self.groups[0])
        matrix = self.groups[0].new_empty((n, n))
        for start in range(0, n, 128):
            sl = slice(start, start + 128)
            rows = self._slice(self.groups, sl)
            if mode < 2:
                matrix[sl] = self._stationary(rows, mode)
            else:
                matrix[sl] = self._landmarks(rows, mode - 2)
        return matrix

    @staticmethod
    def _solve(gram, target):
        factor = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(target, factor)

    def _kernel_fit(self, y, train, valid):
        target = torch.as_tensor(np.eye(7)[y], device="cuda")
        tr = torch.as_tensor(train, device="cuda")
        va = torch.as_tensor(valid, device="cuda")
        self.coefficients = []
        predictions = []
        for mode, ridge in enumerate((0.035, 0.055, 0.085, 0.10)):
            design = self._design(mode)
            if mode < 2:
                gram = design
            else:
                gram = design @ design.T
            gram.diagonal().add_(ridge)
            alpha = self._solve(gram[tr[:, None], tr], target[tr])
            predictions.append((gram[va[:, None], tr] @ alpha).cpu().numpy())
            alpha = self._solve(gram, target)
            self.coefficients.append(
                (design.T @ alpha if mode >= 2 else alpha).T.contiguous()
            )
            del gram, design, alpha
        return predictions

    @staticmethod
    def _extra(seed):
        return ExtraTreesClassifier(
            n_estimators=400, max_features=0.85, min_samples_leaf=1,
            n_jobs=1, random_state=seed
        )

    @staticmethod
    def _boost(seed, iterations):
        return HistGradientBoostingClassifier(
            max_iter=iterations, learning_rate=0.075, max_leaf_nodes=31,
            min_samples_leaf=12, l2_regularization=1.5,
            early_stopping=False, random_state=seed
        )

    @staticmethod
    def _blend(predictions, labels, seed):
        scores = np.stack(predictions)
        target = np.eye(7)[labels]
        rng = np.random.default_rng(seed)
        count = len(scores)
        candidates = np.concatenate((
            np.eye(count),
            np.full((1, count), 1.0 / count),
            rng.dirichlet(np.full(count, 0.65), size=1800),
            rng.dirichlet(np.full(count, 1.8), size=1200)
        ))
        quality = []
        for weights in candidates:
            p = np.einsum("m,mnc->nc", weights, scores, optimize=False)
            correct = p[np.arange(len(labels)), labels]
            other = np.max(p - 10.0 * target, axis=1)
            margin = correct - other
            soft_accuracy = np.mean(1.0 / (1.0 + np.exp(-18.0 * margin)))
            quality.append(
                0.50 * np.mean(margin > 0.0) + 0.50 * soft_accuracy
                - 0.10 * np.mean((p - target) ** 2)
            )
        best = np.argsort(quality)[-45:]
        return candidates[best].mean(axis=0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        tree, self.groups = self._features(X_train)
        train, valid = train_test_split(
            np.arange(len(y)), test_size=0.16, stratify=y, random_state=seed
        )
        self._fit_local_geometry()
        preds = self._kernel_fit(y, train, valid)
        with _get_threadpool_controller().limit(limits=1):
            extra = self._extra(seed).fit(tree[train], y[train])
            preds.append(extra.predict_proba(tree[valid]))
            del extra
            boost = self._boost(seed, 550).fit(tree[train], y[train])
            best_loss = np.inf
            for step, prob in enumerate(boost.staged_predict_proba(tree[valid]), 1):
                if step >= 100 and step % 25 == 0:
                    loss = -np.log(np.maximum(
                        prob[np.arange(len(valid)), y[valid]], 1.e-15
                    )).mean()
                    if loss < best_loss:
                        best_loss = loss
                        best_iter = step
                        best_prob = prob.copy()
            del boost
            preds.append(best_prob)
            self.weights = self._blend(preds, y[valid], seed)
            self.extra = self._extra(seed).fit(tree, y)
            self.boost = self._boost(seed, best_iter).fit(tree, y)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        tree, groups = self._features(X)
        with _get_threadpool_controller().limit(limits=1):
            scores = self.weights[4] * self.extra.predict_proba(tree)
            scores += self.weights[5] * self.boost.predict_proba(tree)
        for start in range(0, len(tree), 96):
            sl = slice(start, start + 96)
            rows = self._slice(groups, sl)
            result = rows[0].new_zeros((len(rows[0]), 7))
            for mode, coef in enumerate(self.coefficients):
                if mode < 2:
                    design = self._stationary(rows, mode)
                else:
                    design = self._landmarks(rows, mode - 2)
                for label in range(7):
                    result[:, label] += (
                        design * coef[label]
                    ).sum(dim=1) * self.weights[mode]
            scores[sl] += result.cpu().numpy()
        return scores.argmax(axis=1).astype(np.int64)
