import time
import collections
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=24, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self.cache = collections.OrderedDict()

    @torch.inference_mode()
    def _patches(self, images, size):
        x = images.unfold(1, size, 2).unfold(2, size, 2)
        b, h, w = x.shape[:3]
        x = x.contiguous().reshape(b, h * w, -1)
        mean = x.mean(dim=-1, keepdim=True)
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + 0.01), h, w

    @torch.inference_mode()
    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().mul_(1.0 / 255.0)

    @torch.inference_mode()
    def _fit_dictionary(self, X, size, rng):
        count = min(len(X), 2304)
        indices = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 96):
            images = self._images(X[indices[start:start + 96]])
            local, _, _ = self._patches(images, size)
            take = min(72, local.shape[1])
            positions = torch.as_tensor(
                rng.integers(0, local.shape[1], size=(len(images), take)),
                device=self.device,
            )
            selected = local.gather(
                1, positions[:, :, None].expand(-1, -1, local.shape[-1])
            )
            samples.append(selected.reshape(-1, local.shape[-1]))
        raw = torch.cat(samples)
        del samples

        mean = raw.mean(0)
        centered = raw - mean
        covariance = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dims = min(self.dims, raw.shape[1], len(raw) - 1)
        eigenvalues = eigenvalues[-dims:].flip(0)
        eigenvectors = eigenvectors[:, -dims:].flip(1)
        projection = eigenvectors / torch.sqrt(eigenvalues + 0.05)[None, :]
        data = (centered @ projection).contiguous()
        del raw, centered, covariance

        k = min(self.components, len(data))
        centers = torch.empty((k, dims), device=self.device)
        first = int(rng.integers(len(data)))
        centers[0] = data[first]
        distances = ((data - centers[0]) ** 2).sum(1)
        for j in range(1, k):
            probability = distances.clamp_min(1e-8)
            index = torch.multinomial(
                probability, 1, generator=self.generator
            ).item()
            centers[j] = data[index]
            distances = torch.minimum(distances, ((data - centers[j]) ** 2).sum(1))

        data_squared = data.square()
        squared_norm = data_squared.sum(1, keepdim=True)
        for _ in range(22):
            distances = (
                squared_norm
                + centers.square().sum(1)[None, :]
                - 2 * data @ centers.T
            )
            assignment = distances.argmin(1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, data)
            centers = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                centers,
            )

        variances = data.var(0, unbiased=False)[None, :].expand(k, -1).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(30):
            inverse = variances.reciprocal()
            linear = centers * inverse
            offset = (
                weights.clamp_min(1e-8).log()
                - 0.5 * variances.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            probabilities = torch.softmax(
                data @ linear.T - 0.5 * data_squared @ inverse.T + offset,
                dim=1,
            )
            counts = probabilities.sum(0).clamp_min(1e-5)
            next_centers = probabilities.T @ data / counts[:, None]
            next_variances = (
                probabilities.T @ data_squared / counts[:, None]
                - next_centers.square()
            ).clamp_min(0.025)
            active = counts > 8
            centers = torch.where(active[:, None], next_centers, centers)
            variances = torch.where(active[:, None], next_variances, variances)
            weights = counts.clamp_min(8)
            weights /= weights.sum()

        inverse = variances.reciprocal()
        return {
            "size": size,
            "mean": mean,
            "projection": projection,
            "centers": centers,
            "inverse": inverse,
            "std_inverse": torch.rsqrt(variances),
            "weight_inverse": torch.rsqrt(weights),
            "linear": (centers * inverse).T.contiguous(),
            "quadratic": (-0.5 * inverse).T.contiguous(),
            "offset": (
                weights.log()
                - 0.5 * variances.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            ),
            "regions": {},
        }

    @torch.inference_mode()
    def _fisher(self, images, model):
        patches, h, w = self._patches(images, model["size"])
        z = (patches - model["mean"]) @ model["projection"]
        squared = z.square()
        probabilities = torch.softmax(
            z @ model["linear"] + squared @ model["quadratic"] + model["offset"],
            dim=-1,
        )

        key = (h, w)
        if key not in model["regions"]:
            rows = torch.arange(h, device=self.device)[:, None].expand(h, w)
            columns = torch.arange(w, device=self.device)[None, :].expand(h, w)
            model["regions"][key] = [
                torch.arange(h * w, device=self.device),
                torch.where(((rows < h / 2) & (columns < w / 2)).reshape(-1))[0],
                torch.where(((rows < h / 2) & (columns >= w / 2)).reshape(-1))[0],
                torch.where(((rows >= h / 2) & (columns < w / 2)).reshape(-1))[0],
                torch.where(((rows >= h / 2) & (columns >= w / 2)).reshape(-1))[0],
            ]

        features = []
        centers = model["centers"][None]
        for positions in model["regions"][key]:
            q = probabilities.index_select(1, positions).transpose(1, 2)
            mass = q.sum(2, keepdim=True)
            first_moment = q @ z.index_select(1, positions)
            second_moment = q @ squared.index_select(1, positions)
            first = (
                (first_moment - mass * centers)
                * model["std_inverse"][None]
                * model["weight_inverse"][None, :, None]
            )
            second = (
                (
                    second_moment
                    - 2 * centers * first_moment
                    + centers.square() * mass
                )
                * model["inverse"][None]
                - mass
            ) * (model["weight_inverse"][None, :, None] / np.sqrt(2.0))
            feature = torch.cat((first, second), dim=2).flatten(1)
            feature /= max(len(positions), 1)
            feature = feature.sign() * feature.abs().sqrt()
            feature /= feature.norm(dim=1, keepdim=True).clamp_min(1e-10)
            features.append(feature)
        feature = torch.cat(features, dim=1)
        return feature / feature.norm(dim=1, keepdim=True).clamp_min(1e-10)

    @torch.inference_mode()
    def _encode(self, images):
        parts = [self._fisher(images, model) for model in self.models]
        cells = images.reshape(-1, 4, 8, 4, 8, 3)
        means = cells.mean(dim=(2, 4)).flatten(1)
        deviations = cells.var(dim=(2, 4), unbiased=False).sqrt().flatten(1)
        color = torch.cat((means - 0.5, deviations), dim=1)
        color /= color.norm(dim=1, keepdim=True).clamp_min(1e-10)
        parts.append(color * 0.35)
        result = torch.cat(parts, dim=1)
        return result / result.norm(dim=1, keepdim=True).clamp_min(1e-10)

    @torch.inference_mode()
    def _accumulate(self, features, labels, indices, gram, rhs, sums, counts):
        for start in range(0, len(indices), 384):
            index = indices[start:start + 384]
            f = torch.as_tensor(
                np.ascontiguousarray(features[index].reshape(-1, features.shape[-1])),
                device=self.device,
            ).float()
            y = torch.as_tensor(
                np.repeat(labels[index], 2), device=self.device, dtype=torch.long
            )
            target = torch.zeros(
                (len(y), len(self.classes)), device=self.device
            )
            target.scatter_(1, y[:, None], 1.0)
            gram.addmm_(f.T, f, alpha=0.5)
            rhs.addmm_(f.T, target, alpha=0.5)
            sums.add_(f.sum(0), alpha=0.5)
            counts.add_(target.sum(0), alpha=0.5)

    @torch.inference_mode()
    def _solve(self, gram, rhs, sums, counts, regularization):
        n = counts.sum()
        average = sums / n
        prior = counts / n
        centered = gram - sums[:, None] * average[None, :]
        centered.diagonal().add_(float(regularization))
        centered_rhs = rhs - sums[:, None] * prior[None, :]
        factor = torch.linalg.cholesky(centered)
        weights = torch.cholesky_solve(centered_rhs, factor)
        bias = prior - average @ weights
        return weights, bias

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cuda.matmul.allow_tf32 = True
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, labels = np.unique(np.asarray(y_train), return_inverse=True)
        labels = labels.astype(np.int64)
        self.cache.clear()

        if len(self.classes) == 1:
            self.constant = int(self.classes[0])
            return self
        self.constant = None

        self.models = [
            self._fit_dictionary(X_train, size, rng) for size in (6, 8)
        ]

        n = len(X_train)
        features = None
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            images = self._images(X_train[start:stop])
            original = self._encode(images)
            flipped = self._encode(images.flip(2))
            pair = torch.stack((original, flipped), dim=1)
            if features is None:
                features = np.empty(
                    (n, 2, pair.shape[-1]), dtype=np.float16
                )
            features[start:stop] = pair.cpu().numpy()
        del original, flipped, pair, images

        validation_parts = []
        training_parts = []
        for label in range(len(self.classes)):
            indices = np.where(labels == label)[0]
            rng.shuffle(indices)
            held_out = min(max(1, int(len(indices) * 0.1)), len(indices) - 1)
            validation_parts.append(indices[:held_out])
            training_parts.append(indices[held_out:])
        validation = np.concatenate(validation_parts)
        training = np.concatenate(training_parts)
        rng.shuffle(training)

        dimension = features.shape[-1]
        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        sums = torch.zeros(dimension, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)
        self._accumulate(
            features, labels, training, gram, rhs, sums, counts
        )

        candidates = [float(self.ridge)] if self.ridge is not None else [3.0, 0.3, 30.0]
        best_accuracy = -1
        best_regularization = candidates[0]
        for regularization in candidates:
            weights, bias = self._solve(
                gram, rhs, sums, counts, regularization
            )
            correct = 0
            for start in range(0, len(validation), 256):
                index = validation[start:start + 256]
                f = torch.as_tensor(
                    features[index].astype(np.float32).mean(axis=1),
                    device=self.device,
                )
                predictions = (f @ weights + bias).argmax(1).cpu().numpy()
                correct += int(np.sum(predictions == labels[index]))
            if correct > best_accuracy:
                best_accuracy = correct
                best_regularization = regularization
            del weights, bias
            if time.monotonic() - self.started > 3300:
                break

        self._accumulate(
            features, labels, validation, gram, rhs, sums, counts
        )
        self.weights, self.bias = self._solve(
            gram, rhs, sums, counts, best_regularization
        )
        self.selected_ridge = best_regularization
        self.validation_accuracy = (
            best_accuracy / len(validation) if len(validation) else np.nan
        )
        del features, gram, rhs, sums, counts
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.fit_seconds = time.monotonic() - self.started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant is not None:
            return np.full(len(X), self.constant, dtype=self.classes.dtype)

        if len(X) == 1:
            key = np.ascontiguousarray(X[0]).tobytes()
            if key in self.cache:
                value = self.cache.pop(key)
                self.cache[key] = value
                return np.asarray([value], dtype=self.classes.dtype)

        output = []
        for start in range(0, len(X), 64):
            images = self._images(X[start:start + 64])
            doubled = torch.cat((images, images.flip(2)), dim=0)
            features = self._encode(doubled)
            scores = features @ self.weights
            count = len(images)
            scores = (scores[:count] + scores[count:]) * 0.5 + self.bias
            output.append(scores.argmax(1).cpu().numpy())
        result = self.classes[np.concatenate(output)]

        if len(X) == 1:
            self.cache[key] = result[0]
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
        return result
