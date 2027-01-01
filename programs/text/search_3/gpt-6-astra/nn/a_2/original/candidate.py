import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _TextNetwork(nn.Module):
    def __init__(self, n_features, n_classes, ratios, width=128):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, width, mode="sum", include_last_offset=True
        )
        self.wide = nn.EmbeddingBag(
            n_features, n_classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, 96)
        self.output = nn.Linear(96, n_classes)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(0.4)

        nn.init.normal_(self.embedding.weight, std=0.025)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

        with torch.no_grad():
            r = torch.from_numpy(ratios)
            self.wide.weight.copy_(0.18 * r)
            self.embedding.weight[:, :n_classes].add_(0.025 * r)

    def forward(self, indices, offsets, values):
        if self.training:
            values = nn.functional.dropout(values, p=0.15, training=True)

        linear = self.wide(indices, offsets, per_sample_weights=values)
        hidden = self.embedding(indices, offsets, per_sample_weights=values)
        hidden = self.dropout(nn.functional.gelu(self.norm(hidden)))
        hidden = self.dropout(nn.functional.gelu(self.hidden(hidden)))
        return linear + self.output(hidden) + self.bias


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None

    @staticmethod
    def _texts(X):
        return [
            str(text).replace("\\n", " ").replace("\\", " ")
            .replace("&quot;", '"').replace("&amp;", "&")
            for text in X
        ]

    def _features(self, texts, fit=False):
        if fit:
            word = self.word_vectorizer.fit_transform(texts)
            char = self.char_vectorizer.fit_transform(texts)
        else:
            word = self.word_vectorizer.transform(texts)
            char = self.char_vectorizer.transform(texts)

        char.data *= np.float32(0.55)
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _batch(matrix, device):
        return (
            torch.from_numpy(
                matrix.indices.astype(np.int64, copy=False)
            ).to(device),
            torch.from_numpy(
                matrix.indptr.astype(np.int64, copy=False)
            ).to(device),
            torch.from_numpy(matrix.data).to(device),
        )

    @staticmethod
    def _ratios(matrix, labels, n_classes):
        counts = np.empty((n_classes, matrix.shape[1]), dtype=np.float32)
        for label in range(n_classes):
            counts[label] = np.asarray(
                matrix[labels == label].sum(axis=0)
            ).ravel()

        total = counts.sum(axis=0)
        ratios = np.empty((matrix.shape[1], n_classes), dtype=np.float32)
        for label in range(n_classes):
            positive = counts[label] + np.float32(1.0)
            negative = total - counts[label] + np.float32(1.0)
            positive /= positive.sum(dtype=np.float64)
            negative /= negative.sum(dtype=np.float64)
            ratios[:, label] = np.clip(
                np.log(positive) - np.log(negative), -4.0, 4.0
            )
        return ratios

    @staticmethod
    def _optimizer(model, device, scale=1.0):
        groups = [
            {
                "params": list(model.embedding.parameters()),
                "lr": 0.0025 * scale,
                "weight_decay": 0.035,
            },
            {
                "params": list(model.wide.parameters()),
                "lr": 0.016 * scale,
                "weight_decay": 0.02,
            },
            {
                "params": (
                    list(model.norm.parameters())
                    + list(model.hidden.parameters())
                    + list(model.output.parameters())
                    + [model.bias]
                ),
                "lr": 0.0025 * scale,
                "weight_decay": 0.015,
            },
        ]
        return torch.optim.AdamW(
            groups, fused=(device.type == "cuda")
        )

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    @torch.inference_mode()
    def _logits(model, matrix, device):
        model.eval()
        outputs = []
        for start in range(0, matrix.shape[0], 512):
            batch = matrix[start:start + 512]
            outputs.append(
                model(*Classifier._batch(batch, device)).cpu().numpy()
            )
        return np.concatenate(outputs, axis=0)

    @staticmethod
    def _score(logits, labels):
        shifted = logits.astype(np.float64)
        shifted -= shifted.max(axis=1, keepdims=True)
        loss = (
            np.log(np.exp(shifted).sum(axis=1))
            - shifted[np.arange(len(labels)), labels]
        ).mean()
        accuracy = np.mean(logits.argmax(axis=1) == labels)
        return float(accuracy), float(loss)

    def _train_model(
        self,
        matrix,
        labels,
        valid_matrix,
        valid_labels,
        ratios,
        n_classes,
        device,
        seed,
        deadline,
    ):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        rng = np.random.RandomState(seed)

        model = _TextNetwork(
            matrix.shape[1], n_classes, ratios
        ).to(device)
        optimizer = self._optimizer(model, device)
        base_rates = [group["lr"] for group in optimizer.param_groups]

        batch_size = 512
        best_state = None
        best_logits = None
        best_score = (-1.0, float("inf"))
        stale = 0
        epoch_seconds = 0.0
        step_seconds = 0.0
        completed_epochs = 0

        for epoch in range(25):
            if (
                epoch > 0
                and time.monotonic() + 1.15 * epoch_seconds + 8.0
                >= deadline
            ):
                break

            epoch_start = time.monotonic()
            for group, rate in zip(optimizer.param_groups, base_rates):
                group["lr"] = rate * (0.86 ** epoch)

            model.train()
            order = rng.permutation(len(labels))
            completed = True

            for start in range(0, len(order), batch_size):
                if (
                    time.monotonic() + max(8.0, 3.0 * step_seconds)
                    >= deadline
                ):
                    completed = False
                    break

                step_start = time.monotonic()
                ids = order[start:start + batch_size]
                target = torch.as_tensor(
                    labels[ids], dtype=torch.long, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(*self._batch(matrix[ids], device))
                loss = nn.functional.cross_entropy(
                    logits, target, label_smoothing=0.015
                )
                loss.backward()
                optimizer.step()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)

                elapsed = time.monotonic() - step_start
                step_seconds = (
                    elapsed if step_seconds == 0.0
                    else 0.9 * step_seconds + 0.1 * elapsed
                )

            if not completed:
                break

            completed_epochs += 1
            valid_logits = self._logits(model, valid_matrix, device)
            score = self._score(valid_logits, valid_labels)
            epoch_seconds = time.monotonic() - epoch_start

            if (
                score[0] > best_score[0]
                or (score[0] == best_score[0] and score[1] < best_score[1])
            ):
                best_score = score
                best_state = self._snapshot(model)
                best_logits = valid_logits
                stale = 0
            else:
                stale += 1

            if stale >= 5 and epoch >= 7:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        else:
            best_logits = self._logits(model, valid_matrix, device)

        del optimizer, best_state
        model.zero_grad(set_to_none=True)
        model.eval()
        model.to("cpu")

        estimate = max(
            epoch_seconds,
            step_seconds * math.ceil(len(labels) / batch_size),
            1.0,
        )
        return model, best_logits, estimate, completed_epochs

    def _finish_model(
        self, model, matrix, labels, device, seed, deadline, estimated_epoch
    ):
        if time.monotonic() + 1.2 * estimated_epoch + 10.0 >= deadline:
            return

        model.to(device)
        optimizer = self._optimizer(model, device, scale=0.045)
        rng = np.random.RandomState(seed)
        torch.manual_seed(seed)

        for epoch in range(2):
            if time.monotonic() + 1.15 * estimated_epoch + 8.0 >= deadline:
                break

            epoch_start = time.monotonic()
            model.train()
            order = rng.permutation(len(labels))

            for start in range(0, len(order), 512):
                if time.monotonic() + 8.0 >= deadline:
                    break

                ids = order[start:start + 512]
                optimizer.zero_grad(set_to_none=True)
                target = torch.as_tensor(
                    labels[ids], dtype=torch.long, device=device
                )
                logits = model(*self._batch(matrix[ids], device))
                loss = nn.functional.cross_entropy(
                    logits, target, label_smoothing=0.015
                )
                loss.backward()
                optimizer.step()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)

            estimated_epoch = time.monotonic() - epoch_start
            for group in optimizer.param_groups:
                group["lr"] *= 0.5

        del optimizer
        model.zero_grad(set_to_none=True)
        model.eval()
        model.to("cpu")

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4060.0
        seed = int(seed)

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.models = []
        self.weights = None

        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total = torch.cuda.get_device_properties(device).total_memory
            permitted = min(36 * 1024**3, total - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                permitted / total, device
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        labels = np.asarray(y_train, dtype=np.int64)
        texts = self._texts(X_train)
        n_classes = int(labels.max()) + 1

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=320000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_features=100000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

        train_ids, valid_ids = train_test_split(
            np.arange(len(labels)),
            test_size=0.05,
            random_state=seed,
            stratify=labels,
        )

        train_matrix = self._features(
            [texts[i] for i in train_ids], fit=True
        )
        valid_matrix = self._features([texts[i] for i in valid_ids])
        train_labels = labels[train_ids]
        valid_labels = labels[valid_ids]
        del texts

        ratios = self._ratios(train_matrix, train_labels, n_classes)
        validation_logits = []
        estimates = []

        remaining = max(0.0, deadline - time.monotonic())
        first_deadline = time.monotonic() + 0.43 * remaining

        model, logits, estimate, epochs = self._train_model(
            train_matrix,
            train_labels,
            valid_matrix,
            valid_labels,
            ratios,
            n_classes,
            device,
            seed,
            first_deadline,
        )
        self.models.append(model)
        validation_logits.append(logits)
        estimates.append(estimate)

        remaining = deadline - time.monotonic()
        reserve = max(60.0, 4.8 * estimate)
        if remaining > reserve + max(90.0, 3.0 * estimate):
            model, logits, estimate, epochs = self._train_model(
                train_matrix,
                train_labels,
                valid_matrix,
                valid_labels,
                ratios,
                n_classes,
                device,
                seed + 104729,
                deadline - reserve,
            )
            self.models.append(model)
            validation_logits.append(logits)
            estimates.append(estimate)

        del ratios

        if len(self.models) == 2:
            best_weight = 0.5
            best_score = (-1.0, float("inf"))
            for weight in (0.5, 0.35, 0.65):
                combined = (
                    weight * validation_logits[0]
                    + (1.0 - weight) * validation_logits[1]
                )
                score = self._score(combined, valid_labels)
                if (
                    score[0] > best_score[0]
                    or (
                        score[0] == best_score[0]
                        and score[1] < best_score[1]
                    )
                ):
                    best_score = score
                    best_weight = weight
            self.weights = np.asarray(
                [best_weight, 1.0 - best_weight], dtype=np.float32
            )
        else:
            self.weights = np.ones(1, dtype=np.float32)

        del validation_logits

        if time.monotonic() + 1.3 * min(estimates) + 15.0 < deadline:
            full_matrix = sp.vstack(
                (train_matrix, valid_matrix), format="csr"
            )
            full_labels = np.concatenate((train_labels, valid_labels))
            del train_matrix, valid_matrix

            for index, model in enumerate(self.models):
                remaining_models = len(self.models) - index
                now = time.monotonic()
                local_deadline = now + (deadline - now) / remaining_models
                self._finish_model(
                    model,
                    full_matrix,
                    full_labels,
                    device,
                    seed + 31337 + index,
                    local_deadline,
                    estimates[index] * len(full_labels) / len(train_labels),
                )

            del full_matrix

        for model in self.models:
            model.eval()
            model.zero_grad(set_to_none=True)
            model.to("cpu")

        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")

        torch.set_num_threads(1)
        predictions = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            matrix = self._features(self._texts(X[start:stop]))
            indices = matrix.indices.astype(np.int64, copy=False)

            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                row_indices = torch.from_numpy(indices[left:right])
                row_values = torch.from_numpy(matrix.data[left:right])
                offsets = torch.tensor([0, right - left], dtype=torch.long)

                combined = None
                for weight, model in zip(self.weights, self.models):
                    logits = model(row_indices, offsets, row_values)
                    weighted = logits * float(weight)
                    combined = (
                        weighted if combined is None else combined + weighted
                    )

                predictions[start + row] = int(combined.argmax(dim=1).item())

        return predictions
