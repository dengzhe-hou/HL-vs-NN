import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _TextNetwork(nn.Module):
    def __init__(self, n_features, n_classes, ratios, width=96):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, width, mode="sum", include_last_offset=True
        )
        self.wide = nn.Embedding(n_features, n_classes)
        self.register_buffer("ratios", torch.from_numpy(ratios.copy()))
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, 96)
        self.output = nn.Linear(96, n_classes)
        self.shortcut = nn.Linear(width, n_classes)
        self.dropout = nn.Dropout(0.35)

        nn.init.normal_(self.embedding.weight, std=0.025)
        nn.init.constant_(self.wide.weight, 0.12)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.shortcut.weight)
        nn.init.zeros_(self.shortcut.bias)

    def forward(self, indices, offsets, values):
        if self.training:
            values = nn.functional.dropout(values, p=0.10, training=True)

        wide = nn.functional.embedding_bag(
            indices,
            self.wide.weight * self.ratios,
            offsets,
            mode="sum",
            per_sample_weights=values,
            include_last_offset=True,
        )
        h = self.norm(
            self.embedding(indices, offsets, per_sample_weights=values)
        )
        residual = self.shortcut(self.dropout(h))
        h = self.dropout(nn.functional.gelu(h))
        h = self.dropout(nn.functional.gelu(self.hidden(h)))
        return wide + residual + self.output(h)


class _InferenceNetwork(nn.Module):
    def __init__(self, model):
        super().__init__()
        n_features, width = model.embedding.weight.shape
        n_classes = model.wide.weight.shape[1]
        self.embedding = nn.EmbeddingBag(
            n_features, width, mode="sum", include_last_offset=True
        )
        self.wide = nn.EmbeddingBag(
            n_features, n_classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, 96)
        self.output = nn.Linear(96, n_classes)
        self.shortcut = nn.Linear(width, n_classes)

        with torch.no_grad():
            self.embedding.weight.copy_(model.embedding.weight.detach().cpu())
            self.wide.weight.copy_(
                (model.wide.weight * model.ratios).detach().cpu()
            )
        self.norm.load_state_dict(model.norm.state_dict())
        self.hidden.load_state_dict(model.hidden.state_dict())
        self.output.load_state_dict(model.output.state_dict())
        self.shortcut.load_state_dict(model.shortcut.state_dict())
        self.eval()
        self.requires_grad_(False)

    def forward(self, indices, offsets, values):
        wide = self.wide(indices, offsets, per_sample_weights=values)
        h = self.norm(
            self.embedding(indices, offsets, per_sample_weights=values)
        )
        residual = self.shortcut(h)
        h = nn.functional.gelu(h)
        h = nn.functional.gelu(self.hidden(h))
        return wide + residual + self.output(h)


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _texts(X):
        return [
            str(text).replace("\\n", " ").replace("\\", " ")
            for text in X
        ]

    def _features(self, texts, fit=False):
        if fit:
            word = self.word_vectorizer.fit_transform(texts)
            char = self.char_vectorizer.fit_transform(texts)
        else:
            word = self.word_vectorizer.transform(texts)
            char = self.char_vectorizer.transform(texts)
        char.data *= np.float32(0.45)
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _batch(matrix, device):
        indices = torch.from_numpy(
            matrix.indices.astype(np.int64, copy=False)
        ).to(device)
        offsets = torch.from_numpy(
            matrix.indptr.astype(np.int64, copy=False)
        ).to(device)
        values = torch.from_numpy(matrix.data).to(device)
        return indices, offsets, values

    @staticmethod
    def _ratios(matrix, labels, n_classes):
        counts = np.empty((n_classes, matrix.shape[1]), dtype=np.float32)
        for label in range(n_classes):
            counts[label] = np.asarray(
                matrix[labels == label].sum(axis=0)
            ).ravel()
        total = counts.sum(axis=0)
        ratios = np.empty(
            (matrix.shape[1], n_classes), dtype=np.float32
        )
        for label in range(n_classes):
            positive = counts[label] + np.float32(0.75)
            negative = total - counts[label] + np.float32(0.75)
            positive /= positive.sum(dtype=np.float64)
            negative /= negative.sum(dtype=np.float64)
            ratio = np.log(positive) - np.log(negative)
            sign = np.where(ratio < 0, -1.0, 1.0)
            ratios[:, label] = (
                sign * np.clip(np.abs(ratio), 0.20, 4.0)
            ).astype(np.float32)
        return ratios

    @staticmethod
    def _optimizer(model, multiplier=1.0):
        deep = (
            list(model.norm.parameters())
            + list(model.hidden.parameters())
            + list(model.output.parameters())
            + list(model.shortcut.parameters())
        )
        rates = [0.0025, 0.008, 0.0020]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.embedding.parameters(),
                    "lr": rates[0] * multiplier,
                    "weight_decay": 0.025,
                },
                {
                    "params": model.wide.parameters(),
                    "lr": rates[1] * multiplier,
                    "weight_decay": 0.025,
                },
                {
                    "params": deep,
                    "lr": rates[2] * multiplier,
                    "weight_decay": 0.01,
                },
            ],
            foreach=False,
        )
        return optimizer, rates

    @torch.inference_mode()
    def _validate(self, model, matrix, labels, device):
        model.eval()
        correct = 0
        loss_sum = 0.0
        for start in range(0, len(labels), 512):
            stop = min(start + 512, len(labels))
            logits = model(*self._batch(matrix[start:stop], device))
            target = torch.as_tensor(
                labels[start:stop], dtype=torch.long, device=device
            )
            correct += int((logits.argmax(1) == target).sum().item())
            loss_sum += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct, loss_sum / len(labels)

    def _epoch(
        self, model, optimizer, matrix, labels, rng, device, deadline
    ):
        model.train()
        order = rng.permutation(len(labels))
        complete = True
        for start in range(0, len(labels), 512):
            if time.monotonic() + max(8.0, self.step_seconds * 2) >= deadline:
                complete = False
                break
            step_started = time.monotonic()
            selected = order[start:start + 512]
            target = torch.as_tensor(
                labels[selected], dtype=torch.long, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(*self._batch(matrix[selected], device))
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.015
            )
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            duration = time.monotonic() - step_started
            self.step_seconds = (
                duration if self.step_seconds == 0
                else 0.9 * self.step_seconds + 0.1 * duration
            )
        return complete

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.models = []
        self.step_seconds = 0.0

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(device).total_memory
            permitted = min(36 * 1024**3, total - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                permitted / total, device
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        labels = np.asarray(y_train, dtype=np.int64)
        n_classes = int(labels.max()) + 1
        texts = self._texts(X_train)

        train_ids, valid_ids = train_test_split(
            np.arange(len(labels)),
            test_size=0.05,
            stratify=labels,
            random_state=int(seed),
        )
        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=360000,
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
            max_features=90000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

        train_matrix = self._features(
            [texts[i] for i in train_ids], fit=True
        )
        valid_matrix = self._features([texts[i] for i in valid_ids])
        train_labels = labels[train_ids]
        valid_labels = labels[valid_ids]
        del texts

        ratios = self._ratios(train_matrix, train_labels, n_classes)
        full_matrix = None
        full_labels = np.concatenate((train_labels, valid_labels))
        epoch_seconds = 0.0

        for member in range(2):
            remaining = deadline - time.monotonic()
            if member and remaining < max(90.0, 4.0 * epoch_seconds):
                break

            member_seed = int(seed) + 104729 * member
            torch.manual_seed(member_seed)
            rng = np.random.RandomState(member_seed)
            model = _TextNetwork(
                train_matrix.shape[1], n_classes, ratios, width=96
            ).to(device)
            optimizer, rates = self._optimizer(model)

            member_deadline = (
                time.monotonic() + remaining * 0.51
                if member == 0 else deadline
            )
            best_state = None
            best_correct = -1
            best_loss = float("inf")
            stale = 0

            for epoch in range(22):
                reserve = max(30.0, 2.4 * epoch_seconds)
                if (
                    epoch > 0
                    and time.monotonic() + epoch_seconds + reserve
                    >= member_deadline
                ):
                    break

                epoch_started = time.monotonic()
                decay = 0.84 ** epoch
                for group, rate in zip(optimizer.param_groups, rates):
                    group["lr"] = rate * decay

                completed = self._epoch(
                    model,
                    optimizer,
                    train_matrix,
                    train_labels,
                    rng,
                    device,
                    member_deadline - reserve,
                )
                if not completed:
                    break

                correct, validation_loss = self._validate(
                    model, valid_matrix, valid_labels, device
                )
                epoch_seconds = time.monotonic() - epoch_started
                if (
                    correct > best_correct
                    or (
                        correct == best_correct
                        and validation_loss < best_loss
                    )
                ):
                    best_correct = correct
                    best_loss = validation_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1

                if stale >= 5 and epoch >= 7:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)
            del best_state, optimizer

            estimated_epoch = max(
                epoch_seconds,
                self.step_seconds * math.ceil(len(labels) / 512),
            )
            if time.monotonic() + estimated_epoch + 15 < member_deadline:
                if full_matrix is None:
                    full_matrix = sp.vstack(
                        (train_matrix, valid_matrix), format="csr"
                    )
                optimizer, rates = self._optimizer(model, multiplier=0.08)
                for tune_epoch in range(2):
                    if (
                        time.monotonic() + estimated_epoch + 15
                        >= member_deadline
                    ):
                        break
                    completed = self._epoch(
                        model,
                        optimizer,
                        full_matrix,
                        full_labels,
                        rng,
                        device,
                        member_deadline - 10.0,
                    )
                    if not completed:
                        break
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.5
                del optimizer

            model.eval()
            model.zero_grad(set_to_none=True)
            self.models.append(_InferenceNetwork(model))
            del model

        return self

    @torch.inference_mode()
    def predict(self, X):
        torch.set_num_threads(1)
        if not self.models:
            raise RuntimeError("Call fit before predict.")

        predictions = np.empty(len(X), dtype=np.int64)
        offsets = torch.zeros(2, dtype=torch.long)

        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            matrix = self._features(self._texts(X[start:stop]))
            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                indices = torch.from_numpy(
                    matrix.indices[left:right].astype(np.int64, copy=False)
                )
                values = torch.from_numpy(matrix.data[left:right])
                offsets[1] = right - left
                probabilities = None
                for model in self.models:
                    logits = model(indices, offsets, values)
                    current = torch.softmax(logits, dim=1)
                    probabilities = (
                        current if probabilities is None
                        else probabilities + current
                    )
                predictions[start + row] = int(
                    probabilities.argmax(dim=1).item()
                )
        return predictions
