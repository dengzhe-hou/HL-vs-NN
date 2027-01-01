import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, n_features, width=128):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features,
            width + 4,
            mode="sum",
            sparse=True,
            include_last_offset=True,
        )
        nn.init.normal_(self.embedding.weight, std=0.015)
        with torch.no_grad():
            self.embedding.weight[:, :4].zero_()

        self.dropout = nn.Dropout(0.35)
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 4),
        )
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, indices, offsets, weights):
        if self.training:
            weights = nn.functional.dropout(weights, p=0.10, training=True)
        pooled = self.embedding(indices, offsets, per_sample_weights=weights)
        return pooled[:, :4] + self.head(self.dropout(pooled[:, 4:])) + self.bias


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _texts(X):
        for text in X:
            yield str(text).replace("\\n", " ").replace("\\t", " ")

    def _features(self, X, fit=False):
        if fit:
            word = self.word_vectorizer.fit_transform(self._texts(X))
            char = self.char_vectorizer.fit_transform(self._texts(X))
        else:
            word = self.word_vectorizer.transform(self._texts(X))
            char = self.char_vectorizer.transform(self._texts(X))

        char.data *= np.float32(0.60)
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _batch(matrix, rows, device):
        batch = matrix[rows]
        indices = torch.from_numpy(batch.indices.astype(np.int64, copy=False))
        offsets = torch.from_numpy(batch.indptr.astype(np.int64, copy=False))
        weights = torch.from_numpy(batch.data)
        return (
            indices.to(device),
            offsets.to(device),
            weights.to(device),
        )

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @torch.inference_mode()
    def _validate(self, model, matrix, labels, rows, device):
        model.eval()
        total_loss = 0.0
        correct = 0
        for start in range(0, len(rows), 512):
            selection = rows[start:start + 512]
            logits = model(*self._batch(matrix, selection, device))
            target = torch.as_tensor(labels[selection], device=device)
            total_loss += nn.functional.cross_entropy(
                logits, target, reduction="sum"
            ).item()
            correct += (logits.argmax(1) == target).sum().item()
        return correct / len(rows), total_loss / len(rows)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.models = []
        labels = np.asarray(y_train, dtype=np.int64)
        if len(labels) != len(X_train) or len(labels) == 0:
            raise ValueError("Training texts and labels must have equal nonzero length.")

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=280000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=4,
            max_features=120000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self._features(X_train, fit=True)

        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(device).total_memory
            usable_memory = min(total_memory, 40 * 1024 ** 3) - 4 * 1024 ** 3
            if usable_memory <= 0:
                raise RuntimeError("Insufficient GPU memory after the required reserve.")
            torch.cuda.set_per_process_memory_fraction(
                usable_memory / total_memory, device=device
            )

        all_rows = np.arange(len(labels), dtype=np.int64)
        if len(labels) < 2:
            raise ValueError("At least two training examples are required.")
        validation_size = min(
            len(labels) - 1, 4800, max(4, len(labels) // 20)
        )
        _, class_counts = np.unique(labels, return_counts=True)
        can_stratify = (
            class_counts.min() >= 2
            and validation_size >= len(class_counts)
            and len(labels) - validation_size >= len(class_counts)
        )
        train_rows, validation_rows = train_test_split(
            all_rows,
            test_size=validation_size,
            stratify=labels if can_stratify else None,
            random_state=int(seed),
        )

        n_features = matrix.shape[1]
        ensemble_size = 2 if device.type == "cuda" else 1
        batch_size = 256
        maximum_epochs = 16

        for member in range(ensemble_size):
            remaining = deadline - time.monotonic()
            if remaining < 30:
                break

            member_deadline = time.monotonic() + remaining / (ensemble_size - member)
            training_deadline = member_deadline - min(180.0, remaining * 0.12)
            member_seed = int(seed) + 104729 * member
            torch.manual_seed(member_seed)
            rng = np.random.RandomState(member_seed)

            model = _Network(n_features).to(device)
            sparse_optimizer = torch.optim.SparseAdam(
                [model.embedding.weight], lr=0.003
            )
            dense_parameters = [
                parameter
                for name, parameter in model.named_parameters()
                if name != "embedding.weight"
            ]
            dense_optimizer = torch.optim.AdamW(
                dense_parameters, lr=0.0015, weight_decay=0.01
            )

            best_state = None
            best_accuracy = -1.0
            best_loss = float("inf")
            stale_epochs = 0
            completed_epochs = 0
            step_seconds = 0.0

            for epoch in range(maximum_epochs):
                if time.monotonic() >= training_deadline:
                    break

                progress = epoch / max(1, maximum_epochs - 1)
                multiplier = 0.18 + 0.82 * 0.5 * (
                    1.0 + math.cos(math.pi * progress)
                )
                for group in sparse_optimizer.param_groups:
                    group["lr"] = 0.003 * multiplier
                for group in dense_optimizer.param_groups:
                    group["lr"] = 0.0015 * multiplier

                model.train()
                shuffled = rng.permutation(train_rows)
                finished_epoch = True

                for start in range(0, len(shuffled), batch_size):
                    if time.monotonic() + max(1.0, step_seconds * 2) >= training_deadline:
                        finished_epoch = False
                        break

                    step_started = time.monotonic()
                    rows = shuffled[start:start + batch_size]
                    batch = self._batch(matrix, rows, device)
                    target = torch.as_tensor(labels[rows], device=device)

                    sparse_optimizer.zero_grad(set_to_none=True)
                    dense_optimizer.zero_grad(set_to_none=True)
                    logits = model(*batch)
                    loss = nn.functional.cross_entropy(
                        logits, target, label_smoothing=0.015
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(dense_parameters, 5.0)
                    sparse_optimizer.step()
                    dense_optimizer.step()

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = time.monotonic() - step_started
                    step_seconds = (
                        elapsed if step_seconds == 0
                        else 0.9 * step_seconds + 0.1 * elapsed
                    )

                if not finished_epoch and best_state is not None:
                    break

                accuracy, validation_loss = self._validate(
                    model, matrix, labels, validation_rows, device
                )
                completed_epochs += int(finished_epoch)

                improved = (
                    accuracy > best_accuracy
                    or (
                        accuracy == best_accuracy
                        and validation_loss < best_loss
                    )
                )
                if improved:
                    best_accuracy = accuracy
                    best_loss = validation_loss
                    best_state = self._snapshot(model)
                    stale_epochs = 0
                else:
                    stale_epochs += 1

                if not finished_epoch or stale_epochs >= 4:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)
                del best_state

            del sparse_optimizer, dense_optimizer
            sparse_optimizer = torch.optim.SparseAdam(
                [model.embedding.weight], lr=0.00025
            )
            dense_optimizer = torch.optim.AdamW(
                dense_parameters, lr=0.00015, weight_decay=0.01
            )

            # Incorporate the held-out training examples after model selection.
            if completed_epochs > 0:
                for epoch in range(2):
                    estimated_epoch = (
                        math.ceil(len(all_rows) / batch_size)
                        * max(step_seconds, 0.001)
                    )
                    if time.monotonic() + estimated_epoch + 5.0 >= member_deadline:
                        break

                    model.train()
                    shuffled = rng.permutation(all_rows)
                    for start in range(0, len(shuffled), batch_size):
                        if time.monotonic() + max(1.0, 2 * step_seconds) >= member_deadline:
                            break
                        rows = shuffled[start:start + batch_size]
                        target = torch.as_tensor(labels[rows], device=device)
                        sparse_optimizer.zero_grad(set_to_none=True)
                        dense_optimizer.zero_grad(set_to_none=True)
                        logits = model(*self._batch(matrix, rows, device))
                        loss = nn.functional.cross_entropy(
                            logits, target, label_smoothing=0.015
                        )
                        loss.backward()
                        nn.utils.clip_grad_norm_(dense_parameters, 5.0)
                        sparse_optimizer.step()
                        dense_optimizer.step()
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)

            del sparse_optimizer, dense_optimizer, dense_parameters
            model.eval()
            model.cpu()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append(model)

            if device.type == "cuda":
                torch.cuda.empty_cache()

        if not self.models:
            raise RuntimeError("The fitting time budget expired before training.")
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")

        torch.set_num_threads(1)
        result = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 256):
            matrix = self._features(X[start:start + 256])
            indices = torch.from_numpy(
                matrix.indices.astype(np.int64, copy=False)
            )
            weights = torch.from_numpy(matrix.data)

            # Every sample follows the same computation regardless of batching.
            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                offsets = torch.tensor([0, right - left], dtype=torch.int64)
                row_indices = indices[left:right]
                row_weights = weights[left:right]
                scores = torch.zeros(4, dtype=torch.float64)

                for model in self.models:
                    logits = model(row_indices, offsets, row_weights)[0]
                    scores.add_(torch.softmax(logits.double(), dim=0))

                result[start + row] = int(scores.argmax().item())

        return result
