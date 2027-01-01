import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _SparseNetwork(nn.Module):
    def __init__(self, n_features, n_classes, width=192):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, width, mode="sum", include_last_offset=True
        )
        self.linear = nn.EmbeddingBag(
            n_features, n_classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, 128)
        self.output = nn.Linear(128, n_classes)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(0.35)
        nn.init.normal_(self.embedding.weight, std=0.012)
        nn.init.zeros_(self.linear.weight)

    def forward(self, indices, offsets, values):
        if self.training:
            keep = torch.rand_like(values).ge(0.12)
            values = values * keep / 0.88
        h = self.embedding(indices, offsets, per_sample_weights=values)
        h = self.dropout(torch.nn.functional.gelu(self.norm(h)))
        h = self.dropout(torch.nn.functional.gelu(self.hidden(h)))
        return (
            self.output(h)
            + self.linear(indices, offsets, per_sample_weights=values)
            + self.bias
        )


class Classifier:
    def __init__(self):
        self.model = None

    @staticmethod
    def _texts(X):
        return [str(text) for text in X]

    @staticmethod
    def _combine(word, char):
        result = sp.hstack((word, char * np.float32(0.65)), format="csr")
        result = result.astype(np.float32, copy=False)
        result.sum_duplicates()
        result.sort_indices()
        return result

    def _transform(self, texts):
        return self._combine(
            self.word_vectorizer.transform(texts),
            self.char_vectorizer.transform(texts),
        )

    @staticmethod
    def _inputs(matrix, device):
        indices = torch.from_numpy(matrix.indices.astype(np.int64, copy=False))
        offsets = torch.from_numpy(matrix.indptr.astype(np.int64, copy=False))
        values = torch.from_numpy(matrix.data)
        if device.type != "cpu":
            indices = indices.to(device)
            offsets = offsets.to(device)
            values = values.to(device)
        return indices, offsets, values

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.RandomState(int(seed))
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(device).total_memory
            allowed_memory = min(
                36 * 1024**3, max(1, total_memory - 4 * 1024**3)
            )
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, allowed_memory / total_memory), device
            )
            torch.backends.cuda.matmul.allow_tf32 = True

        texts = self._texts(X_train)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(labels)
        encoded_labels = np.searchsorted(self.classes_, labels)
        n_classes = len(self.classes_)
        n_samples = len(texts)

        if n_samples == 0:
            raise ValueError("The training set is empty.")

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2 if n_samples >= 100 else 1,
            max_df=1.0,
            max_features=240000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3 if n_samples >= 100 else 1,
            max_features=100000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

        all_indices = np.arange(n_samples)
        counts = np.bincount(encoded_labels, minlength=n_classes)
        has_validation = n_samples >= 100 and counts.min() >= 3

        if has_validation:
            train_indices, valid_indices = train_test_split(
                all_indices,
                test_size=0.06,
                random_state=int(seed),
                stratify=encoded_labels,
            )
        else:
            train_indices = all_indices
            valid_indices = np.empty(0, dtype=np.int64)

        fitting_texts = [texts[i] for i in train_indices]
        self.word_vectorizer.fit(fitting_texts)
        self.char_vectorizer.fit(fitting_texts)
        del fitting_texts

        matrix = self._transform(texts)
        del texts
        train_matrix = matrix[train_indices]
        valid_matrix = matrix[valid_indices] if has_validation else None
        train_labels = encoded_labels[train_indices]
        valid_labels = encoded_labels[valid_indices]

        self.model = _SparseNetwork(matrix.shape[1], n_classes).to(device)
        with torch.no_grad():
            priors = np.bincount(train_labels, minlength=n_classes).astype(
                np.float32
            )
            priors = (priors + 1.0) / (priors.sum() + n_classes)
            self.model.bias.copy_(torch.from_numpy(np.log(priors)).to(device))

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.002,
            weight_decay=0.015,
            foreach=False,
        )
        batch_size = 256 if device.type == "cuda" else 128
        maximum_epochs = 22 if device.type == "cuda" else 12
        best_state = None
        best_score = (-1.0, -float("inf"))
        best_epoch = 0
        stale_epochs = 0
        epoch_durations = []
        validation_duration = 0.0

        def snapshot():
            return {
                key: value.detach().cpu().clone()
                for key, value in self.model.state_dict().items()
            }

        def train_epoch(features, targets, learning_rate, stop_time):
            self.model.train()
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            order = rng.permutation(features.shape[0])
            completed = True
            for start in range(0, len(order), batch_size):
                if time.monotonic() >= stop_time:
                    completed = False
                    break
                rows = order[start:start + batch_size]
                batch = features[rows]
                inputs = self._inputs(batch, device)
                target = torch.as_tensor(
                    targets[rows], dtype=torch.long, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(*inputs)
                loss = torch.nn.functional.cross_entropy(
                    logits, target, label_smoothing=0.025
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            return completed

        @torch.no_grad()
        def validate():
            self.model.eval()
            correct = 0
            total_loss = 0.0
            for start in range(0, len(valid_labels), 512):
                batch = valid_matrix[start:start + 512]
                inputs = self._inputs(batch, device)
                target = torch.as_tensor(
                    valid_labels[start:start + 512],
                    dtype=torch.long,
                    device=device,
                )
                logits = self.model(*inputs)
                correct += int((logits.argmax(1) == target).sum().item())
                total_loss += float(
                    torch.nn.functional.cross_entropy(
                        logits, target, reduction="sum"
                    ).item()
                )
            return (
                correct / len(valid_labels),
                -total_loss / len(valid_labels),
            )

        for epoch in range(maximum_epochs):
            remaining = deadline - time.monotonic()
            if epoch_durations:
                estimate = max(epoch_durations[-2:])
                if remaining < 2.8 * estimate + validation_duration + 20.0:
                    break

            epoch_started = time.monotonic()
            if epoch == 0:
                learning_rate = 0.0015
            else:
                learning_rate = 0.002 * (0.88 ** (epoch - 1))
            complete = train_epoch(
                train_matrix,
                train_labels,
                learning_rate,
                deadline - max(30.0, validation_duration + 15.0),
            )
            epoch_durations.append(time.monotonic() - epoch_started)

            if has_validation and time.monotonic() < deadline - 15.0:
                validation_started = time.monotonic()
                score = validate()
                validation_duration = time.monotonic() - validation_started
                if score > best_score:
                    best_score = score
                    best_epoch = epoch + 1
                    best_state = snapshot()
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            else:
                best_state = snapshot()
                best_epoch = epoch + 1

            if not complete or stale_epochs >= 4:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        del best_state
        del optimizer

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.0002,
            weight_decay=0.015,
            foreach=False,
        )

        if has_validation and epoch_durations:
            full_epoch_estimate = max(epoch_durations[-2:]) * (
                n_samples / len(train_indices)
            )
            refinement_epochs = min(
                2,
                max(
                    0,
                    int(
                        (deadline - time.monotonic() - 15.0)
                        / max(full_epoch_estimate * 1.15, 1.0)
                    ),
                ),
            )
            base_lr = max(
                0.00012,
                min(0.0004, 0.002 * (0.88 ** max(best_epoch - 1, 0)) * 0.3),
            )
            for epoch in range(refinement_epochs):
                if not train_epoch(
                    matrix,
                    encoded_labels,
                    base_lr * (0.6 ** epoch),
                    deadline - 10.0,
                ):
                    break

        optimizer.zero_grad(set_to_none=True)
        del optimizer
        self.model.eval()
        self.model.to("cpu")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        torch.set_num_threads(1)
        result = np.empty(len(X), dtype=np.int64)
        cpu = torch.device("cpu")
        for start in range(0, len(X), 128):
            texts = self._texts(X[start:start + 128])
            features = self._transform(texts)
            for row in range(features.shape[0]):
                left = features.indptr[row]
                right = features.indptr[row + 1]
                indices = torch.from_numpy(
                    features.indices[left:right].astype(np.int64, copy=False)
                )
                values = torch.from_numpy(features.data[left:right])
                offsets = torch.tensor(
                    [0, right - left], dtype=torch.long, device=cpu
                )
                logits = self.model(indices, offsets, values)
                label = int(logits.argmax(dim=1).item())
                result[start + row] = self.classes_[label]
        return result
