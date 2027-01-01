import time
import math
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _TextNetwork(nn.Module):
    def __init__(self, n_features, n_classes, width=192):
        super().__init__()
        self.width = width
        self.projection = nn.Parameter(
            torch.empty(n_features, width + n_classes)
        )
        self.hidden_bias = nn.Parameter(torch.zeros(width))
        self.output = nn.Linear(width, n_classes)
        self.dropout = nn.Dropout(0.4)
        nn.init.normal_(self.projection[:, :width], std=0.06)
        nn.init.zeros_(self.projection[:, width:])
        nn.init.normal_(self.output.weight, std=0.04)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        z = torch.sparse.mm(x, self.projection)
        h = torch.relu(z[:, :self.width] + self.hidden_bias)
        return self.output(self.dropout(h)) + z[:, self.width:]


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None

    def _features(self, texts, fitting=False):
        if fitting:
            word = self.word_vectorizer.fit_transform(texts)
            char = self.char_vectorizer.fit_transform(texts)
        else:
            word = self.word_vectorizer.transform(texts)
            char = self.char_vectorizer.transform(texts)
        char.data *= np.float32(0.65)
        result = sp.hstack((word, char), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    def _tensor(self, matrix, feature_dropout=0.0):
        indptr = torch.from_numpy(
            matrix.indptr.astype(np.int64, copy=False)
        ).to(self.device)
        indices = torch.from_numpy(
            matrix.indices.astype(np.int64, copy=False)
        ).to(self.device)
        values = torch.from_numpy(matrix.data).to(self.device)
        if feature_dropout:
            keep = torch.rand(values.shape, device=self.device) >= feature_dropout
            values = values * keep / (1.0 - feature_dropout)
        return torch.sparse_csr_tensor(
            indptr,
            indices,
            values,
            size=matrix.shape,
            device=self.device,
            dtype=torch.float32,
        )

    @torch.no_grad()
    def _validation_loss(self, matrix, labels):
        self.model.eval()
        total = 0.0
        count = 0
        for start in range(0, len(labels), 512):
            stop = min(start + 512, len(labels))
            x = self._tensor(matrix[start:stop])
            y = torch.as_tensor(
                labels[start:stop], dtype=torch.long, device=self.device
            )
            logits = self.model(x)
            total += float(
                nn.functional.cross_entropy(logits, y, reduction="sum").item()
            )
            count += stop - start
        return total / max(count, 1)

    def _snapshot(self):
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
        }

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4080.0
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allowed_memory = min(
                36 * 1024 ** 3,
                max(total_memory - 4 * 1024 ** 3, total_memory // 2),
            )
            torch.cuda.set_per_process_memory_fraction(
                min(allowed_memory / total_memory, 0.90), 0
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(labels)
        encoded_labels = np.searchsorted(self.classes_, labels)
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ == 1:
            self.constant_ = int(self.classes_[0])
            return self
        self.constant_ = None

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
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
            min_df=3,
            max_features=90000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self._features(texts, fitting=True)
        n = matrix.shape[0]
        all_indices = np.arange(n)

        if n >= 1000 and np.min(np.bincount(encoded_labels)) >= 2:
            train_indices, valid_indices = train_test_split(
                all_indices,
                test_size=min(5000, max(self.n_classes_, int(0.05 * n))),
                random_state=seed,
                stratify=encoded_labels,
            )
        else:
            train_indices = all_indices
            valid_indices = np.empty(0, dtype=np.int64)

        valid_matrix = matrix[valid_indices] if len(valid_indices) else None
        valid_labels = encoded_labels[valid_indices]
        self.model = _TextNetwork(
            matrix.shape[1], self.n_classes_, width=192
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=0.003, weight_decay=0.01
        )

        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        stale = 0
        batch_size = 512
        max_epochs = 22
        epoch_times = []
        batch_seconds = 0.0
        updates = 0

        for epoch in range(max_epochs):
            elapsed = time.monotonic() - started
            reserve = max(90.0, 2.2 * np.mean(epoch_times)) if epoch_times else 90.0
            if epoch and time.monotonic() + reserve >= deadline:
                break

            epoch_started = time.monotonic()
            self.model.train()
            order = rng.permutation(train_indices)
            learning_rate = 0.003 * (
                0.22 + 0.78 * 0.5 * (1.0 + math.cos(math.pi * epoch / max_epochs))
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            completed = True
            for start in range(0, len(order), batch_size):
                if time.monotonic() + max(8.0, 2.0 * batch_seconds) >= deadline:
                    completed = False
                    break
                tick = time.monotonic()
                indices = order[start:start + batch_size]
                x = self._tensor(matrix[indices], feature_dropout=0.08)
                y = torch.as_tensor(
                    encoded_labels[indices], dtype=torch.long, device=self.device
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(x)
                loss = nn.functional.cross_entropy(
                    logits, y, label_smoothing=0.015
                )
                loss.backward()
                optimizer.step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                duration = time.monotonic() - tick
                batch_seconds = (
                    duration if updates == 0
                    else 0.9 * batch_seconds + 0.1 * duration
                )
                updates += 1

            epoch_times.append(time.monotonic() - epoch_started)
            if not completed:
                break
            if len(valid_indices):
                loss_value = self._validation_loss(valid_matrix, valid_labels)
                if loss_value < best_loss - 0.0002:
                    best_loss = loss_value
                    best_state = self._snapshot()
                    best_epoch = epoch + 1
                    stale = 0
                else:
                    stale += 1
                if stale >= 4 and epoch >= 7:
                    break
            else:
                best_epoch = epoch + 1

        if best_state is not None:
            self.model.load_state_dict(best_state)
            del best_state

        if len(valid_indices):
            del optimizer
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=0.00045, weight_decay=0.01
            )
            finishing_epochs = 3 if best_epoch >= 5 else 2
            for epoch in range(finishing_epochs):
                if time.monotonic() + max(15.0, 2.0 * batch_seconds) >= deadline:
                    break
                self.model.train()
                order = rng.permutation(n)
                for group in optimizer.param_groups:
                    group["lr"] = 0.00045 * (0.65 ** epoch)
                for start in range(0, n, batch_size):
                    if time.monotonic() + max(8.0, 2.0 * batch_seconds) >= deadline:
                        break
                    indices = order[start:start + batch_size]
                    x = self._tensor(matrix[indices], feature_dropout=0.05)
                    y = torch.as_tensor(
                        encoded_labels[indices],
                        dtype=torch.long,
                        device=self.device,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(
                        self.model(x), y, label_smoothing=0.015
                    )
                    loss.backward()
                    optimizer.step()
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()

        self.model.eval()
        self.width_ = self.model.width
        self.projection_ = (
            self.model.projection.detach().cpu().numpy().copy()
        )
        self.hidden_bias_ = (
            self.model.hidden_bias.detach().cpu().numpy().copy()
        )
        self.output_weight_ = (
            self.model.output.weight.detach().cpu().numpy().copy()
        )
        self.output_bias_ = (
            self.model.output.bias.detach().cpu().numpy().copy()
        )
        del optimizer
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        n = len(texts)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if self.constant_ is not None:
            return np.full(n, self.constant_, dtype=np.int64)

        predictions = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            stop = min(start + 256, n)
            features = self._features(texts[start:stop])
            projected = np.asarray(
                features.dot(self.projection_), dtype=np.float32
            )
            for row in range(stop - start):
                hidden = np.maximum(
                    projected[row, :self.width_] + self.hidden_bias_,
                    np.float32(0.0),
                )
                logits = np.einsum(
                    "ij,j->i",
                    self.output_weight_,
                    hidden,
                    optimize=False,
                )
                logits += self.output_bias_
                logits += projected[row, self.width_:]
                predictions[start + row] = self.classes_[int(np.argmax(logits))]
        return predictions
