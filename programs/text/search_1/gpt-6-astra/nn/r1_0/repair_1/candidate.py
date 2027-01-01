import time
import math
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, n_features, n_classes, nb_weights):
        super().__init__()
        self.n_classes = n_classes
        self.bag = nn.EmbeddingBag(
            n_features,
            128 + n_classes,
            mode="sum",
            include_last_offset=True,
        )
        self.dropout1 = nn.Dropout(0.35)
        self.hidden = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.20)
        self.output = nn.Linear(64, n_classes)

        with torch.no_grad():
            self.bag.weight[:, :128].normal_(0.0, 0.035)
            self.bag.weight[:, 128:].copy_(
                torch.from_numpy(nb_weights * np.float32(0.15))
            )
            nn.init.xavier_uniform_(self.hidden.weight)
            self.hidden.bias.zero_()
            nn.init.normal_(self.output.weight, std=0.025)
            self.output.bias.zero_()

    def forward(self, indices, offsets, weights):
        pooled = self.bag(indices, offsets, per_sample_weights=weights)
        features = self.dropout1(torch.relu(pooled[:, :128]))
        hidden = self.dropout2(torch.relu(self.hidden(features)))
        return self.output(hidden) + pooled[:, 128:]


class Classifier:
    def __init__(self):
        self.word = None
        self.char = None

    def _features(self, texts, fit=False):
        texts = [str(t) for t in texts]
        if fit:
            word = self.word.fit_transform(texts)
            char = self.char.fit_transform(texts)
        else:
            word = self.word.transform(texts)
            char = self.char.transform(texts)
        char.data *= np.float32(0.55)
        result = sp.hstack((word, char), format="csr", dtype=np.float32)
        result.sum_duplicates()
        result.sort_indices()
        return result

    def _tensor_batch(self, matrix):
        indices = torch.from_numpy(
            np.asarray(matrix.indices, dtype=np.int64)
        ).to(self.device)
        offsets = torch.from_numpy(
            np.asarray(matrix.indptr, dtype=np.int64)
        ).to(self.device)
        weights = torch.from_numpy(
            np.asarray(matrix.data, dtype=np.float32)
        ).to(self.device)
        return indices, offsets, weights

    def _nb_weights(self, matrix, labels, n_classes):
        counts = np.empty((n_classes, matrix.shape[1]), dtype=np.float32)
        for c in range(n_classes):
            counts[c] = np.asarray(matrix[labels == c].sum(axis=0)).ravel()
        total = counts.sum(axis=0)
        ratios = np.empty_like(counts)
        for c in range(n_classes):
            positive = counts[c] + np.float32(1.0)
            negative = total - counts[c] + np.float32(1.0)
            positive /= positive.sum(dtype=np.float64)
            negative /= negative.sum(dtype=np.float64)
            ratios[c] = np.log(positive) - np.log(negative)
        ratios -= ratios.mean(axis=0, keepdims=True)
        np.clip(ratios, -4.0, 4.0, out=ratios)
        return np.ascontiguousarray(ratios.T)

    @torch.no_grad()
    def _evaluate(self, matrix, labels):
        self.model.eval()
        correct = 0
        loss_sum = 0.0
        for start in range(0, len(labels), 512):
            stop = min(start + 512, len(labels))
            logits = self.model(*self._tensor_batch(matrix[start:stop]))
            targets = torch.as_tensor(
                labels[start:stop], dtype=torch.long, device=self.device
            )
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            loss_sum += float(
                nn.functional.cross_entropy(
                    logits, targets, reduction="sum"
                ).item()
            )
        return correct / len(labels), loss_sum / len(labels)

    def _export(self):
        self.model.eval()
        self.embedding_ = (
            self.model.bag.weight.detach().cpu().numpy().copy()
        )
        self.hidden_weight_ = (
            self.model.hidden.weight.detach().cpu().numpy().T.copy()
        )
        self.hidden_bias_ = (
            self.model.hidden.bias.detach().cpu().numpy().copy()
        )
        self.output_weight_ = (
            self.model.output.weight.detach().cpu().numpy().T.copy()
        )
        self.output_bias_ = (
            self.model.output.bias.detach().cpu().numpy().copy()
        )
        del self.model

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.RandomState(int(seed))
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            properties = torch.cuda.get_device_properties(self.device)
            reserve = 4 * 1024**3
            allowed = min(36 * 1024**3, properties.total_memory - reserve)
            torch.cuda.set_per_process_memory_fraction(
                allowed / properties.total_memory, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        labels = np.asarray(y_train, dtype=np.int64)
        n_samples = len(labels)
        self.classes_ = np.unique(labels)
        if len(self.classes_) == 1:
            self.constant_ = int(self.classes_[0])
            return self
        self.constant_ = None
        n_classes = int(labels.max()) + 1

        self.word = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w[\w'-]*\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=220000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=100000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self._features(X_train, fit=True)

        all_indices = np.arange(n_samples)
        train_indices, valid_indices = train_test_split(
            all_indices,
            test_size=0.05,
            random_state=int(seed),
            stratify=labels,
        )
        train_matrix = matrix[train_indices]
        train_labels = labels[train_indices]
        valid_matrix = matrix[valid_indices]
        valid_labels = labels[valid_indices]

        nb_weights = self._nb_weights(
            train_matrix, train_labels, n_classes
        )
        self.model = _Network(
            matrix.shape[1], n_classes, nb_weights
        ).to(self.device)
        del nb_weights

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.0025,
            weight_decay=0.005,
        )
        batch_size = 512
        best_accuracy = -1.0
        best_loss = float("inf")
        best_state = None
        stale = 0
        epoch_times = []
        max_epochs = 24

        for epoch in range(max_epochs):
            if epoch_times:
                estimated_epoch = max(epoch_times[-2:])
                if time.monotonic() + estimated_epoch + 90.0 >= deadline:
                    break

            epoch_started = time.monotonic()
            self.model.train()
            order = rng.permutation(len(train_labels))
            lr = 0.0025 * (0.82 ** max(0, epoch - 2))
            for group in optimizer.param_groups:
                group["lr"] = max(lr, 0.00018)

            completed = True
            for start in range(0, len(order), batch_size):
                if time.monotonic() >= deadline - 75.0:
                    completed = False
                    break
                rows = order[start:start + batch_size]
                inputs = self._tensor_batch(train_matrix[rows])
                targets = torch.as_tensor(
                    train_labels[rows],
                    dtype=torch.long,
                    device=self.device,
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(*inputs)
                loss = nn.functional.cross_entropy(
                    logits, targets, label_smoothing=0.025
                )
                loss.backward()
                optimizer.step()

            accuracy, validation_loss = self._evaluate(
                valid_matrix, valid_labels
            )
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
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1

            epoch_times.append(time.monotonic() - epoch_started)
            if not completed or (stale >= 4 and epoch >= 5):
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        del best_state
        del optimizer
        del train_matrix
        del valid_matrix

        estimated_epoch = max(epoch_times[-2:]) if epoch_times else 120.0
        remaining = deadline - time.monotonic() - 30.0
        final_epochs = min(2, max(0, int(remaining / estimated_epoch)))

        if final_epochs:
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=0.00022,
                weight_decay=0.005,
            )
            for epoch in range(final_epochs):
                self.model.train()
                order = rng.permutation(n_samples)
                for start in range(0, n_samples, batch_size):
                    if time.monotonic() >= deadline - 25.0:
                        break
                    rows = order[start:start + batch_size]
                    targets = torch.as_tensor(
                        labels[rows], dtype=torch.long, device=self.device
                    )
                    optimizer.zero_grad(set_to_none=True)
                    logits = self.model(*self._tensor_batch(matrix[rows]))
                    loss = nn.functional.cross_entropy(
                        logits, targets, label_smoothing=0.025
                    )
                    loss.backward()
                    optimizer.step()
            del optimizer

        self._export()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        n_samples = len(X)
        result = np.empty(n_samples, dtype=np.int64)
        if n_samples == 0:
            return result
        if self.constant_ is not None:
            result.fill(self.constant_)
            return result

        for start in range(0, n_samples, 256):
            stop = min(start + 256, n_samples)
            features = self._features(X[start:stop])
            pooled = np.asarray(
                features.dot(self.embedding_), dtype=np.float32
            )
            for j in range(stop - start):
                row = pooled[j]
                hidden_input = np.maximum(row[:128], np.float32(0.0))
                hidden = np.maximum(
                    hidden_input.dot(self.hidden_weight_)
                    + self.hidden_bias_,
                    np.float32(0.0),
                )
                logits = (
                    hidden.dot(self.output_weight_)
                    + self.output_bias_
                    + row[128:]
                )
                result[start + j] = int(np.argmax(logits))
        return result
