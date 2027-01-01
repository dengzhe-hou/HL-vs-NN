import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _TextNetwork(nn.Module):
    def __init__(self, n_features, n_classes, initial_logits, width=96):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, width, mode="sum", include_last_offset=True
        )
        self.wide = nn.EmbeddingBag(
            n_features, n_classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, 64)
        self.output = nn.Linear(64, n_classes)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(0.35)

        nn.init.normal_(self.embedding.weight, std=0.025)
        with torch.no_grad():
            self.wide.weight.copy_(torch.from_numpy(initial_logits))
        nn.init.normal_(self.output.weight, std=0.015)
        nn.init.zeros_(self.output.bias)

    def forward(self, indices, offsets, values):
        if self.training:
            values = nn.functional.dropout(values, p=0.12, training=True)

        wide = self.wide(indices, offsets, per_sample_weights=values)
        h = self.embedding(indices, offsets, per_sample_weights=values)
        h = self.dropout(nn.functional.gelu(self.norm(h)))
        h = self.dropout(nn.functional.gelu(self.hidden(h)))
        return wide + self.output(h) + self.bias


class Classifier:
    def __init__(self):
        self.model = None

    @staticmethod
    def _texts(X):
        return [str(text) for text in X]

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
    def _tensor_batch(matrix, device):
        indices = torch.from_numpy(matrix.indices.astype(np.int64, copy=False))
        offsets = torch.from_numpy(matrix.indptr.astype(np.int64, copy=False))
        values = torch.from_numpy(matrix.data)
        if device.type != "cpu":
            indices = indices.to(device)
            offsets = offsets.to(device)
            values = values.to(device)
        return indices, offsets, values

    @staticmethod
    def _initial_logits(matrix, labels, n_classes):
        counts = np.empty((n_classes, matrix.shape[1]), dtype=np.float32)
        for label in range(n_classes):
            counts[label] = np.asarray(
                matrix[labels == label].sum(axis=0)
            ).ravel()

        total = counts.sum(axis=0)
        result = np.empty((matrix.shape[1], n_classes), dtype=np.float32)
        for label in range(n_classes):
            positive = counts[label] + np.float32(1.0)
            negative = total - counts[label] + np.float32(1.0)
            positive /= positive.sum(dtype=np.float64)
            negative /= negative.sum(dtype=np.float64)
            ratio = np.log(positive) - np.log(negative)
            result[:, label] = np.float32(0.18) * np.clip(ratio, -4.0, 4.0)
        return result

    @torch.inference_mode()
    def _validate(self, matrix, labels, device):
        self.model.eval()
        correct = 0
        total_loss = 0.0
        for start in range(0, matrix.shape[0], 512):
            stop = min(start + 512, matrix.shape[0])
            logits = self.model(*self._tensor_batch(matrix[start:stop], device))
            target = torch.as_tensor(
                labels[start:stop], dtype=torch.long, device=device
            )
            correct += int((logits.argmax(dim=1) == target).sum().item())
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct / len(labels), total_loss / len(labels)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4080.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.RandomState(int(seed))

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(device).total_memory
            permitted = min(36 * 1024**3, total_memory - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                min(0.90, permitted / total_memory), device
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
            min_df=3,
            max_features=100000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

        all_ids = np.arange(len(labels))
        train_ids, valid_ids = train_test_split(
            all_ids,
            test_size=0.05,
            random_state=int(seed),
            stratify=labels,
        )

        train_texts = [texts[i] for i in train_ids]
        valid_texts = [texts[i] for i in valid_ids]
        train_matrix = self._features(train_texts, fit=True)
        valid_matrix = self._features(valid_texts)
        train_labels = labels[train_ids]
        valid_labels = labels[valid_ids]
        del texts, train_texts, valid_texts

        initial_logits = self._initial_logits(
            train_matrix, train_labels, n_classes
        )
        self.model = _TextNetwork(
            train_matrix.shape[1], n_classes, initial_logits
        ).to(device)
        del initial_logits

        deep_parameters = (
            list(self.model.norm.parameters())
            + list(self.model.hidden.parameters())
            + list(self.model.output.parameters())
            + [self.model.bias]
        )
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": self.model.embedding.parameters(),
                    "lr": 0.0025,
                    "weight_decay": 0.025,
                },
                {
                    "params": self.model.wide.parameters(),
                    "lr": 0.018,
                    "weight_decay": 0.015,
                },
                {
                    "params": deep_parameters,
                    "lr": 0.0025,
                    "weight_decay": 0.01,
                },
            ],
            foreach=False,
        )
        base_rates = [0.0025, 0.018, 0.0025]

        batch_size = 512
        best_accuracy = -1.0
        best_loss = float("inf")
        best_state = None
        stale = 0
        epoch_seconds = 0.0
        batch_seconds = 0.0

        for epoch in range(24):
            now = time.monotonic()
            reserve = max(45.0, 2.2 * epoch_seconds)
            if epoch > 0 and now + epoch_seconds + reserve >= deadline:
                break

            epoch_started = now
            decay = 0.84 ** epoch
            for group, rate in zip(optimizer.param_groups, base_rates):
                group["lr"] = rate * decay

            self.model.train()
            order = rng.permutation(len(train_labels))
            completed = True
            for start in range(0, len(order), batch_size):
                if time.monotonic() + max(10.0, 2 * batch_seconds) >= deadline:
                    completed = False
                    break

                step_started = time.monotonic()
                selected = order[start:start + batch_size]
                batch = train_matrix[selected]
                target = torch.as_tensor(
                    train_labels[selected], dtype=torch.long, device=device
                )

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(*self._tensor_batch(batch, device))
                loss = nn.functional.cross_entropy(
                    logits, target, label_smoothing=0.025
                )
                loss.backward()
                optimizer.step()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.monotonic() - step_started
                batch_seconds = (
                    elapsed if batch_seconds == 0
                    else 0.9 * batch_seconds + 0.1 * elapsed
                )

            if not completed:
                break

            accuracy, validation_loss = self._validate(
                valid_matrix, valid_labels, device
            )
            epoch_seconds = time.monotonic() - epoch_started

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
                    name: value.detach().cpu().clone()
                    for name, value in self.model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1

            if stale >= 4 and epoch >= 5:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        del best_state, optimizer

        remaining = deadline - time.monotonic()
        estimated_epoch = max(
            epoch_seconds,
            batch_seconds * math.ceil(len(labels) / batch_size),
        )

        if remaining > estimated_epoch + 20.0:
            full_matrix = sp.vstack(
                (train_matrix, valid_matrix), format="csr"
            )
            full_labels = np.concatenate((train_labels, valid_labels))
            del train_matrix, valid_matrix

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": self.model.embedding.parameters(),
                        "lr": 0.00018,
                        "weight_decay": 0.025,
                    },
                    {
                        "params": self.model.wide.parameters(),
                        "lr": 0.0012,
                        "weight_decay": 0.015,
                    },
                    {
                        "params": deep_parameters,
                        "lr": 0.00018,
                        "weight_decay": 0.01,
                    },
                ],
                foreach=False,
            )

            for epoch in range(2):
                if time.monotonic() + estimated_epoch + 15.0 >= deadline:
                    break
                self.model.train()
                order = rng.permutation(len(full_labels))
                for start in range(0, len(order), batch_size):
                    if time.monotonic() + max(10.0, 2 * batch_seconds) >= deadline:
                        break
                    selected = order[start:start + batch_size]
                    batch = full_matrix[selected]
                    target = torch.as_tensor(
                        full_labels[selected],
                        dtype=torch.long,
                        device=device,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    logits = self.model(*self._tensor_batch(batch, device))
                    loss = nn.functional.cross_entropy(
                        logits, target, label_smoothing=0.025
                    )
                    loss.backward()
                    optimizer.step()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)

                for group in optimizer.param_groups:
                    group["lr"] *= 0.5

            del optimizer, full_matrix

        self.model.zero_grad(set_to_none=True)
        self.model.to("cpu")
        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        torch.set_num_threads(1)
        if self.model is None:
            raise RuntimeError("Call fit before predict.")

        predictions = np.empty(len(X), dtype=np.int64)
        cpu = torch.device("cpu")

        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            matrix = self._features(self._texts(X[start:stop]))

            # Every sample uses the same single-row computation, regardless
            # of the size or ordering of the caller's prediction batch.
            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                indices = torch.from_numpy(
                    matrix.indices[left:right].astype(np.int64, copy=False)
                )
                offsets = torch.tensor(
                    [0, right - left], dtype=torch.long, device=cpu
                )
                values = torch.from_numpy(matrix.data[left:right])
                logits = self.model(indices, offsets, values)
                predictions[start + row] = int(logits.argmax(dim=1).item())

        return predictions
