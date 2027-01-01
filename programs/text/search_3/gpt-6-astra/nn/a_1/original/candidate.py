import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _NewsNetwork(nn.Module):
    def __init__(self, n_features, n_classes, ratios, width=80):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, width, mode="sum", include_last_offset=True
        )
        self.wide = nn.Parameter(torch.full((n_features, n_classes), 0.16))
        self.register_buffer("ratios", torch.from_numpy(ratios))
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, 80)
        self.output = nn.Linear(80, n_classes)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(0.40)

        nn.init.normal_(self.embedding.weight, std=0.025)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(self, indices, offsets, values):
        if self.training:
            values = nn.functional.dropout(values, p=0.12, training=True)

        weights = self.wide * self.ratios
        wide = nn.functional.embedding_bag(
            indices,
            weights,
            offsets,
            mode="sum",
            per_sample_weights=values,
            include_last_offset=True,
        )
        hidden = self.embedding(indices, offsets, per_sample_weights=values)
        hidden = self.dropout(nn.functional.gelu(self.norm(hidden)))
        hidden = self.dropout(nn.functional.gelu(self.hidden(hidden)))
        return wide + self.output(hidden) + self.bias


class _InferenceNetwork(nn.Module):
    def __init__(self, trained):
        super().__init__()
        self.embedding = trained.embedding
        self.norm = trained.norm
        self.hidden = trained.hidden
        self.output = trained.output
        self.bias = trained.bias
        self.register_buffer(
            "wide_weights",
            (trained.wide.detach() * trained.ratios).contiguous(),
        )

    def forward(self, indices, offsets, values):
        wide = nn.functional.embedding_bag(
            indices,
            self.wide_weights,
            offsets,
            mode="sum",
            per_sample_weights=values,
            include_last_offset=True,
        )
        hidden = self.embedding(indices, offsets, per_sample_weights=values)
        hidden = nn.functional.gelu(self.norm(hidden))
        hidden = nn.functional.gelu(self.hidden(hidden))
        return wide + self.output(hidden) + self.bias


class Classifier:
    def __init__(self):
        self.model = None

    @staticmethod
    def _texts(X):
        return [
            str(text).replace("\\", " ").replace("&quot;", '"')
            .replace("&amp;", "&").replace("&#39;", "'")
            for text in X
        ]

    @staticmethod
    def _leads(texts):
        return [" ".join(text.split()[:14]) for text in texts]

    def _features(self, texts, fit=False):
        leads = self._leads(texts)
        if fit:
            word = self.word_vectorizer.fit_transform(texts)
            char = self.char_vectorizer.fit_transform(texts)
            lead = self.lead_vectorizer.fit_transform(leads)
        else:
            word = self.word_vectorizer.transform(texts)
            char = self.char_vectorizer.transform(texts)
            lead = self.lead_vectorizer.transform(leads)

        char.data *= np.float32(0.55)
        lead.data *= np.float32(0.30)
        matrix = sp.hstack((word, char, lead), format="csr", dtype=np.float32)
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _tensor_batch(matrix, device):
        indices = torch.from_numpy(matrix.indices.astype(np.int64, copy=False))
        offsets = torch.from_numpy(matrix.indptr.astype(np.int64, copy=False))
        values = torch.from_numpy(matrix.data)
        return (
            indices.to(device),
            offsets.to(device),
            values.to(device),
        )

    @staticmethod
    def _ratios(matrix, labels, n_classes):
        counts = np.empty((n_classes, matrix.shape[1]), dtype=np.float32)
        for label in range(n_classes):
            counts[label] = np.asarray(
                matrix[labels == label].sum(axis=0)
            ).ravel()

        total = counts.sum(axis=0)
        result = np.empty((matrix.shape[1], n_classes), dtype=np.float32)
        for label in range(n_classes):
            positive = counts[label] + np.float32(0.75)
            negative = total - counts[label] + np.float32(0.75)
            positive /= positive.sum(dtype=np.float64)
            negative /= negative.sum(dtype=np.float64)
            result[:, label] = np.clip(
                np.log(positive) - np.log(negative), -4.0, 4.0
            )
        return result

    def _optimizer(self, scale=1.0):
        dense = (
            list(self.model.norm.parameters())
            + list(self.model.hidden.parameters())
            + list(self.model.output.parameters())
            + [self.model.bias]
        )
        rates = [0.0022 * scale, 0.009 * scale, 0.0022 * scale]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": self.model.embedding.parameters(),
                    "lr": rates[0],
                    "weight_decay": 0.035,
                },
                {
                    "params": [self.model.wide],
                    "lr": rates[1],
                    "weight_decay": 0.025,
                },
                {
                    "params": dense,
                    "lr": rates[2],
                    "weight_decay": 0.015,
                },
            ],
            foreach=False,
        )
        return optimizer, rates

    @torch.inference_mode()
    def _validate(self, matrix, labels, device):
        self.model.eval()
        correct = 0
        total_loss = 0.0
        for start in range(0, len(labels), 512):
            stop = min(start + 512, len(labels))
            logits = self.model(*self._tensor_batch(matrix[start:stop], device))
            target = torch.as_tensor(
                labels[start:stop], device=device, dtype=torch.long
            )
            correct += int((logits.argmax(1) == target).sum().item())
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct / len(labels), total_loss / len(labels)

    def _train_epoch(
        self, matrix, labels, optimizer, rng, device, deadline, batch_size=512
    ):
        self.model.train()
        order = rng.permutation(len(labels))
        started = time.monotonic()
        steps = 0

        for start in range(0, len(order), batch_size):
            reserve = max(5.0, 2.0 * self._step_seconds)
            if time.monotonic() + reserve >= deadline:
                return False, time.monotonic() - started

            step_started = time.monotonic()
            selected = order[start:start + batch_size]
            inputs = self._tensor_batch(matrix[selected], device)
            target = torch.as_tensor(
                labels[selected], device=device, dtype=torch.long
            )
            optimizer.zero_grad(set_to_none=True)
            logits = self.model(*inputs)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.015
            )
            loss.backward()
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - step_started
            self._step_seconds = (
                elapsed if self._step_seconds == 0.0
                else 0.9 * self._step_seconds + 0.1 * elapsed
            )
            steps += 1

        return steps > 0, time.monotonic() - started

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.RandomState(int(seed))
        self._step_seconds = 0.0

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
            ngram_range=(1, 3),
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
        self.lead_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=3,
            max_features=40000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

        train_ids, valid_ids = train_test_split(
            np.arange(len(labels)),
            test_size=0.05,
            random_state=int(seed),
            stratify=labels,
        )
        train_matrix = self._features([texts[i] for i in train_ids], fit=True)
        valid_matrix = self._features([texts[i] for i in valid_ids])
        train_labels = labels[train_ids]
        valid_labels = labels[valid_ids]
        del texts

        ratios = self._ratios(train_matrix, train_labels, n_classes)
        self.model = _NewsNetwork(
            train_matrix.shape[1], n_classes, ratios
        ).to(device)
        del ratios

        optimizer, base_rates = self._optimizer()
        best_state = None
        best_accuracy = -1.0
        best_loss = float("inf")
        stale = 0
        epoch_seconds = 0.0
        validation_seconds = 0.0

        for epoch in range(22):
            remaining = deadline - time.monotonic()
            reserve = max(60.0, 2.5 * epoch_seconds)
            if epoch > 0 and remaining < epoch_seconds + reserve:
                break

            for group, rate in zip(optimizer.param_groups, base_rates):
                group["lr"] = rate * (0.83 ** epoch)

            completed, training_seconds = self._train_epoch(
                train_matrix,
                train_labels,
                optimizer,
                rng,
                device,
                deadline - max(30.0, validation_seconds),
            )
            if not completed:
                break

            validation_started = time.monotonic()
            accuracy, validation_loss = self._validate(
                valid_matrix, valid_labels, device
            )
            validation_seconds = time.monotonic() - validation_started
            epoch_seconds = training_seconds + validation_seconds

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
                    for name, value in self.model.named_parameters()
                }
                stale = 0
            else:
                stale += 1

            if stale >= 4 and epoch >= 6:
                break

        if best_state is not None:
            with torch.no_grad():
                for name, parameter in self.model.named_parameters():
                    parameter.copy_(best_state[name])
        del best_state, optimizer

        estimated_epoch = max(
            epoch_seconds,
            self._step_seconds * math.ceil(len(labels) / 512),
            1.0,
        )
        if time.monotonic() + estimated_epoch + 35.0 < deadline:
            full_matrix = sp.vstack(
                (train_matrix, valid_matrix), format="csr"
            )
            full_labels = np.concatenate((train_labels, valid_labels))
            del train_matrix, valid_matrix

            optimizer, rates = self._optimizer(scale=0.10)
            for epoch in range(3):
                if time.monotonic() + estimated_epoch + 25.0 >= deadline:
                    break
                for group, rate in zip(optimizer.param_groups, rates):
                    group["lr"] = rate * (0.6 ** epoch)

                completed, elapsed = self._train_epoch(
                    full_matrix,
                    full_labels,
                    optimizer,
                    rng,
                    device,
                    deadline - 20.0,
                )
                estimated_epoch = max(elapsed, estimated_epoch * 0.8)
                if not completed:
                    break
            del optimizer, full_matrix

        self.model.zero_grad(set_to_none=True)
        trained = self.model.to("cpu")
        self.model = _InferenceNetwork(trained)
        self.model.eval()
        del trained
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        torch.set_num_threads(1)
        predictions = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 128):
            stop = min(start + 128, len(X))
            matrix = self._features(self._texts(X[start:stop]))
            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                indices = torch.from_numpy(
                    matrix.indices[left:right].astype(np.int64, copy=False)
                )
                offsets = torch.tensor([0, right - left], dtype=torch.long)
                values = torch.from_numpy(matrix.data[left:right])
                logits = self.model(indices, offsets, values)
                predictions[start + row] = int(logits.argmax(1).item())

        return predictions
