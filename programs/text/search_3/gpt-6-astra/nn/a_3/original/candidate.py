import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _TextNetwork(nn.Module):
    def __init__(self, n_features, n_classes, ratios, width, feature_dropout):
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
        self.dropout = nn.Dropout(0.40)
        self.feature_dropout = feature_dropout
        self.folded = False

        ratio_tensor = torch.from_numpy(ratios)
        scale = 0.5 + ratio_tensor.abs().clamp(max=3.0)
        self.register_buffer("scale", scale)

        nn.init.normal_(self.embedding.weight, std=0.025)
        with torch.no_grad():
            self.wide.weight.copy_(0.18 * ratio_tensor / scale)
        nn.init.normal_(self.output.weight, std=0.012)
        nn.init.zeros_(self.output.bias)

    def forward(self, indices, offsets, values):
        if self.training:
            values = nn.functional.dropout(
                values, p=self.feature_dropout, training=True
            )

        if self.folded:
            wide = self.wide(indices, offsets, per_sample_weights=values)
        else:
            wide = nn.functional.embedding_bag(
                indices,
                self.wide.weight * self.scale,
                offsets,
                mode="sum",
                per_sample_weights=values,
                include_last_offset=True,
            )

        hidden = self.embedding(indices, offsets, per_sample_weights=values)
        hidden = self.dropout(nn.functional.gelu(self.norm(hidden)))
        hidden = self.dropout(nn.functional.gelu(self.hidden(hidden)))
        return wide + self.output(hidden) + self.bias

    @torch.no_grad()
    def fold(self):
        if not self.folded:
            self.wide.weight.mul_(self.scale)
            self.scale = None
            self.folded = True


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _texts(X):
        return [
            str(text).replace("\\n", " ").replace("&amp;", "&").replace(
                "&quot;", '"'
            ).replace("&#39;", "'")
            for text in X
        ]

    def _features(self, texts, fit=False):
        if fit:
            words = self.word_vectorizer.fit_transform(texts)
            chars = self.char_vectorizer.fit_transform(texts)
        else:
            words = self.word_vectorizer.transform(texts)
            chars = self.char_vectorizer.transform(texts)

        chars.data *= np.float32(0.50)
        matrix = sp.hstack((words, chars), format="csr", dtype=np.float32)
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _tensor_batch(matrix, device):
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
    def _optimizer(model, multiplier=1.0):
        other = (
            list(model.norm.parameters())
            + list(model.hidden.parameters())
            + list(model.output.parameters())
            + [model.bias]
        )
        rates = [0.0023, 0.009, 0.0023]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.embedding.parameters(),
                    "lr": rates[0] * multiplier,
                    "weight_decay": 0.035,
                },
                {
                    "params": model.wide.parameters(),
                    "lr": rates[1] * multiplier,
                    "weight_decay": 0.025,
                },
                {
                    "params": other,
                    "lr": rates[2] * multiplier,
                    "weight_decay": 0.015,
                },
            ],
            foreach=False,
        )
        return optimizer, rates

    @torch.inference_mode()
    def _validate(self, model, matrix, labels, device):
        model.eval()
        correct = 0
        total_loss = 0.0
        for start in range(0, len(labels), 512):
            stop = min(start + 512, len(labels))
            logits = model(
                *self._tensor_batch(matrix[start:stop], device)
            )
            target = torch.as_tensor(
                labels[start:stop], dtype=torch.long, device=device
            )
            correct += int(logits.argmax(1).eq(target).sum().item())
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct, total_loss / len(labels)

    def _train_epoch(
        self, model, optimizer, matrix, labels, rng, device,
        deadline, batch_seconds
    ):
        model.train()
        order = rng.permutation(len(labels))
        epoch_started = time.monotonic()

        for start in range(0, len(order), 512):
            if time.monotonic() + max(5.0, 2.0 * batch_seconds) >= deadline:
                return False, time.monotonic() - epoch_started, batch_seconds

            step_started = time.monotonic()
            selected = order[start:start + 512]
            target = torch.as_tensor(
                labels[selected], dtype=torch.long, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                *self._tensor_batch(matrix[selected], device)
            )
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.015
            )
            loss.backward()
            optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - step_started
            batch_seconds = (
                elapsed if batch_seconds == 0.0
                else 0.9 * batch_seconds + 0.1 * elapsed
            )

        return True, time.monotonic() - epoch_started, batch_seconds

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4070.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.models = []

        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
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
        n_classes = int(labels.max()) + 1
        texts = self._texts(X_train)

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
            random_state=int(seed),
            stratify=labels,
        )
        train_matrix = self._features(
            [texts[i] for i in train_ids], fit=True
        )
        valid_matrix = self._features([texts[i] for i in valid_ids])
        del texts
        train_labels = labels[train_ids]
        valid_labels = labels[valid_ids]

        ratios = self._ratios(train_matrix, train_labels, n_classes)
        full_matrix = None
        full_labels = np.concatenate((train_labels, valid_labels))

        for member in range(2):
            now = time.monotonic()
            if member and deadline - now < 120.0:
                break
            member_deadline = now + (deadline - now) / (2 - member)
            member_seed = int(seed) + 104729 * member
            torch.manual_seed(member_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed)
            rng = np.random.RandomState(member_seed)

            model = _TextNetwork(
                train_matrix.shape[1],
                n_classes,
                ratios,
                width=112 if member == 0 else 96,
                feature_dropout=0.10 if member == 0 else 0.17,
            ).to(device)
            optimizer, base_rates = self._optimizer(model)

            best_correct = -1
            best_loss = float("inf")
            best_state = None
            best_epoch = 0
            stale = 0
            epoch_seconds = 0.0
            batch_seconds = 0.0

            for epoch in range(22):
                now = time.monotonic()
                reserve = max(30.0, 2.3 * epoch_seconds)
                if epoch and now + epoch_seconds + reserve >= member_deadline:
                    break

                decay = 0.85 ** epoch
                for group, rate in zip(optimizer.param_groups, base_rates):
                    group["lr"] = rate * decay

                completed, elapsed, batch_seconds = self._train_epoch(
                    model,
                    optimizer,
                    train_matrix,
                    train_labels,
                    rng,
                    device,
                    member_deadline - max(15.0, 1.2 * epoch_seconds),
                    batch_seconds,
                )
                if not completed:
                    break

                validation_started = time.monotonic()
                correct, validation_loss = self._validate(
                    model, valid_matrix, valid_labels, device
                )
                epoch_seconds = (
                    elapsed + time.monotonic() - validation_started
                )

                if (
                    correct > best_correct
                    or (correct == best_correct and validation_loss < best_loss)
                ):
                    best_correct = correct
                    best_loss = validation_loss
                    best_epoch = epoch
                    best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                        if name != "scale"
                    }
                    stale = 0
                else:
                    stale += 1

                if stale >= 4 and epoch >= 6:
                    break

            if best_state is not None:
                model.load_state_dict(best_state, strict=False)
            del best_state, optimizer

            estimated_epoch = max(
                epoch_seconds,
                batch_seconds * math.ceil(len(labels) / 512),
                1.0,
            )

            if time.monotonic() + estimated_epoch + 20.0 < member_deadline:
                if full_matrix is None:
                    full_matrix = sp.vstack(
                        (train_matrix, valid_matrix), format="csr"
                    )

                multiplier = min(
                    0.18, max(0.06, 0.85 ** (best_epoch + 2) * 0.40)
                )
                optimizer, _ = self._optimizer(model, multiplier)

                for finish_epoch in range(2):
                    if (
                        time.monotonic() + estimated_epoch + 12.0
                        >= member_deadline
                    ):
                        break
                    completed, elapsed, batch_seconds = self._train_epoch(
                        model,
                        optimizer,
                        full_matrix,
                        full_labels,
                        rng,
                        device,
                        member_deadline - 10.0,
                        batch_seconds,
                    )
                    estimated_epoch = max(elapsed, estimated_epoch * 0.8)
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.5
                    if not completed:
                        break
                del optimizer

            model.eval()
            model.zero_grad(set_to_none=True)
            model.fold()
            model.to("cpu")
            self.models.append(model)

        if not self.models:
            raise RuntimeError("Training did not produce a model.")

        return self

    @torch.inference_mode()
    def predict(self, X):
        torch.set_num_threads(1)
        if not self.models:
            raise RuntimeError("Call fit before predict.")

        predictions = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            matrix = self._features(self._texts(X[start:stop]))

            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                indices = torch.from_numpy(
                    matrix.indices[left:right].astype(np.int64, copy=False)
                )
                offsets = torch.tensor([0, right - left], dtype=torch.long)
                values = torch.from_numpy(matrix.data[left:right])

                combined = None
                for model in self.models:
                    logits = model(indices, offsets, values)
                    combined = logits if combined is None else combined + logits
                predictions[start + row] = int(combined.argmax(1).item())

        return predictions
