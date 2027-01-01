import time
import math
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _TextNet(nn.Module):
    def __init__(self, vocabulary_size, initial_scores, width=128):
        super().__init__()
        self.width = width
        self.features = nn.EmbeddingBag(
            vocabulary_size + 1,
            width + 4,
            mode="sum",
            padding_idx=0,
        )
        self.deep = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 192),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(192, 4),
        )
        nn.init.normal_(self.features.weight, std=0.035)
        with torch.no_grad():
            self.features.weight[0].zero_()
            self.features.weight[1:, width:].copy_(
                torch.from_numpy(initial_scores)
            )
        nn.init.normal_(self.deep[-1].weight, std=0.01)
        nn.init.zeros_(self.deep[-1].bias)

    def forward(self, indices, weights):
        if self.training:
            weights = nn.functional.dropout(weights, p=0.12, training=True)
        pooled = self.features(indices, per_sample_weights=weights)
        return pooled[:, self.width:] + self.deep(pooled[:, :self.width])


class Classifier:
    def __init__(self):
        self.max_tokens = 160
        self.max_features_per_document = 2 * self.max_tokens - 1
        punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        self.translation = str.maketrans(
            {character: " " for character in punctuation}
        )
        self.models = []

    def _tokenize(self, text):
        return str(text).lower().translate(self.translation).split()[
            :self.max_tokens
        ]

    def _pack(self, matrix):
        matrix = matrix.tocsr()
        matrix.sort_indices()
        n = matrix.shape[0]
        width = self.max_features_per_document
        indices = np.zeros((n, width), dtype=np.int32)
        weights = np.zeros((n, width), dtype=np.float32)
        for row in range(n):
            start, end = matrix.indptr[row:row + 2]
            size = end - start
            indices[row, :size] = matrix.indices[start:end] + 1
            weights[row, :size] = matrix.data[start:end]
        return indices, weights

    @staticmethod
    def _initial_scores(matrix, labels, rows):
        vocabulary_size = matrix.shape[1]
        counts = np.empty((4, vocabulary_size), dtype=np.float64)
        for label in range(4):
            selected = rows[labels[rows] == label]
            part = matrix[selected].copy()
            part.data.fill(1.0)
            counts[label] = np.asarray(part.sum(axis=0)).reshape(-1)

        total = counts.sum(axis=0)
        scores = np.empty((vocabulary_size, 4), dtype=np.float32)
        for label in range(4):
            positive = counts[label] + 1.0
            negative = total - counts[label] + 1.0
            positive /= positive.sum()
            negative /= negative.sum()
            scores[:, label] = (
                0.55 * np.log(positive / negative)
            ).astype(np.float32)
        return scores

    @staticmethod
    def _seed(seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _evaluate(self, model, indices, weights, labels, rows):
        model.eval()
        total_loss = 0.0
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(rows), 512):
                selection = rows[start:start + 512]
                logits = model(indices[selection], weights[selection])
                targets = labels[selection]
                total_loss += float(
                    nn.functional.cross_entropy(
                        logits, targets, reduction="sum"
                    ).item()
                )
                correct += int((logits.argmax(1) == targets).sum().item())
        return correct / len(rows), total_loss / len(rows)

    def _train(
        self,
        initial_scores,
        indices,
        weights,
        labels,
        train_rows,
        validation_rows,
        seed,
        epochs,
        deadline,
    ):
        self._seed(seed)
        model = _TextNet(
            initial_scores.shape[0], initial_scores
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.features.parameters(),
                    "lr": 0.0025,
                    "weight_decay": 0.002,
                },
                {
                    "params": model.deep.parameters(),
                    "lr": 0.0015,
                    "weight_decay": 0.02,
                },
            ]
        )
        base_rates = [0.0025, 0.0015]
        batch_size = 384 if self.device == "cuda" else 192
        steps_per_epoch = math.ceil(len(train_rows) / batch_size)
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = max(1, steps_per_epoch // 2)
        step = 0
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        stale_epochs = 0
        completed_epochs = 0
        expired = False

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            model.train()
            permutation = torch.randperm(
                len(train_rows), device=self.device
            )
            shuffled = train_rows[permutation]

            for start in range(0, len(shuffled), batch_size):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    expired = True
                    break

                if step < warmup_steps:
                    multiplier = 0.15 + 0.85 * (
                        (step + 1) / warmup_steps
                    )
                else:
                    progress = (step - warmup_steps) / max(
                        1, total_steps - warmup_steps
                    )
                    multiplier = 0.15 + 0.85 * (
                        0.5 * (1.0 + math.cos(math.pi * progress))
                    )

                for group, base_rate in zip(
                    optimizer.param_groups, base_rates
                ):
                    group["lr"] = base_rate * multiplier

                selection = shuffled[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = model(indices[selection], weights[selection])
                loss = nn.functional.cross_entropy(
                    logits,
                    labels[selection],
                    label_smoothing=0.025,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                step += 1

            if expired:
                break

            completed_epochs = epoch + 1
            if validation_rows is not None:
                accuracy, validation_loss = self._evaluate(
                    model,
                    indices,
                    weights,
                    labels,
                    validation_rows,
                )
                improved = (
                    accuracy > best_accuracy + 1e-10
                    or (
                        abs(accuracy - best_accuracy) <= 1e-10
                        and validation_loss < best_loss
                    )
                )
                if improved:
                    best_accuracy = accuracy
                    best_loss = validation_loss
                    best_epoch = epoch + 1
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if stale_epochs >= 4 and epoch >= 7:
                    break

        model.eval()
        if validation_rows is None:
            best_epoch = max(1, completed_epochs)
        return model, best_epoch

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4070.0
        torch.set_num_threads(1)
        self._seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.models = []
        labels_np = np.asarray(y_train, dtype=np.int64)
        n = len(labels_np)
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,
            token_pattern=None,
            preprocessor=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_features=240000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self.vectorizer.fit_transform(X_train).tocsr()
        packed_indices, packed_weights = self._pack(matrix)
        indices = torch.as_tensor(
            packed_indices, dtype=torch.int32, device=self.device
        )
        weights = torch.as_tensor(
            packed_weights, dtype=torch.float32, device=self.device
        )
        labels = torch.as_tensor(
            labels_np, dtype=torch.long, device=self.device
        )
        del packed_indices, packed_weights

        all_rows = np.arange(n, dtype=np.int64)
        train_rows_np, validation_rows_np = train_test_split(
            all_rows,
            test_size=0.05,
            random_state=seed,
            stratify=labels_np,
        )
        train_rows = torch.as_tensor(
            train_rows_np, dtype=torch.long, device=self.device
        )
        validation_rows = torch.as_tensor(
            validation_rows_np, dtype=torch.long, device=self.device
        )

        initial_scores = self._initial_scores(
            matrix, labels_np, train_rows_np
        )
        remaining = max(1.0, deadline - time.monotonic())
        probe_deadline = time.monotonic() + min(
            1000.0, remaining * 0.28
        )
        probe, selected_epochs = self._train(
            initial_scores,
            indices,
            weights,
            labels,
            train_rows,
            validation_rows,
            seed,
            24,
            probe_deadline,
        )
        del probe, initial_scores

        initial_scores = self._initial_scores(
            matrix, labels_np, all_rows
        )
        del matrix
        all_rows_tensor = torch.as_tensor(
            all_rows, dtype=torch.long, device=self.device
        )
        selected_epochs = max(5, min(24, selected_epochs))

        for member in range(2):
            now = time.monotonic()
            if member > 0 and deadline - now < 20.0:
                break
            member_deadline = (
                now + (deadline - now) / (2 - member)
            )
            model, _ = self._train(
                initial_scores,
                indices,
                weights,
                labels,
                all_rows_tensor,
                None,
                seed + 1009 * (member + 1),
                selected_epochs,
                member_deadline,
            )
            model = model.cpu().eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append(model)

        del indices, weights, labels, initial_scores
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        torch.set_num_threads(1)
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        if n == 0:
            return result

        width = self.max_features_per_document
        indices = torch.zeros((1, width), dtype=torch.int32)
        weights = torch.zeros((1, width), dtype=torch.float32)
        indices_np = indices.numpy()[0]
        weights_np = weights.numpy()[0]

        for sample in range(n):
            row = self.vectorizer.transform([X[sample]]).tocsr()
            row.sort_indices()
            size = row.nnz
            indices_np.fill(0)
            weights_np.fill(0)
            indices_np[:size] = row.indices + 1
            weights_np[:size] = row.data

            probabilities = torch.zeros(4, dtype=torch.float32)
            for model in self.models:
                logits = model(indices, weights)[0]
                probabilities.add_(torch.softmax(logits, dim=0))
            result[sample] = int(probabilities.argmax().item())

        return result
