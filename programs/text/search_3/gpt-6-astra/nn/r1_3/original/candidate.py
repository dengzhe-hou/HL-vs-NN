import time
import math
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class Encoder(nn.Module):
    def __init__(self, vocabulary_size, classes=4, width=160):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            vocabulary_size, width, mode="sum", include_last_offset=True
        )
        self.lexical = nn.EmbeddingBag(
            vocabulary_size, classes, mode="sum", include_last_offset=True
        )
        self.network = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, classes),
        )
        self.bias = nn.Parameter(torch.zeros(classes))
        nn.init.normal_(self.embedding.weight, std=0.025)
        nn.init.zeros_(self.lexical.weight)

    def forward(self, indices, offsets, weights):
        if self.training:
            weights = nn.functional.dropout(weights, p=0.12, training=True)
        hidden = self.embedding(indices, offsets, per_sample_weights=weights)
        direct = self.lexical(indices, offsets, per_sample_weights=weights)
        return self.network(hidden) + direct + self.bias


class Classifier:
    def __init__(self):
        self.model = None

    def _features(self, texts, fit=False):
        if fit:
            word = self.word_vectorizer.fit_transform(texts)
            char = self.char_vectorizer.fit_transform(texts)
        else:
            word = self.word_vectorizer.transform(texts)
            char = self.char_vectorizer.transform(texts)
        char.data *= np.float32(0.55)
        result = sp.hstack((word, char), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    @staticmethod
    def _pack(matrix, device):
        indices = torch.from_numpy(
            matrix.indices.astype(np.int64, copy=False)
        ).to(device)
        offsets = torch.from_numpy(
            matrix.indptr.astype(np.int64, copy=False)
        ).to(device)
        weights = torch.from_numpy(
            matrix.data.astype(np.float32, copy=False)
        ).to(device)
        return indices, offsets, weights

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @torch.no_grad()
    def _evaluate(self, model, matrix, labels):
        model.eval()
        total_loss = 0.0
        correct = 0
        for start in range(0, len(labels), 512):
            stop = min(start + 512, len(labels))
            logits = model(*self._pack(matrix[start:stop], self.device))
            target = torch.as_tensor(
                labels[start:stop], dtype=torch.long, device=self.device
            )
            total_loss += nn.functional.cross_entropy(
                logits, target, reduction="sum"
            ).item()
            correct += (logits.argmax(1) == target).sum().item()
        return correct / len(labels), total_loss / len(labels)

    def _train_epoch(
        self, model, optimizer, matrix, labels, rng, epoch, epochs, deadline
    ):
        model.train()
        order = rng.permutation(len(labels))
        batch_size = 512
        batches = (len(order) + batch_size - 1) // batch_size
        completed = True

        for step, start in enumerate(range(0, len(order), batch_size)):
            if time.monotonic() >= deadline:
                completed = False
                break

            progress = (epoch + step / max(batches, 1)) / max(epochs, 1)
            learning_rate = 0.00015 + 0.00235 * (
                0.5 + 0.5 * math.cos(math.pi * min(progress, 1.0))
            )
            if epoch == 0:
                learning_rate *= min(1.0, 0.2 + step / max(0.2 * batches, 1))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            selected = order[start:start + batch_size]
            inputs = self._pack(matrix[selected], self.device)
            target = torch.as_tensor(
                labels[selected], dtype=torch.long, device=self.device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.025
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allowed_memory = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            torch.cuda.set_per_process_memory_fraction(
                max(0.01, allowed_memory / total_memory), device=0
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        labels = np.asarray(y_train, dtype=np.int64)
        texts = np.asarray(X_train, dtype=object)
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")
        if len(texts) != len(labels):
            raise ValueError("X_train and y_train must have equal lengths.")

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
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
            min_df=3,
            max_features=60000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self._features(texts, fit=True)
        vocabulary_size = matrix.shape[1]

        train_indices, validation_indices = train_test_split(
            np.arange(len(labels)),
            test_size=0.04,
            random_state=seed,
            stratify=labels,
        )
        training_matrix = matrix[train_indices]
        validation_matrix = matrix[validation_indices]
        training_labels = labels[train_indices]
        validation_labels = labels[validation_indices]

        model = Encoder(vocabulary_size).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0025, weight_decay=0.01
        )
        rng = np.random.RandomState(seed)
        remaining = max(0.0, deadline - time.monotonic())
        selection_deadline = time.monotonic() + 0.46 * remaining
        selection_epochs = 18
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        best_state = None
        stale_epochs = 0

        for epoch in range(selection_epochs):
            complete = self._train_epoch(
                model,
                optimizer,
                training_matrix,
                training_labels,
                rng,
                epoch,
                selection_epochs,
                selection_deadline,
            )
            accuracy, validation_loss = self._evaluate(
                model, validation_matrix, validation_labels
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
                best_epoch = epoch + 1
                best_state = self._snapshot(model)
                stale_epochs = 0
            else:
                stale_epochs += 1
            if not complete or stale_epochs >= 5:
                break

        del optimizer, model, training_matrix, validation_matrix

        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = Encoder(vocabulary_size).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0025, weight_decay=0.01
        )
        rng = np.random.RandomState(seed)
        final_epochs = max(4, best_epoch)
        completed_epochs = 0

        for epoch in range(final_epochs):
            complete = self._train_epoch(
                model,
                optimizer,
                matrix,
                labels,
                rng,
                epoch,
                final_epochs,
                deadline,
            )
            if complete:
                completed_epochs += 1
            else:
                break

        if completed_epochs < 2 and best_state is not None:
            model.load_state_dict(best_state)

        del optimizer, matrix, best_state
        self.model = model.to("cpu").eval()
        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        texts = np.asarray(X, dtype=object)
        predictions = np.empty(len(texts), dtype=np.int64)

        # Every sample uses the same single-row computation, independently
        # of its position, surrounding samples, or prediction batch size.
        for start in range(0, len(texts), 128):
            matrix = self._features(texts[start:start + 128])
            indices = torch.from_numpy(
                matrix.indices.astype(np.int64, copy=False)
            )
            weights = torch.from_numpy(matrix.data)
            offsets = torch.zeros(2, dtype=torch.long)
            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                offsets[1] = right - left
                logits = self.model(
                    indices[left:right], offsets, weights[left:right]
                )
                predictions[start + row] = int(logits.argmax(dim=1).item())

        return predictions
