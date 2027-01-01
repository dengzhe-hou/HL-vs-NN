import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.utils.parallel import _get_threadpool_controller


class _Network(nn.Module):
    def __init__(self, n_features, hidden=192):
        super().__init__()
        self.hidden = hidden
        self.weight = nn.Parameter(torch.empty(n_features, hidden + 4))
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, 4)
        self.direct_bias = nn.Parameter(torch.zeros(4))
        nn.init.normal_(self.weight, std=0.045)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        z = torch.sparse.mm(x, self.weight)
        h = torch.relu(z[:, :self.hidden] + self.bias)
        h = nn.functional.dropout(h, p=0.35, training=self.training)
        return self.output(h) + z[:, self.hidden:] + self.direct_bias


class Classifier:
    def __init__(self):
        self.word = None
        self.char = None

    def _features(self, texts):
        word = self.word.transform(texts)
        char = self.char.transform(texts)
        char.data *= np.float32(0.65)
        x = sp.hstack((word, char), format="csr", dtype=np.float32)
        normalize(x, norm="l2", copy=False)
        x.sort_indices()
        return x

    def _tensor(self, matrix, training=False):
        matrix = matrix.tocsr()
        counts = np.diff(matrix.indptr)
        rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), counts)
        indices = np.empty((2, matrix.nnz), dtype=np.int64)
        indices[0] = rows
        indices[1] = matrix.indices
        index_tensor = torch.from_numpy(indices).to(self.device)
        values = torch.from_numpy(matrix.data).to(self.device)
        if training:
            keep = torch.rand(values.shape, device=self.device) >= 0.08
            values = values * keep.to(values.dtype) / 0.92
        return torch.sparse_coo_tensor(
            index_tensor,
            values,
            size=matrix.shape,
            device=self.device,
            is_coalesced=True,
        )

    @torch.no_grad()
    def _evaluate(self, model, matrix, labels):
        model.eval()
        losses = 0.0
        correct = 0
        for start in range(0, len(labels), 1024):
            stop = min(start + 1024, len(labels))
            logits = model(self._tensor(matrix[start:stop]))
            target = torch.from_numpy(labels[start:stop]).to(self.device)
            losses += float(
                nn.functional.cross_entropy(logits, target, reduction="sum")
            )
            correct += int((logits.argmax(1) == target).sum())
        return correct / len(labels), losses / len(labels)

    def _train_epoch(self, model, optimizer, matrix, labels, rng, epoch, epochs):
        model.train()
        order = rng.permutation(len(labels))
        batch_size = 512
        n_batches = (len(order) + batch_size - 1) // batch_size

        for batch_number, start in enumerate(range(0, len(order), batch_size)):
            selected = order[start:start + batch_size]
            progress = epoch + batch_number / max(1, n_batches)
            warmup = min(1.0, (progress + 0.10) / 0.7)
            fraction = min(1.0, progress / max(1, epochs))
            lr = 0.0025 * warmup * (
                0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * fraction))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            batch = self._tensor(matrix[selected], training=True)
            target = torch.from_numpy(labels[selected]).to(self.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.025
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    def _new_model(self, n_features, seed):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = _Network(n_features).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0025,
            weight_decay=0.01,
            foreach=False,
        )
        return model, optimizer

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            properties = torch.cuda.get_device_properties(0)
            maximum = min(
                36 * 1024 ** 3,
                max(1, properties.total_memory - 4 * 1024 ** 3),
            )
            torch.cuda.set_per_process_memory_fraction(
                maximum / properties.total_memory, 0
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        if len(texts) == 0 or len(texts) != len(labels):
            raise ValueError("Training texts and labels must be nonempty and aligned.")

        self.word = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=180000,
            sublinear_tf=True,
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
            dtype=np.float32,
        )

        word = self.word.fit_transform(texts)
        char = self.char.fit_transform(texts)
        char.data *= np.float32(0.65)
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        del word, char
        normalize(matrix, norm="l2", copy=False)
        matrix.sort_indices()

        all_indices = np.arange(len(labels))
        train_indices, valid_indices = train_test_split(
            all_indices,
            test_size=0.0625,
            random_state=seed,
            stratify=labels,
        )
        training_matrix = matrix[train_indices]
        validation_matrix = matrix[valid_indices]
        training_labels = labels[train_indices]
        validation_labels = labels[valid_indices]

        maximum_epochs = 24
        model, optimizer = self._new_model(matrix.shape[1], seed)
        rng = np.random.RandomState(seed)
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        stale = 0
        epoch_seconds = []
        completed_epochs = 0

        for epoch in range(maximum_epochs):
            tick = time.monotonic()
            self._train_epoch(
                model,
                optimizer,
                training_matrix,
                training_labels,
                rng,
                epoch,
                maximum_epochs,
            )
            accuracy, validation_loss = self._evaluate(
                model, validation_matrix, validation_labels
            )
            completed_epochs = epoch + 1
            epoch_seconds.append(time.monotonic() - tick)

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
                best_epoch = completed_epochs
                stale = 0
            else:
                stale += 1

            estimate = max(epoch_seconds[-3:])
            remaining = deadline - time.monotonic()
            refit_reserve = (
                best_epoch + 2
            ) * estimate * len(labels) / len(training_labels) * 1.20
            if stale >= 5 or remaining < refit_reserve + estimate * 1.5:
                break

        del optimizer, model
        del training_matrix, validation_matrix
        if self.device == "cuda":
            torch.cuda.empty_cache()

        refit_epochs = max(1, best_epoch)
        model, optimizer = self._new_model(matrix.shape[1], seed)
        rng = np.random.RandomState(seed)
        refit_times = []

        for epoch in range(refit_epochs):
            tick = time.monotonic()
            self._train_epoch(
                model,
                optimizer,
                matrix,
                labels,
                rng,
                epoch,
                maximum_epochs,
            )
            refit_times.append(time.monotonic() - tick)
            if (
                epoch + 1 < refit_epochs
                and time.monotonic() + max(refit_times[-3:]) * 1.15 > deadline
            ):
                break

        model.eval()
        self.hidden = model.hidden
        self.weight = np.ascontiguousarray(
            model.weight.detach().cpu().numpy()
        )
        self.bias = model.bias.detach().cpu().numpy().copy()
        self.output_weight = np.ascontiguousarray(
            model.output.weight.detach().cpu().numpy().T
        )
        self.output_bias = (
            model.output.bias.detach().cpu().numpy()
            + model.direct_bias.detach().cpu().numpy()
        ).copy()
        self.selected_epochs_ = best_epoch
        self.trained_epochs_ = len(refit_times)
        self.validation_accuracy_ = best_accuracy

        del model, optimizer, matrix
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        predictions = np.empty(len(texts), dtype=np.int64)
        for start in range(0, len(texts), 256):
            stop = min(start + 256, len(texts))
            matrix = self._features(texts[start:stop])
            activations = matrix.dot(self.weight)
            for offset in range(stop - start):
                row = activations[offset]
                hidden = np.maximum(
                    row[:self.hidden] + self.bias, np.float32(0.0)
                )
                logits = (
                    np.dot(hidden, self.output_weight)
                    + self.output_bias
                    + row[self.hidden:]
                )
                predictions[start + offset] = int(np.argmax(logits))
        return predictions
