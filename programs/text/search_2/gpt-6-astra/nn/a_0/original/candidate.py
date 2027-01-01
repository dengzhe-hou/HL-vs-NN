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
    def __init__(self, n_features, prior, hidden=224):
        super().__init__()
        self.hidden = hidden
        self.weight = nn.Parameter(torch.empty(n_features, hidden + 4))
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, 4)
        self.direct_bias = nn.Parameter(torch.zeros(4))
        self.register_buffer("prior", torch.from_numpy(prior))
        self.prior_scale = nn.Parameter(torch.full((4,), 0.25))
        nn.init.normal_(self.weight[:, :hidden], std=0.035)
        nn.init.zeros_(self.weight[:, hidden:])
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        z = torch.sparse.mm(x, self.weight)
        h = nn.functional.gelu(z[:, :self.hidden] + self.bias)
        h = nn.functional.dropout(h, p=0.40, training=self.training)
        prior_logits = torch.sparse.mm(x, self.prior)
        return (
            self.output(h)
            + z[:, self.hidden:]
            + self.direct_bias
            + prior_logits * self.prior_scale
        )


class Classifier:
    def __init__(self):
        self.word = None
        self.char = None

    def _features(self, texts):
        word = self.word.transform(texts)
        char = self.char.transform(texts)
        char.data *= np.float32(0.55)
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        normalize(matrix, norm="l2", copy=False)
        matrix.sort_indices()
        return matrix

    def _tensor(self, matrix, training=False):
        matrix = matrix.tocsr()
        counts = np.diff(matrix.indptr)
        indices = np.empty((2, matrix.nnz), dtype=np.int64)
        indices[0] = np.repeat(
            np.arange(matrix.shape[0], dtype=np.int64), counts
        )
        indices[1] = matrix.indices
        indices = torch.from_numpy(indices).to(self.device)
        values = torch.from_numpy(matrix.data).to(self.device)
        if training:
            mask = torch.rand(values.shape, device=self.device) >= 0.10
            values = values * mask.to(values.dtype) / 0.90
        return torch.sparse_coo_tensor(
            indices,
            values,
            size=matrix.shape,
            device=self.device,
            is_coalesced=True,
        )

    def _prior(self, matrix, labels):
        frequencies = np.empty((matrix.shape[1], 4), dtype=np.float32)
        for label in range(4):
            rows = matrix[labels == label]
            frequencies[:, label] = np.bincount(
                rows.indices, minlength=matrix.shape[1]
            )
        total = frequencies.sum(axis=1, dtype=np.float64)
        result = np.empty_like(frequencies)
        for label in range(4):
            positive = frequencies[:, label].astype(np.float64) + 1.0
            negative = total - frequencies[:, label] + 1.0
            positive /= positive.sum()
            negative /= negative.sum()
            result[:, label] = np.clip(
                np.log(positive) - np.log(negative), -4.0, 4.0
            )
        return np.ascontiguousarray(result)

    def _new_model(self, n_features, prior, seed):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = _Network(n_features, prior).to(self.device)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [model.weight, model.output.weight],
                    "weight_decay": 0.015,
                },
                {
                    "params": [
                        model.bias,
                        model.output.bias,
                        model.direct_bias,
                        model.prior_scale,
                    ],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.002,
            foreach=False,
        )
        return model, optimizer

    def _train_epoch(
        self, model, optimizer, matrix, labels, rng, epoch, deadline
    ):
        model.train()
        order = rng.permutation(len(labels))
        batch_size = 512
        batches = (len(order) + batch_size - 1) // batch_size
        steps = 0

        for batch_number, start in enumerate(range(0, len(order), batch_size)):
            if time.monotonic() >= deadline:
                return False, steps
            selected = order[start:start + batch_size]
            progress = epoch + batch_number / max(1, batches)
            warmup = min(1.0, (progress + 0.15) / 0.75)
            decay = 0.18 + 0.82 * 0.5 * (
                1.0 + math.cos(math.pi * min(progress / 24.0, 1.0))
            )
            learning_rate = 0.002 * warmup * decay
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            batch = self._tensor(matrix[selected], training=True)
            target = torch.from_numpy(labels[selected]).to(self.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.015
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            steps += 1

        if self.device == "cuda":
            torch.cuda.synchronize()
        return True, steps

    @torch.no_grad()
    def _evaluate(self, model, matrix, labels):
        model.eval()
        correct = 0
        total_loss = 0.0
        for start in range(0, len(labels), 768):
            stop = min(start + 768, len(labels))
            logits = model(self._tensor(matrix[start:stop]))
            target = torch.from_numpy(labels[start:stop]).to(self.device)
            correct += int((logits.argmax(dim=1) == target).sum().item())
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct / len(labels), total_loss / len(labels)

    @staticmethod
    def _snapshot(model):
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

    def _export(self, model):
        model.eval()
        self.hidden = model.hidden
        self.weight = model.weight.detach().cpu().numpy().copy()
        prior = model.prior.detach().cpu().numpy()
        scale = model.prior_scale.detach().cpu().numpy()
        self.weight[:, self.hidden:] += prior * scale
        self.weight = np.ascontiguousarray(self.weight)
        self.bias = model.bias.detach().cpu().numpy().copy()
        self.output_weight = np.ascontiguousarray(
            model.output.weight.detach().cpu().numpy().T
        )
        self.output_bias = (
            model.output.bias.detach().cpu().numpy()
            + model.direct_bias.detach().cpu().numpy()
        ).copy()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4080.0
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cuda":
            properties = torch.cuda.get_device_properties(0)
            allowed = min(
                36 * 1024 ** 3,
                properties.total_memory - 4 * 1024 ** 3,
            )
            if allowed <= 0:
                raise RuntimeError("Insufficient GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                allowed / properties.total_memory, 0
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        if (
            texts.ndim != 1
            or labels.ndim != 1
            or len(texts) == 0
            or len(texts) != len(labels)
        ):
            raise ValueError("Expected aligned, nonempty one-dimensional arrays.")
        if np.any(labels < 0) or np.any(labels > 3):
            raise ValueError("Labels must be integers from 0 through 3.")

        self.word = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=220000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.char = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=90000,
            sublinear_tf=True,
            dtype=np.float32,
        )

        word = self.word.fit_transform(texts)
        char = self.char.fit_transform(texts)
        char.data *= np.float32(0.55)
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        del word, char
        normalize(matrix, norm="l2", copy=False)
        matrix.sort_indices()

        train_indices, valid_indices = train_test_split(
            np.arange(len(labels)),
            test_size=0.0625,
            random_state=seed,
            stratify=labels,
        )
        training_matrix = matrix[train_indices]
        validation_matrix = matrix[valid_indices]
        training_labels = labels[train_indices]
        validation_labels = labels[valid_indices]
        prior = self._prior(training_matrix, training_labels)

        model, optimizer = self._new_model(matrix.shape[1], prior, seed)
        del prior
        rng = np.random.RandomState(seed)
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        best_state = None
        stale = 0
        epoch_times = []

        for epoch in range(24):
            tick = time.monotonic()
            completed, steps = self._train_epoch(
                model,
                optimizer,
                training_matrix,
                training_labels,
                rng,
                epoch,
                deadline - 60.0,
            )
            if not completed:
                break

            accuracy, validation_loss = self._evaluate(
                model, validation_matrix, validation_labels
            )
            epoch_times.append(time.monotonic() - tick)
            if (
                accuracy > best_accuracy
                or (accuracy == best_accuracy and validation_loss < best_loss)
            ):
                best_accuracy = accuracy
                best_loss = validation_loss
                best_epoch = epoch + 1
                best_state = self._snapshot(model)
                stale = 0
            else:
                stale += 1

            estimate = max(epoch_times[-3:])
            remaining = deadline - time.monotonic()
            refit_reserve = (
                (best_epoch + 2)
                * estimate
                * len(labels)
                / len(training_labels)
                * 1.20
                + 45.0
            )
            if stale >= 5 or remaining < refit_reserve + 1.5 * estimate:
                break

        self.selected_epochs_ = best_epoch
        self.validation_accuracy_ = best_accuracy
        self.validation_loss_ = best_loss

        del optimizer, training_matrix, validation_matrix
        if best_state is not None:
            model.load_state_dict(best_state)
        del best_state
        self._export(model)
        del model
        if self.device == "cuda":
            torch.cuda.empty_cache()

        remaining = deadline - time.monotonic()
        estimated_epoch = (
            max(epoch_times[-3:]) * len(labels) / len(training_labels)
            if epoch_times
            else float("inf")
        )
        self.trained_epochs_ = 0
        self.refit_complete_ = False

        if remaining >= estimated_epoch * 1.25 + 45.0:
            full_prior = self._prior(matrix, labels)
            model, optimizer = self._new_model(
                matrix.shape[1], full_prior, seed
            )
            del full_prior
            rng = np.random.RandomState(seed)
            refit_times = []
            completed_epochs = 0

            for epoch in range(best_epoch):
                tick = time.monotonic()
                completed, steps = self._train_epoch(
                    model,
                    optimizer,
                    matrix,
                    labels,
                    rng,
                    epoch,
                    deadline - 25.0,
                )
                if not completed:
                    break
                completed_epochs += 1
                refit_times.append(time.monotonic() - tick)
                if (
                    epoch + 1 < best_epoch
                    and time.monotonic()
                    + max(refit_times[-3:]) * 1.15
                    + 25.0
                    >= deadline
                ):
                    break

            if completed_epochs > 0:
                self._export(model)
                self.trained_epochs_ = completed_epochs
                self.refit_complete_ = completed_epochs == best_epoch
            del model, optimizer

        del matrix
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        if texts.ndim != 1:
            raise ValueError("Expected a one-dimensional array of strings.")

        predictions = np.empty(len(texts), dtype=np.int64)
        for start in range(0, len(texts), 256):
            stop = min(start + 256, len(texts))
            matrix = self._features(texts[start:stop])
            activations = matrix.dot(self.weight)

            for offset in range(stop - start):
                row = activations[offset]
                hidden = torch.from_numpy(
                    np.ascontiguousarray(row[:self.hidden] + self.bias)
                )
                hidden = nn.functional.gelu(hidden).numpy()
                logits = (
                    np.dot(hidden, self.output_weight)
                    + self.output_bias
                    + row[self.hidden:]
                )
                predictions[start + offset] = int(np.argmax(logits))

        return predictions
