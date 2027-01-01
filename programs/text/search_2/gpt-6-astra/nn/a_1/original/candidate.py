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
        nn.init.normal_(self.weight, std=0.035)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, indices, offsets, values):
        if self.training:
            values = nn.functional.dropout(values, p=0.10, training=True)
        z = nn.functional.embedding_bag(
            indices,
            self.weight,
            offsets,
            mode="sum",
            per_sample_weights=values,
            include_last_offset=True,
        )
        hidden = torch.relu(z[:, :self.hidden] + self.bias)
        hidden = nn.functional.dropout(
            hidden, p=0.40, training=self.training
        )
        return self.output(hidden) + z[:, self.hidden:] + self.direct_bias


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

    def _batch(self, matrix):
        return (
            torch.as_tensor(
                matrix.indices.astype(np.int64, copy=False),
                device=self.device,
            ),
            torch.as_tensor(
                matrix.indptr.astype(np.int64, copy=False),
                device=self.device,
            ),
            torch.as_tensor(matrix.data, device=self.device),
        )

    def _initialize_direct(self, model, matrix, labels):
        counts = np.empty((4, matrix.shape[1]), dtype=np.float64)
        class_sizes = np.bincount(labels, minlength=4).astype(np.float64)
        for label in range(4):
            counts[label] = np.asarray(
                matrix[labels == label].sum(axis=0)
            ).ravel()

        total = counts.sum(axis=0)
        alpha = 0.5
        ratios = np.empty_like(counts)
        for label in range(4):
            positive = counts[label] + alpha
            negative = total - counts[label] + alpha
            positive /= positive.sum()
            negative /= negative.sum()
            ratios[label] = np.log(positive) - np.log(negative)

        ratios -= ratios.mean(axis=0, keepdims=True)
        ratios = np.clip(ratios, -5.0, 5.0)
        prior = np.log((class_sizes + 1.0) / (len(labels) + 4.0))
        prior -= prior.mean()

        with torch.no_grad():
            model.weight[:, model.hidden:].copy_(
                torch.as_tensor(
                    (0.20 * ratios.T).astype(np.float32),
                    device=self.device,
                )
            )
            model.direct_bias.copy_(
                torch.as_tensor(
                    prior.astype(np.float32), device=self.device
                )
            )

    def _new_model(self, matrix, labels, seed):
        torch.manual_seed(int(seed))
        if self.device == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        model = _Network(matrix.shape[1]).to(self.device)
        self._initialize_direct(model, matrix, labels)

        optimizer = torch.optim.AdamW(
            [
                {"params": [model.weight], "weight_decay": 0.015},
                {"params": [model.output.weight], "weight_decay": 0.01},
                {
                    "params": [
                        model.bias,
                        model.output.bias,
                        model.direct_bias,
                    ],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.002,
            foreach=False,
        )
        return model, optimizer

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    @torch.no_grad()
    def _update_average(model, average, epoch):
        if average is None:
            return {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        decay = 0.0 if epoch < 2 else 0.60
        for name, value in model.state_dict().items():
            average[name].mul_(decay).add_(value, alpha=1.0 - decay)
        return average

    @torch.no_grad()
    def _evaluate(self, model, matrix, labels):
        model.eval()
        correct = 0
        total_loss = 0.0
        for start in range(0, len(labels), 768):
            stop = min(start + 768, len(labels))
            logits = model(*self._batch(matrix[start:stop]))
            target = torch.as_tensor(
                labels[start:stop], device=self.device
            )
            correct += int((logits.argmax(dim=1) == target).sum().item())
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct / len(labels), total_loss / len(labels)

    def _train_epoch(
        self, model, optimizer, matrix, labels, rng, epoch, deadline
    ):
        model.train()
        order = rng.permutation(len(labels))
        batch_size = 512
        n_batches = (len(order) + batch_size - 1) // batch_size
        completed = 0

        for batch_number, start in enumerate(range(0, len(order), batch_size)):
            if time.monotonic() >= deadline:
                break
            progress = epoch + batch_number / max(1, n_batches)
            warmup = min(1.0, (progress + 0.08) / 0.65)
            fraction = min(1.0, progress / 24.0)
            lr = 0.002 * warmup * (
                0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * fraction))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            selected = order[start:start + batch_size]
            inputs = self._batch(matrix[selected])
            target = torch.as_tensor(labels[selected], device=self.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.015
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            completed += 1

        if self.device == "cuda":
            torch.cuda.synchronize()
        return completed == n_batches

    def _export(self, state):
        self.hidden = state["bias"].numel()
        self.weight = np.ascontiguousarray(
            state["weight"].detach().cpu().numpy()
        )
        self.bias = state["bias"].detach().cpu().numpy().copy()
        self.output_weight = np.ascontiguousarray(
            state["output.weight"].detach().cpu().numpy().T
        )
        self.output_bias = (
            state["output.bias"].detach().cpu().numpy()
            + state["direct_bias"].detach().cpu().numpy()
        ).copy()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cuda":
            properties = torch.cuda.get_device_properties(0)
            maximum = min(
                36 * 1024 ** 3,
                properties.total_memory - 4 * 1024 ** 3,
            )
            if maximum <= 0:
                raise RuntimeError("Insufficient GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                maximum / properties.total_memory, 0
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        if texts.ndim != 1 or labels.ndim != 1:
            raise ValueError("Texts and labels must be one-dimensional.")
        if len(texts) == 0 or len(texts) != len(labels):
            raise ValueError("Training texts and labels must be nonempty and aligned.")
        if np.any((labels < 0) | (labels > 3)):
            raise ValueError("Labels must be integers from 0 through 3.")

        self.word = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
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

        training_indices, validation_indices = train_test_split(
            np.arange(len(labels)),
            test_size=0.0625,
            random_state=int(seed),
            stratify=labels,
        )
        training_matrix = matrix[training_indices]
        validation_matrix = matrix[validation_indices]
        training_labels = labels[training_indices]
        validation_labels = labels[validation_indices]

        model, optimizer = self._new_model(
            training_matrix, training_labels, seed
        )
        evaluator = _Network(matrix.shape[1]).to(self.device)
        rng = np.random.RandomState(seed)
        average = None
        best_state = None
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        stale = 0
        epoch_times = []

        for epoch in range(24):
            tick = time.monotonic()
            complete = self._train_epoch(
                model,
                optimizer,
                training_matrix,
                training_labels,
                rng,
                epoch,
                deadline - 30.0,
            )
            if not complete and best_state is not None:
                break

            average = self._update_average(model, average, epoch)
            evaluator.load_state_dict(average)
            accuracy, loss = self._evaluate(
                evaluator, validation_matrix, validation_labels
            )
            epoch_times.append(time.monotonic() - tick)

            if accuracy > best_accuracy or (
                accuracy == best_accuracy and loss < best_loss
            ):
                best_accuracy = accuracy
                best_loss = loss
                best_epoch = epoch + 1
                best_state = self._snapshot(evaluator)
                stale = 0
            else:
                stale += 1

            estimate = max(epoch_times[-3:])
            refit_estimate = (
                (best_epoch + 1)
                * estimate
                * len(labels)
                / len(training_labels)
                * 1.20
            )
            remaining = deadline - time.monotonic()
            if (
                not complete
                or stale >= 5
                or remaining < refit_estimate + 1.5 * estimate + 30.0
            ):
                break

        del optimizer, model, evaluator, average
        del training_matrix, validation_matrix
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self.selected_epochs_ = best_epoch
        self.validation_accuracy_ = best_accuracy
        self.validation_loss_ = best_loss
        self.trained_epochs_ = 0
        self.refit_complete_ = False

        estimate = max(epoch_times[-3:]) if epoch_times else float("inf")
        required = (
            best_epoch
            * estimate
            * len(labels)
            / len(training_labels)
            * 1.10
            + 20.0
        )

        if time.monotonic() + required < deadline:
            model, optimizer = self._new_model(matrix, labels, seed)
            rng = np.random.RandomState(seed)
            average = None

            for epoch in range(best_epoch):
                complete = self._train_epoch(
                    model,
                    optimizer,
                    matrix,
                    labels,
                    rng,
                    epoch,
                    deadline - 15.0,
                )
                if not complete:
                    break
                average = self._update_average(model, average, epoch)
                self.trained_epochs_ = epoch + 1

            if self.trained_epochs_ == best_epoch:
                self._export(average)
                self.refit_complete_ = True
            else:
                self._export(best_state)

            del model, optimizer, average
        else:
            self._export(best_state)

        del best_state, matrix
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        if texts.ndim != 1:
            raise ValueError("Texts must be one-dimensional.")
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
