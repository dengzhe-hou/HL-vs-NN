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
        self.evidence_hidden = nn.Linear(4, hidden, bias=False)
        self.output = nn.Linear(hidden, 4)
        self.evidence_output = nn.Linear(4, 4, bias=False)
        self.direct_bias = nn.Parameter(torch.zeros(4))

        nn.init.normal_(self.weight[:, :hidden], std=0.035)
        nn.init.zeros_(self.weight[:, hidden:])
        nn.init.normal_(self.evidence_hidden.weight, std=0.025)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.evidence_output.weight.copy_(torch.eye(4))

    def forward(self, x, evidence):
        z = torch.sparse.mm(x, self.weight)
        h = torch.relu(
            z[:, :self.hidden] + self.bias + self.evidence_hidden(evidence)
        )
        h = nn.functional.dropout(h, p=0.40, training=self.training)
        return (
            self.output(h)
            + z[:, self.hidden:]
            + self.evidence_output(evidence)
            + self.direct_bias
        )


class Classifier:
    def __init__(self):
        self.word = None
        self.char = None
        self.title = None

    @staticmethod
    def _titles(texts):
        return [" ".join(text.split()[:12]) for text in texts]

    def _features(self, texts, fit=False):
        if fit:
            word = self.word.fit_transform(texts)
            char = self.char.fit_transform(texts)
            title = self.title.fit_transform(self._titles(texts))
        else:
            word = self.word.transform(texts)
            char = self.char.transform(texts)
            title = self.title.transform(self._titles(texts))

        char.data *= np.float32(0.60)
        title.data *= np.float32(0.40)
        matrix = sp.hstack(
            (word, char, title), format="csr", dtype=np.float32
        )
        normalize(matrix, norm="l2", copy=False)
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _ratios(matrix, labels):
        n_features = matrix.shape[1]
        counts = np.empty((4, n_features), dtype=np.float32)
        for label in range(4):
            subset = matrix[labels == label].copy()
            subset.data.fill(1.0)
            counts[label] = np.asarray(subset.sum(axis=0)).ravel()

        total = counts.sum(axis=0)
        ratios = np.empty((n_features, 4), dtype=np.float32)
        for label in range(4):
            positive = counts[label] + np.float32(1.0)
            negative = total - counts[label] + np.float32(1.0)
            positive /= positive.sum(dtype=np.float64)
            negative /= negative.sum(dtype=np.float64)
            ratios[:, label] = np.log(positive) - np.log(negative)

        ratios -= ratios.mean(axis=1, keepdims=True)
        np.clip(ratios, -5.0, 5.0, out=ratios)
        ratios *= np.float32(0.25)
        return np.ascontiguousarray(ratios)

    def _tensor(self, matrix, training=False):
        counts = np.diff(matrix.indptr)
        indices = np.empty((2, matrix.nnz), dtype=np.int64)
        indices[0] = np.repeat(
            np.arange(matrix.shape[0], dtype=np.int64), counts
        )
        indices[1] = matrix.indices
        indices = torch.from_numpy(indices).to(self.device)
        values = torch.from_numpy(matrix.data).to(self.device)
        if training:
            keep = torch.rand(values.shape, device=self.device) >= 0.06
            values = values * keep.to(values.dtype) / 0.94
        return torch.sparse_coo_tensor(
            indices,
            values,
            size=matrix.shape,
            device=self.device,
            is_coalesced=True,
        )

    def _new_model(self, n_features, seed):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = _Network(n_features).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0022,
            weight_decay=0.012,
            foreach=False,
        )
        return model, optimizer

    def _train_epoch(
        self, model, optimizer, matrix, evidence, labels, rng,
        epoch, schedule_epochs, deadline
    ):
        model.train()
        order = rng.permutation(len(labels))
        batch_size = 512
        batches = (len(order) + batch_size - 1) // batch_size

        for batch_number, start in enumerate(range(0, len(order), batch_size)):
            if time.monotonic() >= deadline:
                return False

            selected = order[start:start + batch_size]
            progress = epoch + batch_number / max(1, batches)
            warmup = min(1.0, (progress + 0.12) / 0.65)
            fraction = min(1.0, progress / schedule_epochs)
            lr = 0.0022 * warmup * (
                0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * fraction))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            batch = self._tensor(matrix[selected], training=True)
            auxiliary = torch.from_numpy(evidence[selected]).to(self.device)
            target = torch.from_numpy(labels[selected]).to(self.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch, auxiliary)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.015
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        return True

    @torch.no_grad()
    def _evaluate(self, model, matrix, evidence, labels):
        model.eval()
        loss_sum = 0.0
        correct = 0
        for start in range(0, len(labels), 1024):
            stop = min(start + 1024, len(labels))
            auxiliary = torch.from_numpy(evidence[start:stop]).to(self.device)
            logits = model(self._tensor(matrix[start:stop]), auxiliary)
            target = torch.from_numpy(labels[start:stop]).to(self.device)
            loss_sum += float(
                nn.functional.cross_entropy(logits, target, reduction="sum")
            )
            correct += int((logits.argmax(1) == target).sum())
        return correct / len(labels), loss_sum / len(labels)

    @staticmethod
    def _snapshot(model):
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.state_dict().items()
        }

    def _export(self, model, ratios):
        self.ratios = ratios
        self.hidden = model.hidden
        self.weight = np.ascontiguousarray(
            model.weight.detach().cpu().numpy()
        )
        self.bias = model.bias.detach().cpu().numpy().copy()
        self.evidence_hidden = np.ascontiguousarray(
            model.evidence_hidden.weight.detach().cpu().numpy().T
        )
        self.evidence_output = np.ascontiguousarray(
            model.evidence_output.weight.detach().cpu().numpy().T
        )
        self.output_weight = np.ascontiguousarray(
            model.output.weight.detach().cpu().numpy().T
        )
        self.output_bias = (
            model.output.bias.detach().cpu().numpy()
            + model.direct_bias.detach().cpu().numpy()
        ).copy()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cuda":
            properties = torch.cuda.get_device_properties(0)
            maximum = min(
                36 * 1024 ** 3,
                properties.total_memory - 4 * 1024 ** 3,
            )
            torch.cuda.set_per_process_memory_fraction(
                maximum / properties.total_memory, 0
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        if not len(texts) or len(texts) != len(labels):
            raise ValueError("Training texts and labels must be nonempty and aligned.")

        self.word = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=200000,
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
        self.title = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=3,
            max_features=35000,
            sublinear_tf=True,
            dtype=np.float32,
        )

        matrix = self._features(texts, fit=True)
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

        ratios = self._ratios(training_matrix, training_labels)
        training_evidence = np.asarray(training_matrix.dot(ratios))
        validation_evidence = np.asarray(validation_matrix.dot(ratios))

        maximum_epochs = 22
        model, optimizer = self._new_model(matrix.shape[1], seed)
        rng = np.random.RandomState(seed)
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        stale = 0
        epoch_times = []

        for epoch in range(maximum_epochs):
            tick = time.monotonic()
            completed = self._train_epoch(
                model, optimizer, training_matrix, training_evidence,
                training_labels, rng, epoch, maximum_epochs, deadline
            )
            if not completed:
                break

            accuracy, validation_loss = self._evaluate(
                model, validation_matrix, validation_evidence, validation_labels
            )
            epoch_times.append(time.monotonic() - tick)
            improved = (
                accuracy > best_accuracy
                or (accuracy == best_accuracy and validation_loss < best_loss)
            )
            if improved:
                best_accuracy = accuracy
                best_loss = validation_loss
                best_epoch = epoch + 1
                best_state = self._snapshot(model)
                stale = 0
            else:
                stale += 1

            estimate = max(epoch_times[-3:])
            reserve = (
                (best_epoch + 1)
                * estimate
                * len(labels) / len(training_labels)
                * 1.25
                + 45.0
            )
            if stale >= 5 or time.monotonic() + reserve + estimate > deadline:
                break

        self.selected_epochs_ = best_epoch
        self.validation_accuracy_ = best_accuracy
        self.trained_epochs_ = 0
        self.refit_complete_ = False

        if best_state is None:
            self._export(model, ratios)
            del optimizer, model
            if self.device == "cuda":
                torch.cuda.empty_cache()
            return self

        model.load_state_dict(best_state)
        estimate = max(epoch_times[-3:])
        refit_estimate = (
            best_epoch * estimate * len(labels) / len(training_labels) * 1.15
            + 30.0
        )

        if time.monotonic() + refit_estimate >= deadline:
            self._export(model, ratios)
            del optimizer, model, best_state
            if self.device == "cuda":
                torch.cuda.empty_cache()
            return self

        del optimizer, model
        del training_matrix, validation_matrix
        del training_evidence, validation_evidence
        if self.device == "cuda":
            torch.cuda.empty_cache()

        full_ratios = self._ratios(matrix, labels)
        full_evidence = np.asarray(matrix.dot(full_ratios))
        model, optimizer = self._new_model(matrix.shape[1], seed)
        rng = np.random.RandomState(seed)

        for epoch in range(best_epoch):
            completed = self._train_epoch(
                model, optimizer, matrix, full_evidence, labels,
                rng, epoch, maximum_epochs, deadline
            )
            if not completed:
                break
            self.trained_epochs_ += 1

        self.refit_complete_ = self.trained_epochs_ == best_epoch
        if self.refit_complete_:
            self._export(model, full_ratios)
        else:
            model.load_state_dict(best_state)
            self._export(model, ratios)

        del optimizer, model, best_state, matrix, full_evidence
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
            evidence = matrix.dot(self.ratios)

            for offset in range(stop - start):
                row = activations[offset]
                auxiliary = evidence[offset]
                hidden = np.maximum(
                    row[:self.hidden]
                    + self.bias
                    + np.dot(auxiliary, self.evidence_hidden),
                    np.float32(0.0),
                )
                logits = (
                    np.dot(hidden, self.output_weight)
                    + row[self.hidden:]
                    + np.dot(auxiliary, self.evidence_output)
                    + self.output_bias
                )
                predictions[start + offset] = int(np.argmax(logits))

        return predictions
