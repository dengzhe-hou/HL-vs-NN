import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, n_features, hidden=192):
        super().__init__()
        self.hidden = hidden
        self.features = nn.EmbeddingBag(
            n_features,
            hidden + 4,
            mode="sum",
            include_last_offset=True,
        )
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, 4)
        self.dropout = nn.Dropout(0.40)
        nn.init.normal_(self.features.weight, std=0.025)
        with torch.no_grad():
            self.features.weight[:, hidden:].zero_()
        nn.init.zeros_(self.output.bias)

    def forward(self, indices, offsets, weights):
        if self.training:
            weights = nn.functional.dropout(weights, p=0.12, training=True)
        z = self.features(indices, offsets, per_sample_weights=weights)
        h = nn.functional.gelu(z[:, :self.hidden] + self.bias)
        return self.output(self.dropout(h)) + z[:, self.hidden:]


class Classifier:
    def __init__(self):
        self.model = None

    def _features(self, X, fitting=False):
        texts = [str(text) for text in X]
        if fitting:
            self.words = TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w+\b",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.99,
                max_features=190000,
                sublinear_tf=True,
                dtype=np.float32,
            )
            self.chars = TfidfVectorizer(
                analyzer="char_wb",
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(3, 5),
                min_df=3,
                max_features=60000,
                sublinear_tf=True,
                dtype=np.float32,
            )
            words = self.words.fit_transform(texts)
            chars = self.chars.fit_transform(texts)
        else:
            words = self.words.transform(texts)
            chars = self.chars.transform(texts)
        chars.data *= np.float32(0.55)
        result = sp.hstack((words, chars), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    @staticmethod
    def _tensors(matrix, device):
        indices = torch.as_tensor(
            matrix.indices.astype(np.int64, copy=False), device=device
        )
        offsets = torch.as_tensor(
            matrix.indptr.astype(np.int64, copy=False), device=device
        )
        weights = torch.as_tensor(matrix.data, dtype=torch.float32, device=device)
        return indices, offsets, weights

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @torch.inference_mode()
    def _validate(self, model, matrix, labels, rows, device):
        model.eval()
        correct = 0
        loss_sum = 0.0
        for start in range(0, len(rows), 512):
            chosen = rows[start:start + 512]
            logits = model(*self._tensors(matrix[chosen], device))
            target = torch.as_tensor(
                labels[chosen], dtype=torch.long, device=device
            )
            correct += int((logits.argmax(1) == target).sum().item())
            loss_sum += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct / len(rows), loss_sum / len(rows)

    def _train_epoch(
        self, model, optimizer, matrix, labels, rows,
        device, rng, epoch, schedule_epochs, deadline
    ):
        model.train()
        order = rng.permutation(rows)
        batch_size = 384
        batches = max(1, math.ceil(len(order) / batch_size))

        for step, start in enumerate(range(0, len(order), batch_size)):
            if time.monotonic() >= deadline:
                return False

            progress = epoch + step / batches
            warmup = min(1.0, (progress + 0.08) / 0.8)
            phase = min(1.0, progress / max(1, schedule_epochs))
            lr = 0.0022 * warmup * (
                0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * phase))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            chosen = order[start:start + batch_size]
            batch = self._tensors(matrix[chosen], device)
            target = torch.as_tensor(
                labels[chosen], dtype=torch.long, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batch)
            loss = nn.functional.cross_entropy(
                logits, target, label_smoothing=0.025
            )
            loss.backward()
            optimizer.step()

        return True

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.RandomState(int(seed))
        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        if device.type == "cuda":
            total = torch.cuda.get_device_properties(device).total_memory
            usable = min(36 * 1024 ** 3, total - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(usable / total, device)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        labels = np.asarray(y_train, dtype=np.int64)
        matrix = self._features(X_train, fitting=True)
        rows = np.arange(len(labels))
        train_rows, validation_rows = train_test_split(
            rows,
            test_size=0.05,
            random_state=int(seed),
            stratify=labels,
        )

        max_epochs = 24
        model = _Network(matrix.shape[1]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0022,
            weight_decay=0.01,
            fused=(device.type == "cuda"),
        )

        best_state = None
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        stale = 0
        epoch_times = []

        for epoch in range(max_epochs):
            epoch_started = time.monotonic()
            completed = self._train_epoch(
                model, optimizer, matrix, labels, train_rows,
                device, rng, epoch, max_epochs, deadline - 45.0
            )
            if not completed:
                break

            accuracy, validation_loss = self._validate(
                model, matrix, labels, validation_rows, device
            )
            epoch_times.append(time.monotonic() - epoch_started)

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
                stale = 0
            else:
                stale += 1

            if stale >= 5 and epoch >= 9:
                break

            remaining = deadline - time.monotonic()
            estimated_refit = (
                np.mean(epoch_times[-3:]) * best_epoch / 0.95
            )
            if remaining < estimated_refit * 1.25 + 60.0:
                break

        if best_state is None:
            best_state = self._snapshot(model)

        del optimizer
        model.load_state_dict(best_state)

        remaining = deadline - time.monotonic()
        expected_refit = (
            np.mean(epoch_times[-3:]) * best_epoch / 0.95
            if epoch_times else float("inf")
        )

        if remaining > expected_refit * 1.15 + 45.0:
            del model
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            model = _Network(matrix.shape[1]).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=0.0022,
                weight_decay=0.01,
                fused=(device.type == "cuda"),
            )
            refit_rng = np.random.RandomState(int(seed))
            completed_refit = True

            for epoch in range(best_epoch):
                if not self._train_epoch(
                    model, optimizer, matrix, labels, rows,
                    device, refit_rng, epoch, max_epochs, deadline - 30.0
                ):
                    completed_refit = False
                    break

            del optimizer
            if not completed_refit:
                model.load_state_dict(best_state)

        self.model = model.cpu().eval()
        del best_state, matrix
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")

        torch.set_num_threads(1)
        predictions = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 256):
            matrix = self._features(X[start:start + 256])
            for row in range(matrix.shape[0]):
                left = int(matrix.indptr[row])
                right = int(matrix.indptr[row + 1])
                indices = torch.from_numpy(
                    matrix.indices[left:right].astype(np.int64, copy=False)
                )
                offsets = torch.tensor([0, right - left], dtype=torch.long)
                weights = torch.from_numpy(matrix.data[left:right])
                logits = self.model(indices, offsets, weights)
                predictions[start + row] = int(logits.argmax(dim=1).item())

        return predictions
