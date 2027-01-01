import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


class _Features:
    def _numeric(self, X):
        a = np.asarray(X[:, :10], dtype=np.float32)
        horizontal = a[:, 3]
        vertical = a[:, 4]
        aspect = a[:, 1] * np.float32(math.pi / 180.0)
        extra = np.column_stack((
            np.sin(aspect),
            np.cos(aspect),
            np.hypot(horizontal, vertical),
            np.arctan2(vertical, np.maximum(horizontal, np.float32(1.0))),
        )).astype(np.float32)
        return np.concatenate((a, extra), axis=1)

    def fit(self, X):
        a = self._numeric(X)
        self.mean = a.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = a.std(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = np.maximum(self.scale, np.float32(1e-4))
        self.knots = []
        for j in range(a.shape[1]):
            k = np.unique(
                np.quantile(a[:, j], np.linspace(0.0, 1.0, 33))
                .astype(np.float32)
            )
            self.knots.append(k)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        a = self._numeric(X)
        parts = [
            np.clip((a - self.mean) / self.scale, -8.0, 8.0),
            X[:, 10:54],
        ]
        for j, k in enumerate(self.knots):
            if len(k) > 1:
                encoded = (a[:, j:j + 1] - k[:-1]) / (k[1:] - k[:-1])
                parts.append(np.clip(encoded, 0.0, 1.0) - np.float32(0.5))
        return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.fc1(self.norm(x))
        z = self.dropout(F.silu(z))
        z = self.fc2(z)
        return x + self.dropout(z) * 0.5


class _Network(nn.Module):
    def __init__(self, input_dim, dropout):
        super().__init__()
        width = 256
        self.input = nn.Linear(input_dim, width)
        self.blocks = nn.ModuleList([
            _Block(width, dropout),
            _Block(width, dropout),
            _Block(width, dropout),
        ])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        x = F.silu(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.output(F.silu(self.norm(x)))


class Classifier:
    def __init__(self):
        self.models = []
        self.encoder = None

    def _seed(self, seed):
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    def _lr(self, epoch, epochs):
        warmup = 5
        if epoch < warmup:
            return 0.0015 * (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup - 1)
        return 0.000025 + 0.5 * (0.0015 - 0.000025) * (
            1.0 + math.cos(math.pi * min(1.0, progress))
        )

    @torch.no_grad()
    def _evaluate(self, model, x, y):
        model.eval()
        correct = torch.zeros((), device=self.device)
        total_loss = torch.zeros((), device=self.device)
        for start in range(0, len(y), 1024):
            logits = model(x[start:start + 1024])
            labels = y[start:start + 1024]
            correct += (logits.argmax(dim=1) == labels).sum()
            total_loss += F.cross_entropy(logits, labels, reduction="sum")
        return float(correct.item()) / len(y), float(total_loss.item()) / len(y)

    def _train(self, x, y, seed, dropout, epochs, deadline, validation=None):
        self._seed(seed)
        model = _Network(x.shape[1], dropout).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0015, weight_decay=0.00015
        )
        best_state = None
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        stale = 0
        completed = 0
        epoch_duration = 0.0

        for epoch in range(epochs):
            now = time.monotonic()
            if completed and now + max(1.0, epoch_duration * 1.15) >= deadline:
                break
            epoch_start = now
            model.train()
            lr = self._lr(epoch, epochs)
            for group in optimizer.param_groups:
                group["lr"] = lr

            order = torch.randperm(len(y), device=self.device)
            for indices in order.split(256):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = F.cross_entropy(
                    logits, y[indices], label_smoothing=0.01
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            completed = epoch + 1
            if validation is not None:
                accuracy, val_loss = self._evaluate(model, *validation)
                improved = (
                    accuracy > best_accuracy + 1e-12
                    or (
                        abs(accuracy - best_accuracy) <= 1e-12
                        and val_loss < best_loss
                    )
                )
                if improved:
                    best_accuracy = accuracy
                    best_loss = val_loss
                    best_epoch = completed
                    best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
            elif self.device.type == "cuda":
                torch.cuda.synchronize()

            epoch_duration = time.monotonic() - epoch_start
            if validation is not None and completed >= 140 and stale >= 70:
                break

        if validation is not None and best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model, best_epoch if validation is not None else completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            allowance = min(36 * 1024 ** 3, total_memory - 4 * 1024 ** 3)
            if allowance <= 0:
                raise RuntimeError("Insufficient GPU memory for the required reserve.")
            torch.cuda.set_per_process_memory_fraction(
                allowance / total_memory, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != 54 or len(X) != len(y):
            raise ValueError("Expected X with shape (N, 54) and matching labels.")
        if y.ndim != 1 or len(y) == 0 or np.any((y < 0) | (y > 6)):
            raise ValueError("Expected nonempty integer labels in 0..6.")

        self.models = []
        indices = np.arange(len(y))
        counts = np.bincount(y, minlength=7)
        present_counts = counts[counts > 0]
        stratify = y if present_counts.min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.16,
            random_state=int(seed),
            stratify=stratify,
        )

        validation_encoder = _Features().fit(X[train_indices])
        encoded = validation_encoder.transform(X)
        tx = torch.as_tensor(encoded[train_indices], device=self.device)
        ty = torch.as_tensor(y[train_indices], device=self.device)
        vx = torch.as_tensor(encoded[valid_indices], device=self.device)
        vy = torch.as_tensor(y[valid_indices], device=self.device)

        validation_deadline = min(deadline - 120.0, started + 1050.0)
        validation_model, selected_epochs = self._train(
            tx, ty, int(seed), 0.12, 360, validation_deadline, (vx, vy)
        )
        fallback_model = validation_model.cpu().eval()
        del validation_model, tx, ty, vx, vy, encoded

        self.encoder = _Features().fit(X)
        full_x = torch.as_tensor(
            self.encoder.transform(X), device=self.device
        )
        full_y = torch.as_tensor(y, device=self.device)
        final_epochs = max(60, min(360, selected_epochs))

        for member, dropout in enumerate((0.10, 0.14, 0.08)):
            remaining = deadline - time.monotonic()
            if remaining < 15.0:
                break
            member_deadline = time.monotonic() + remaining / (3 - member)
            model, completed = self._train(
                full_x,
                full_y,
                int(seed) + 1009 * (member + 1),
                dropout,
                final_epochs,
                member_deadline,
            )
            if completed:
                self.models.append(model.cpu().eval())
            del model

        del full_x, full_y
        if not self.models:
            self.encoder = validation_encoder
            self.models = [fallback_model]
        del fallback_model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("Expected X with shape (N, 54).")
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        features = torch.from_numpy(self.encoder.transform(X))
        result = np.empty(len(X), dtype=np.int64)

        # Fixed one-row execution makes predictions independent of batch
        # size, position, and ordering.
        for i in range(len(X)):
            row = features[i:i + 1]
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[i] = int(probabilities.argmax(dim=1).item())
        return result
