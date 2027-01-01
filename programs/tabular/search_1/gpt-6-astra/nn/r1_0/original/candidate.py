import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = torch.nn.functional.silu(h)
        h = self.dropout(h)
        h = self.fc2(h)
        return x + 0.5 * self.dropout(h)


class _Network(nn.Module):
    def __init__(self, knots, width=256, dropout=0.08):
        super().__init__()
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "inverse_width",
            (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-4).reciprocal(),
        )
        frequencies = torch.logspace(-1.0, 1.0, 8)
        frequencies = frequencies.unsqueeze(0).repeat(10, 1)
        frequencies *= torch.exp(0.15 * torch.randn_like(frequencies))
        self.frequencies = nn.Parameter(frequencies)

        input_width = 54 + 10 * (knots.shape[1] - 1) + 160
        self.input = nn.Linear(input_width, width)
        self.blocks = nn.Sequential(
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, 7),
        )

    def forward(self, x):
        numeric = x[:, :10]
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) * self.inverse_width
        ).clamp(0.0, 1.0)
        phase = numeric.unsqueeze(-1) * self.frequencies * (2.0 * math.pi)
        encoded = torch.cat(
            (
                x,
                piecewise.flatten(1),
                torch.sin(phase).flatten(1),
                torch.cos(phase).flatten(1),
            ),
            dim=1,
        )
        h = torch.nn.functional.silu(self.input(encoded))
        return self.output(self.blocks(h))


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _set_threads():
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    def _statistics(self, x):
        mean = np.zeros(54, dtype=np.float32)
        scale = np.ones(54, dtype=np.float32)
        mean[:10] = np.mean(x[:, :10], axis=0, dtype=np.float64)
        scale[:10] = np.maximum(
            np.std(x[:, :10], axis=0, dtype=np.float64), 1e-5
        )
        return mean, scale

    @staticmethod
    def _transform(x, mean, scale):
        result = np.array(x, dtype=np.float32, copy=True, order="C")
        result -= mean
        result /= scale
        return result

    @staticmethod
    def _knots(x, bins):
        probabilities = np.linspace(0.0, 1.0, bins + 1)
        return torch.from_numpy(
            np.quantile(x[:, :10], probabilities, axis=0).T.astype(
                np.float32, copy=True
            )
        )

    @staticmethod
    @torch.inference_mode()
    def _evaluate(model, x, y):
        model.eval()
        total_loss = 0.0
        correct = 0
        for start in range(0, len(y), 1024):
            logits = model(x[start:start + 1024])
            target = y[start:start + 1024]
            total_loss += torch.nn.functional.cross_entropy(
                logits, target, reduction="sum"
            ).item()
            correct += (logits.argmax(1) == target).sum().item()
        return total_loss / len(y) + 0.7 * (1.0 - correct / len(y))

    def _train(
        self,
        model,
        x,
        y,
        seed,
        epochs,
        deadline,
        validation=None,
        schedule_epochs=None,
    ):
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0015,
            weight_decay=0.012,
        )
        batch_size = 256
        horizon = max(1, schedule_epochs or epochs)
        best_score = float("inf")
        best_epoch = 1
        completed = 0
        n = len(y)

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break

            warmup = min(1.0, (epoch + 1) / 8.0)
            progress = min(1.0, epoch / max(1, horizon - 1))
            learning_rate = (
                0.0015
                * warmup
                * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            model.train()
            permutation = torch.randperm(n, device=self.device)
            complete_epoch = True

            for step, indices in enumerate(permutation.split(batch_size)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    complete_epoch = False
                    break

                xb = x[indices]
                numeric = xb[:, :10]
                numeric = numeric + torch.randn_like(numeric) * 0.003
                xb = torch.cat((numeric, xb[:, 10:]), dim=1)

                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = torch.nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.015
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if not complete_epoch:
                break

            completed = epoch + 1
            if validation is not None and (
                completed == 1 or completed % 4 == 0
            ):
                score = self._evaluate(model, validation[0], validation[1])
                if score < best_score - 0.0001:
                    best_score = score
                    best_epoch = completed
                elif completed >= 160 and completed - best_epoch >= 100:
                    break

        model.eval()
        return best_epoch if validation is not None else max(1, completed)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._set_threads()
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x_raw = np.asarray(X_train, dtype=np.float32)
        y_raw = np.asarray(y_train, dtype=np.int64)
        if x_raw.ndim != 2 or x_raw.shape[1] != 54:
            raise ValueError("X_train must have shape (N, 54).")
        if y_raw.ndim != 1 or len(y_raw) != len(x_raw) or len(y_raw) == 0:
            raise ValueError("y_train must be a nonempty vector matching X_train.")
        if np.min(y_raw) < 0 or np.max(y_raw) > 6:
            raise ValueError("Labels must be integers from 0 through 6.")

        self.models = []
        classes, counts = np.unique(y_raw, return_counts=True)
        self.constant_label = int(classes[0]) if len(classes) == 1 else None
        if self.constant_label is not None:
            return self

        all_indices = np.arange(len(y_raw))
        stratify = y_raw if np.min(counts) >= 2 else None
        train_indices, validation_indices = train_test_split(
            all_indices,
            test_size=0.18,
            random_state=int(seed) + 193,
            stratify=stratify,
        )

        pilot_mean, pilot_scale = self._statistics(x_raw[train_indices])
        pilot_x = self._transform(x_raw, pilot_mean, pilot_scale)
        pilot_train = torch.as_tensor(
            pilot_x[train_indices], device=self.device
        )
        pilot_y = torch.as_tensor(y_raw[train_indices], device=self.device)
        validation_x = torch.as_tensor(
            pilot_x[validation_indices], device=self.device
        )
        validation_y = torch.as_tensor(
            y_raw[validation_indices], device=self.device
        )

        pilot_knots = self._knots(pilot_x[train_indices], 32)
        pilot = _Network(pilot_knots, width=256, dropout=0.08).to(self.device)
        pilot_deadline = min(started + 1000.0, time.monotonic() + 950.0)
        selected_epochs = self._train(
            pilot,
            pilot_train,
            pilot_y,
            int(seed) + 101,
            epochs=800,
            deadline=pilot_deadline,
            validation=(validation_x, validation_y),
            schedule_epochs=800,
        )

        del pilot, pilot_train, pilot_y, validation_x, validation_y, pilot_x

        self.mean, self.scale = self._statistics(x_raw)
        full_x = self._transform(x_raw, self.mean, self.scale)
        full_tensor = torch.as_tensor(full_x, device=self.device)
        full_y = torch.as_tensor(y_raw, device=self.device)

        target_epochs = max(80, min(900, int(selected_epochs * 1.12)))
        configurations = (
            (32, 256, 0.08),
            (48, 256, 0.10),
            (24, 256, 0.06),
            (64, 256, 0.08),
        )
        final_deadline = started + 4120.0

        for member, (bins, width, dropout) in enumerate(configurations):
            remaining = final_deadline - time.monotonic()
            if remaining < 10.0 and self.models:
                break

            member_seed = int(seed) + 1009 * (member + 1)
            torch.manual_seed(member_seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed)

            model = _Network(
                self._knots(full_x, bins),
                width=width,
                dropout=dropout,
            ).to(self.device)

            members_left = len(configurations) - member
            member_deadline = min(
                final_deadline,
                time.monotonic() + max(1.0, remaining / members_left),
            )
            self._train(
                model,
                full_tensor,
                full_y,
                member_seed + 17,
                epochs=target_epochs,
                deadline=member_deadline,
                schedule_epochs=max(target_epochs, 320),
            )
            model = model.to("cpu").eval()
            model.requires_grad_(False)
            self.models.append(model)

        del full_tensor, full_y
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self.mean_tensor = torch.from_numpy(self.mean.copy())
        self.scale_tensor = torch.from_numpy(self.scale.copy())

        with torch.inference_mode():
            sample = torch.from_numpy(
                np.array(x_raw[:1], dtype=np.float32, copy=True)
            )
            sample = (sample - self.mean_tensor) / self.scale_tensor
            for model in self.models:
                model(sample)

        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 54:
            raise ValueError("X must have shape (N, 54).")

        if self.constant_label is not None:
            return np.full(len(x), self.constant_label, dtype=np.int64)

        predictions = np.empty(len(x), dtype=np.int64)
        for index in range(len(x)):
            row = torch.from_numpy(
                np.array(x[index:index + 1], dtype=np.float32, copy=True)
            )
            row = (row - self.mean_tensor) / self.scale_tensor
            probability = None
            for model in self.models:
                current = torch.softmax(model(row), dim=1)
                if probability is None:
                    probability = current
                else:
                    probability.add_(current)
            predictions[index] = probability.argmax(dim=1).item()

        return predictions
