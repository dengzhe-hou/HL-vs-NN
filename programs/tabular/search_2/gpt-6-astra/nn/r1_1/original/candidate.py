import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


def _numeric_features(x):
    z = x[:, :10]
    aspect = z[:, 1] * (math.pi / 180.0)
    slope = z[:, 2] * (math.pi / 180.0)
    horizontal = z[:, 3]
    vertical = z[:, 4]
    extra = torch.stack(
        (
            torch.sin(aspect),
            torch.cos(aspect),
            torch.sin(slope) * torch.sin(aspect),
            torch.sin(slope) * torch.cos(aspect),
            torch.sqrt(horizontal.square() + vertical.square() + 1.0),
            z[:, 0] - vertical,
        ),
        dim=1,
    )
    return torch.cat((z, extra), dim=1)


class _Encoding(nn.Module):
    def __init__(self, mean, scale, knots):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("lower", knots[:, :-1].clone())
        self.register_buffer(
            "width", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.025)
        )
        self.register_buffer(
            "frequencies",
            torch.tensor(
                [0.5, 1.0, 2.0, 4.0],
                dtype=torch.float32,
                device=mean.device,
            ),
        )
        self.output_dim = (
            mean.numel() * (1 + knots.shape[1] - 1 + 8) + 44
        )

    def forward(self, x):
        z = (_numeric_features(x) - self.mean) / self.scale
        z = z.clamp(-12.0, 12.0)
        piecewise = (
            (z.unsqueeze(-1) - self.lower) / self.width
        ).clamp(0.0, 1.0)
        angles = z.unsqueeze(-1) * self.frequencies * math.pi
        return torch.cat(
            (
                z,
                piecewise.flatten(1),
                torch.sin(angles).flatten(1),
                torch.cos(angles).flatten(1),
                x[:, 10:54],
            ),
            dim=1,
        )


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.first = nn.Linear(width, width * 2)
        self.second = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.first(self.norm(x))
        h = self.dropout(F.silu(h))
        h = self.dropout(self.second(h))
        return x + 0.5 * h


class _Network(nn.Module):
    def __init__(self, statistics, width=256, dropout=0.12):
        super().__init__()
        self.encoder = _Encoding(*statistics)
        self.input = nn.Linear(self.encoder.output_dim, width)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(width, dropout) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        h = F.silu(self.input(self.encoder(x)))
        for block in self.blocks:
            h = block(h)
        return self.output(F.silu(self.norm(h)))


class Classifier:
    def __init__(self):
        self.models = []
        self.temperature = 1.0

    @staticmethod
    def _statistics(x, intervals):
        with torch.no_grad():
            z = _numeric_features(x)
            mean = z.mean(0)
            scale = z.std(0, unbiased=False).clamp_min(1.0)
            normalized = (z - mean) / scale
            probabilities = torch.linspace(
                0.01, 0.99, intervals + 1, device=x.device
            )
            knots = torch.quantile(
                normalized, probabilities, dim=0
            ).transpose(0, 1).contiguous()
        return mean, scale, knots

    @staticmethod
    def _optimizer(model):
        decay = []
        no_decay = []
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                decay.append(parameter)
            else:
                no_decay.append(parameter)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.0002},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.0018,
        )

    @staticmethod
    def _learning_rate(epoch):
        warmup = min(1.0, (epoch + 1) / 5.0)
        return warmup * max(0.00007, 0.0018 * (0.987 ** epoch))

    def _epoch(self, model, optimizer, x, y, epoch, deadline):
        model.train()
        lr = self._learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = torch.randperm(y.numel(), device=x.device)
        for indices in order.split(256):
            if time.monotonic() >= deadline:
                return False
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = F.cross_entropy(
                logits, y[indices], label_smoothing=0.01
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        return True

    @staticmethod
    @torch.no_grad()
    def _logits(model, x):
        model.eval()
        return torch.cat(
            [model(part) for part in x.split(1024)], dim=0
        )

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4080.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        if X_train.ndim != 2 or X_train.shape[1] != 54:
            raise ValueError("X_train must have shape (N, 54).")
        if y_train.ndim != 1 or len(y_train) != len(X_train):
            raise ValueError("y_train must have shape (N,).")
        if len(y_train) == 0:
            raise ValueError("The training set is empty.")
        if np.any(y_train < 0) or np.any(y_train > 6):
            raise ValueError("Labels must be integers from 0 through 6.")
        if not np.isfinite(X_train).all():
            raise ValueError("Training features must be finite.")

        self.models = []
        unique = np.unique(y_train)
        self.constant_label = int(unique[0]) if unique.size == 1 else None
        if self.constant_label is not None:
            return self

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x = torch.as_tensor(
            np.ascontiguousarray(X_train), device=device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train), device=device
        )
        counts = np.bincount(y_train, minlength=7)
        can_validate = (
            len(y_train) >= 100
            and counts[counts > 0].min() >= 2
        )

        best_epoch = 120
        validation_state = None
        validation_statistics = None
        estimated_epoch_seconds = None

        if can_validate:
            train_indices, valid_indices = train_test_split(
                np.arange(len(y_train)),
                test_size=0.16,
                random_state=int(seed),
                stratify=y_train,
            )
            train_indices = torch.as_tensor(
                train_indices, device=device
            )
            valid_indices = torch.as_tensor(
                valid_indices, device=device
            )
            xt = x[train_indices]
            yt = y[train_indices]
            xv = x[valid_indices]
            yv = y[valid_indices]

            statistics = self._statistics(xt, 24)
            model = _Network(statistics).to(device)
            optimizer = self._optimizer(model)
            validation_deadline = min(
                deadline - 120.0, started + 1100.0
            )
            best_loss = float("inf")
            stale = 0
            completed = 0
            training_started = time.monotonic()

            for epoch in range(360):
                if not self._epoch(
                    model, optimizer, xt, yt, epoch,
                    validation_deadline
                ):
                    break

                logits = self._logits(model, xv)
                loss = float(F.cross_entropy(logits, yv).item())
                completed = epoch + 1

                if loss < best_loss - 0.00015:
                    best_loss = loss
                    best_epoch = epoch + 1
                    validation_state = self._snapshot(model)
                    validation_statistics = tuple(
                        value.detach().cpu().clone()
                        for value in statistics
                    )
                    stale = 0
                else:
                    stale += 1

                if epoch >= 79 and stale >= 60:
                    break

            elapsed = time.monotonic() - training_started
            if completed:
                estimated_epoch_seconds = elapsed / completed

            if validation_state is not None:
                model.load_state_dict(validation_state)
                logits = self._logits(model, xv)
                temperatures = (0.8, 0.9, 1.0, 1.1, 1.2)
                losses = [
                    float(
                        F.cross_entropy(logits / t, yv).item()
                    )
                    for t in temperatures
                ]
                self.temperature = temperatures[int(np.argmin(losses))]
            else:
                best_epoch = max(10, completed)

            del model, optimizer, xt, yt, xv, yv

        full_epochs = max(35, min(400, int(round(best_epoch * 1.08))))
        target_models = 3
        remaining = deadline - time.monotonic()
        if estimated_epoch_seconds is not None:
            full_epoch_estimate = estimated_epoch_seconds / 0.84
            expected_model_seconds = full_epochs * full_epoch_estimate
            target_models = max(
                1,
                min(3, int(remaining / max(expected_model_seconds, 1.0))),
            )

        for model_index in range(target_models):
            now = time.monotonic()
            if now >= deadline - 3.0:
                break

            torch.manual_seed(int(seed) + 104729 * (model_index + 1))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(
                    int(seed) + 104729 * (model_index + 1)
                )

            intervals = (24, 32, 16)[model_index]
            statistics = self._statistics(x, intervals)
            model = _Network(
                statistics, dropout=(0.12, 0.10, 0.14)[model_index]
            ).to(device)
            optimizer = self._optimizer(model)

            slots_left = target_models - model_index
            model_deadline = min(
                deadline - 2.0,
                now + (deadline - now - 3.0) / slots_left,
            )
            completed = 0
            average_state = None
            averaged = 0
            average_start = max(0, full_epochs - 10)

            for epoch in range(full_epochs):
                finished = self._epoch(
                    model, optimizer, x, y, epoch, model_deadline
                )
                if not finished:
                    break
                completed = epoch + 1

                if epoch >= average_start:
                    current_state = model.state_dict()
                    if average_state is None:
                        average_state = {
                            name: value.detach().clone()
                            for name, value in current_state.items()
                        }
                        averaged = 1
                    else:
                        averaged += 1
                        for name, value in current_state.items():
                            if value.is_floating_point():
                                average_state[name].lerp_(
                                    value.detach(), 1.0 / averaged
                                )
                            else:
                                average_state[name].copy_(value)

            if completed:
                if average_state is not None:
                    model.load_state_dict(average_state)
                model.eval()
                model.cpu()
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                self.models.append(model)

            del optimizer, average_state

        if not self.models:
            if validation_state is None:
                raise RuntimeError(
                    "The time budget expired before a training epoch completed."
                )
            fallback = _Network(validation_statistics)
            fallback.load_state_dict(validation_state)
            fallback.eval()
            for parameter in fallback.parameters():
                parameter.requires_grad_(False)
            self.models.append(fallback)

        del x, y
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup = torch.from_numpy(
                np.ascontiguousarray(X_train[:1])
            )
            for model in self.models:
                model(warmup)
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("X must have shape (N, 54).")
        if not np.isfinite(X).all():
            raise ValueError("Prediction features must be finite.")
        if not hasattr(self, "constant_label"):
            raise RuntimeError("Call fit before predict.")
        if self.constant_label is not None:
            return np.full(len(X), self.constant_label, dtype=np.int64)
        if not self.models:
            raise RuntimeError("No fitted neural classifier is available.")

        result = np.empty(len(X), dtype=np.int64)
        inputs = torch.from_numpy(np.ascontiguousarray(X))

        # A fixed one-row execution shape makes predictions independent
        # of caller batching, ordering, and the other supplied samples.
        for index in range(len(X)):
            row = inputs[index:index + 1]
            probabilities = None
            for model in self.models:
                p = F.softmax(
                    model(row) / self.temperature, dim=1
                )
                if probabilities is None:
                    probabilities = p
                else:
                    probabilities.add_(p)
            result[index] = int(probabilities.argmax(dim=1).item())
        return result
