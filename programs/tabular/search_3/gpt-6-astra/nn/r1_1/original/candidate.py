import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.fc1(self.norm(x))
        z = self.dropout(F.gelu(z))
        return x + 0.5 * self.fc2(z)


class _Network(nn.Module):
    def __init__(self, mean, scale, knots, width, depth, dropout, frequencies):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "interval", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.025)
        )
        base = torch.logspace(-1.0, 0.55, frequencies)
        self.frequency = nn.Parameter(
            base.unsqueeze(0).repeat(10, 1)
            * torch.exp(torch.randn(10, frequencies) * 0.12)
        )
        feature_count = 54 + 10 * (knots.shape[1] - 1) + 20 * frequencies + 2
        self.input = nn.Linear(feature_count, width)
        self.blocks = nn.Sequential(
            *[_ResidualBlock(width, dropout) for _ in range(depth)]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 7),
        )

    def forward(self, raw):
        numeric = ((raw[:, :10] - self.mean) / self.scale).clamp(-8.0, 8.0)
        if self.training:
            numeric = numeric + 0.004 * torch.randn_like(numeric)
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) / self.interval
        ).clamp(0.0, 1.0)
        phase = numeric.unsqueeze(-1) * self.frequency * (2.0 * math.pi)
        aspect = raw[:, 1:2] * (math.pi / 180.0)
        features = torch.cat(
            (
                numeric,
                raw[:, 10:],
                piecewise.flatten(1),
                phase.sin().flatten(1),
                phase.cos().flatten(1),
                aspect.sin(),
                aspect.cos(),
            ),
            dim=1,
        )
        return self.output(self.blocks(F.gelu(self.input(features))))


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _snapshot(model):
        return {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _update_average(average, model, decay):
        with torch.no_grad():
            for target, source in zip(average.parameters(), model.parameters()):
                target.lerp_(source, 1.0 - decay)

    @staticmethod
    def _schedule(optimizer, epoch, horizon, base_lr):
        warmup = min(1.0, (epoch + 1) / 8.0)
        progress = min(1.0, epoch / max(1, horizon - 1))
        lr = base_lr * warmup * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr

    def _make_model(self, config):
        width, depth, dropout, frequencies, _, _ = config
        return _Network(
            self.mean,
            self.scale,
            self.knots,
            width,
            depth,
            dropout,
            frequencies,
        ).to(self.device)

    def _train_epoch(self, model, average, optimizer, x, y, batch_size, smoothing):
        model.train()
        order = torch.randperm(len(y), device=self.device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = F.cross_entropy(logits, y[indices], label_smoothing=smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            self._update_average(average, model, 0.98)

    @torch.no_grad()
    def _validation(self, model, x, y):
        model.eval()
        logits = torch.cat(
            [model(x[start:start + 1024]) for start in range(0, len(x), 1024)]
        )
        loss = F.cross_entropy(logits, y).item()
        accuracy = (logits.argmax(1) == y).float().mean().item()
        return accuracy, loss

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.set_per_process_memory_fraction(0.88)

        data = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        if data.ndim != 2 or data.shape[1] != 54:
            raise ValueError("X_train must have shape (N, 54).")
        if labels.ndim != 1 or len(labels) != len(data) or len(labels) == 0:
            raise ValueError("y_train must be a nonempty vector matching X_train.")
        if labels.min() < 0 or labels.max() > 6:
            raise ValueError("Labels must lie between 0 and 6.")

        rng = np.random.default_rng(int(seed))
        training_indices = []
        validation_indices = []
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            rng.shuffle(indices)
            count = min(len(indices) - 1, max(1, int(round(0.16 * len(indices)))))
            validation_indices.extend(indices[:count])
            training_indices.extend(indices[count:])
        if not validation_indices:
            raise ValueError("At least one class must contain two samples.")
        rng.shuffle(training_indices)
        rng.shuffle(validation_indices)

        numeric = data[:, :10].astype(np.float64)
        mean = numeric.mean(axis=0)
        scale = np.maximum(numeric.std(axis=0), 1.0)
        standardized = (numeric - mean) / scale
        knots = np.quantile(standardized, np.linspace(0.0, 1.0, 25), axis=0).T
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device)
        self.scale = torch.tensor(scale, dtype=torch.float32, device=self.device)
        self.knots = torch.tensor(knots, dtype=torch.float32, device=self.device)

        all_x = torch.tensor(data, dtype=torch.float32, device=self.device)
        all_y = torch.tensor(labels, dtype=torch.long, device=self.device)
        ti = torch.tensor(training_indices, dtype=torch.long, device=self.device)
        vi = torch.tensor(validation_indices, dtype=torch.long, device=self.device)
        train_x, train_y = all_x[ti], all_y[ti]
        valid_x, valid_y = all_x[vi], all_y[vi]

        configurations = [
            (256, 2, 0.10, 6, 0.0012, 0.008),
            (256, 3, 0.12, 6, 0.0010, 0.008),
            (320, 2, 0.08, 8, 0.0010, 0.005),
            (256, 2, 0.15, 4, 0.0012, 0.012),
            (320, 3, 0.10, 6, 0.0009, 0.008),
        ]
        if self.device.type == "cpu":
            configurations = configurations[:2]

        self.models = []
        horizon = 400
        batch_size = 256

        for member, config in enumerate(configurations):
            now = time.monotonic()
            if self.models and deadline - now < 35.0:
                break
            member_deadline = now + (deadline - now) / (len(configurations) - member)
            selection_deadline = now + 0.53 * (member_deadline - now)
            member_seed = int(seed) + 104729 * (member + 1)
            torch.manual_seed(member_seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed)

            model = self._make_model(config)
            average = self._make_model(config)
            average.load_state_dict(model.state_dict())
            average.requires_grad_(False)
            average.eval()
            initial_state = self._snapshot(model)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config[4], weight_decay=0.00015
            )
            best_state = None
            best_score = -float("inf")
            best_epoch = 1
            best_loss = float("inf")
            stale_epochs = 0
            last_epoch_seconds = 0.0

            for epoch in range(horizon):
                if epoch > 0 and time.monotonic() + last_epoch_seconds + 0.5 >= selection_deadline:
                    break
                epoch_started = time.monotonic()
                self._schedule(optimizer, epoch, horizon, config[4])
                self._train_epoch(
                    model, average, optimizer, train_x, train_y,
                    batch_size, config[5],
                )
                last_epoch_seconds = time.monotonic() - epoch_started
                if epoch % 2 == 0 or epoch == horizon - 1:
                    accuracy, loss = self._validation(average, valid_x, valid_y)
                    score = accuracy - 0.035 * loss
                    if score > best_score:
                        best_score = score
                        best_state = self._snapshot(average)
                        best_epoch = epoch + 1
                        stale_epochs = 0
                    else:
                        stale_epochs += 2
                    best_loss = min(best_loss, loss)
                    if epoch >= 140 and stale_epochs >= 90:
                        break

            average.load_state_dict(best_state)
            fallback_state = self._snapshot(average)
            del optimizer, model

            torch.manual_seed(member_seed + 1)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed + 1)
            model = self._make_model(config)
            model.load_state_dict(initial_state)
            average.load_state_dict(initial_state)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config[4], weight_decay=0.00015
            )
            completed = 0
            last_epoch_seconds = max(0.01, last_epoch_seconds * len(all_y) / len(train_y))

            for epoch in range(best_epoch):
                if time.monotonic() + last_epoch_seconds + 0.5 >= member_deadline:
                    break
                epoch_started = time.monotonic()
                self._schedule(optimizer, epoch, horizon, config[4])
                self._train_epoch(
                    model, average, optimizer, all_x, all_y,
                    batch_size, config[5],
                )
                completed = epoch + 1
                last_epoch_seconds = time.monotonic() - epoch_started

            if completed < best_epoch:
                average.load_state_dict(fallback_state)
            average.eval()
            average.requires_grad_(False)
            self.models.append(average.to("cpu"))
            del optimizer, model, initial_state, best_state, fallback_state

        self.mean = self.mean.cpu()
        self.scale = self.scale.cpu()
        self.knots = self.knots.cpu()
        self.device = torch.device("cpu")
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")
        data = np.asarray(X, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 54:
            raise ValueError("X must have shape (N, 54).")
        result = np.empty(len(data), dtype=np.int64)
        for index in range(len(data)):
            row = torch.from_numpy(np.array(data[index:index + 1], copy=True))
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = probabilities.argmax(dim=1).item()
        return result
