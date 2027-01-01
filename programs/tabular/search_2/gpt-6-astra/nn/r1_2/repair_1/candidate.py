import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.fc1(self.norm(x))
        z = F.gelu(z)
        z = self.dropout(z)
        z = self.fc2(z)
        return x + self.dropout(z) * 0.5


class _ForestNet(nn.Module):
    def __init__(self, center, scale, knots, width=256, dropout=0.10):
        super().__init__()
        self.register_buffer("center", center.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "span", (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-4)
        )
        input_dim = 54 + 10 * (knots.shape[1] - 1) + 2
        self.input = nn.Linear(input_dim, width)
        self.blocks = nn.Sequential(
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 7))

    def forward(self, x):
        numeric = x[:, :10]
        standardized = ((numeric - self.center) / self.scale).clamp(-8.0, 8.0)
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) / self.span
        ).clamp(0.0, 1.0)
        angle = numeric[:, 1:2] * (math.pi / 180.0)
        features = torch.cat(
            (
                standardized,
                x[:, 10:],
                piecewise.flatten(1),
                torch.sin(angle),
                torch.cos(angle),
            ),
            dim=1,
        )
        return self.head(self.blocks(self.input(features)))


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _statistics(x, intervals):
        numeric = np.asarray(x[:, :10], dtype=np.float64)
        center = numeric.mean(axis=0).astype(np.float32)
        scale = np.maximum(numeric.std(axis=0), 1.0).astype(np.float32)
        levels = np.linspace(0.0, 1.0, intervals + 1)
        knots = np.quantile(numeric, levels, axis=0).T.astype(np.float32)
        return (
            torch.from_numpy(center),
            torch.from_numpy(scale),
            torch.from_numpy(knots.copy()),
        )

    @staticmethod
    def _copy_state(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def _new_model(self, statistics, config, seed, device):
        torch.manual_seed(int(seed))
        model = _ForestNet(
            *statistics, width=config["width"], dropout=config["dropout"]
        )
        return model.to(device)

    def _train(
        self,
        x,
        y,
        statistics,
        config,
        seed,
        deadline,
        validation=None,
        target_epochs=None,
    ):
        device = x.device
        model = self._new_model(statistics, config, seed, device)
        average = self._new_model(statistics, config, seed, device)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        average.eval()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            weight_decay=2e-4,
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed) + 7919)

        schedule_epochs = config["epochs"]
        epochs = schedule_epochs if target_epochs is None else target_epochs
        best_state = None
        best_epoch = 0
        best_key = None
        last_improvement = 0
        completed = 0
        epoch_times = []
        batch_size = 256

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            if epoch_times and (
                time.monotonic() + 1.2 * np.mean(epoch_times[-5:]) >= deadline
            ):
                break

            epoch_start = time.monotonic()
            warmup = min(1.0, (epoch + 1) / 8.0)
            progress = max(0.0, (epoch - 8) / max(1, schedule_epochs - 8))
            lr = config["lr"] * warmup * (
                0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            permutation = torch.randperm(
                len(y), device=device, generator=generator
            )
            finished_epoch = True
            for step, indices in enumerate(permutation.split(batch_size)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    finished_epoch = False
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = F.cross_entropy(
                    logits, y[indices], label_smoothing=0.015
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if not finished_epoch:
                break

            completed = epoch + 1
            with torch.no_grad():
                decay = 0.85 if completed > 20 else 0.0
                for destination, source in zip(
                    average.parameters(), model.parameters()
                ):
                    destination.lerp_(source, 1.0 - decay)

            if validation is not None and (
                completed % 2 == 0 or completed == epochs
            ):
                vx, vy = validation
                with torch.inference_mode():
                    outputs = torch.cat(
                        [average(part) for part in vx.split(1024)], dim=0
                    )
                    error = int((outputs.argmax(dim=1) != vy).sum().item())
                    cross_entropy = float(F.cross_entropy(outputs, vy).item())
                key = (error, cross_entropy)
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = completed
                    last_improvement = completed
                    best_state = self._copy_state(average)

                if completed >= 140 and completed - last_improvement >= 90:
                    epoch_times.append(time.monotonic() - epoch_start)
                    break

            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)

        if validation is None:
            best_state = self._copy_state(average)
            best_epoch = completed
        elif best_state is None:
            best_state = self._copy_state(average)
            best_epoch = completed

        return {
            "state": best_state,
            "epoch": max(1, best_epoch),
            "score": best_key,
            "seconds_per_epoch": float(np.mean(epoch_times)) if epoch_times else 1.0,
        }

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        deadline = start + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(0.85, device)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        else:
            device = torch.device("cpu")

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.models = []
        self.constant_label = None

        unique = np.unique(y_train)
        if len(unique) == 1:
            self.constant_label = int(unique[0])
            return self

        all_indices = np.arange(len(y_train))
        counts = np.bincount(y_train, minlength=7)
        stratify = y_train if counts[counts > 0].min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            all_indices,
            test_size=0.15,
            random_state=int(seed) + 137,
            stratify=stratify,
        )

        x = torch.as_tensor(X_train, device=device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=device)
        ti = torch.as_tensor(train_indices, dtype=torch.long, device=device)
        vi = torch.as_tensor(valid_indices, dtype=torch.long, device=device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        configurations = [
            {"intervals": 24, "width": 256, "dropout": 0.10,
             "lr": 0.0012, "epochs": 420},
            {"intervals": 48, "width": 256, "dropout": 0.15,
             "lr": 0.0010, "epochs": 420},
        ]

        selections = []
        selection_budget = min(1550.0, (deadline - start) * 0.39)
        for index, config in enumerate(configurations):
            now = time.monotonic()
            if now >= start + selection_budget:
                break
            remaining_slots = len(configurations) - index
            local_deadline = now + (
                start + selection_budget - now
            ) / remaining_slots
            statistics = self._statistics(
                X_train[train_indices], config["intervals"]
            )
            result = self._train(
                tx,
                ty,
                statistics,
                config,
                int(seed) + index * 1009,
                local_deadline,
                validation=(vx, vy),
            )
            selections.append((config, statistics, result))

        del tx, ty, vx, vy, ti, vi

        if not selections:
            raise RuntimeError("Training time budget exhausted before model fitting.")

        selections.sort(
            key=lambda item: (
                item[2]["score"]
                if item[2]["score"] is not None
                else (len(valid_indices), float("inf"))
            )
        )

        for member in range(4):
            now = time.monotonic()
            if deadline - now < 5.0:
                break

            config, _, selected = selections[member % len(selections)]
            statistics = self._statistics(X_train, config["intervals"])
            target_epochs = selected["epoch"]
            estimated_epoch = selected["seconds_per_epoch"] / 0.85
            remaining_members = 4 - member
            available = deadline - now - 3.0
            allocated = min(
                available,
                max(
                    available / remaining_members,
                    estimated_epoch * target_epochs * 1.15,
                ),
            )
            if allocated < estimated_epoch * min(30, target_epochs):
                break

            result = self._train(
                x,
                y,
                statistics,
                config,
                int(seed) + 20011 + member * 1013,
                min(deadline - 2.0, now + allocated),
                target_epochs=target_epochs,
            )

            if result["epoch"] >= min(30, target_epochs):
                model = self._new_model(
                    statistics, config, int(seed), torch.device("cpu")
                )
                model.load_state_dict(result["state"])
                model.eval()
                model.requires_grad_(False)
                self.models.append(model)

        if not self.models:
            config, statistics, result = selections[0]
            model = self._new_model(
                statistics, config, int(seed), torch.device("cpu")
            )
            model.load_state_dict(result["state"])
            model.eval()
            model.requires_grad_(False)
            self.models.append(model)

        del x, y
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup = torch.from_numpy(
                np.array(X_train[:1], dtype=np.float32, copy=True)
            )
            for model in self.models:
                model(warmup)
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = np.empty(len(X), dtype=np.int64)
        if self.constant_label is not None:
            predictions.fill(self.constant_label)
            return predictions

        # Every example follows exactly the same singleton computation.
        for index in range(len(X)):
            row = torch.from_numpy(
                np.array(X[index:index + 1], dtype=np.float32, copy=True)
            )
            probabilities = None
            for model in self.models:
                current = F.softmax(model(row), dim=1)
                probabilities = (
                    current if probabilities is None
                    else probabilities + current
                )
            predictions[index] = int(probabilities.argmax(dim=1).item())
        return predictions
