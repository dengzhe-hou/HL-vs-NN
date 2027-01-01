import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


class _Features(nn.Module):
    def __init__(self, center, scale, knots, extra_center, extra_scale, frequencies):
        super().__init__()
        self.register_buffer("center", center.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "span", (knots[:, 1:] - knots[:, :-1]).clamp_min(1.0)
        )
        self.register_buffer("extra_center", extra_center.clone())
        self.register_buffer("extra_scale", extra_scale.clone())
        self.register_buffer(
            "frequencies", torch.tensor(frequencies, dtype=torch.float32)
        )
        self.output_dim = 54 + 10 * (knots.shape[1] - 1)
        self.output_dim += 20 * len(frequencies) + 8

    @staticmethod
    def extra(x):
        horizontal = x[:, 3]
        vertical = x[:, 4]
        return torch.stack(
            (
                torch.log1p(horizontal.clamp_min(0.0)),
                torch.sign(vertical) * torch.log1p(vertical.abs()),
                torch.log1p(x[:, 5].clamp_min(0.0)),
                torch.log1p(x[:, 9].clamp_min(0.0)),
                torch.sqrt(horizontal.square() + vertical.square() + 1.0),
                x[:, 6] - x[:, 8],
            ),
            dim=1,
        )

    def forward(self, x):
        numeric = x[:, :10]
        standardized = ((numeric - self.center) / self.scale).clamp(-8.0, 8.0)
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) / self.span
        ).clamp(0.0, 1.0)
        phase = standardized.unsqueeze(-1) * self.frequencies
        angle = numeric[:, 1:2] * (math.pi / 180.0)
        extra = (
            (self.extra(x) - self.extra_center) / self.extra_scale
        ).clamp(-8.0, 8.0)
        return torch.cat(
            (
                standardized,
                x[:, 10:],
                (piecewise - 0.5).flatten(1),
                torch.sin(phase).flatten(1),
                torch.cos(phase).flatten(1),
                torch.sin(angle),
                torch.cos(angle),
                extra,
            ),
            dim=1,
        )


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
        return x + 0.5 * self.dropout(self.fc2(z))


class _Network(nn.Module):
    def __init__(self, dimension, width, dropout):
        super().__init__()
        self.input = nn.Linear(dimension, width)
        self.blocks = nn.Sequential(
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 7)
        self.linear = nn.Linear(dimension, 7, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        hidden = self.blocks(self.input(x))
        return self.head(F.gelu(self.norm(hidden))) + self.linear(x)


class Classifier:
    def __init__(self):
        self.models = []
        self.constant_label = None

    @staticmethod
    def _statistics(x, intervals):
        a = np.asarray(x[:, :10], dtype=np.float64)
        center = a.mean(axis=0).astype(np.float32)
        scale = np.maximum(a.std(axis=0), 1.0).astype(np.float32)
        knots = np.quantile(
            a, np.linspace(0.0, 1.0, intervals + 1), axis=0
        ).T.astype(np.float32)
        with torch.no_grad():
            extra = _Features.extra(
                torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            ).numpy().astype(np.float64)
        extra_center = extra.mean(axis=0).astype(np.float32)
        extra_scale = np.maximum(extra.std(axis=0), 0.1).astype(np.float32)
        return tuple(
            torch.from_numpy(np.ascontiguousarray(v))
            for v in (center, scale, knots, extra_center, extra_scale)
        )

    @staticmethod
    def _state(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _network(dimension, config, seed, device):
        torch.manual_seed(int(seed))
        return _Network(
            dimension, config["width"], config["dropout"]
        ).to(device)

    def _train(
        self, x, y, config, seed, deadline, validation=None, target_epochs=None
    ):
        device = x.device
        model = self._network(x.shape[1], config, seed, device)
        average = self._network(x.shape[1], config, seed, device)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        average.eval()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            foreach=device.type == "cuda",
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed) + 7919)
        epochs = config["epochs"] if target_epochs is None else target_epochs
        best_state = None
        best_key = None
        best_epoch = 0
        last_improvement = 0
        completed = 0
        timings = []
        parameters = list(model.parameters())
        averaged_parameters = list(average.parameters())

        for epoch in range(epochs):
            now = time.monotonic()
            estimate = np.mean(timings[-5:]) if timings else 0.0
            if now + 1.15 * estimate >= deadline:
                break
            epoch_start = now

            warmup = min(1.0, (epoch + 1) / 6.0)
            progress = max(
                0.0, (epoch - 6) / max(1, config["epochs"] - 6)
            )
            lr = config["lr"] * warmup * (
                0.06 + 0.94 * (1.0 + math.cos(math.pi * progress)) * 0.5
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            permutation = torch.randperm(
                len(y), device=device, generator=generator
            )
            finished = True
            for step, indices in enumerate(permutation.split(256)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    finished = False
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = F.cross_entropy(
                    logits, y[indices], label_smoothing=config["smoothing"]
                )
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
                optimizer.step()

            if not finished:
                break

            completed = epoch + 1
            with torch.no_grad():
                decay = 0.9 if completed > 20 else 0.0
                for destination, source in zip(averaged_parameters, parameters):
                    destination.lerp_(source, 1.0 - decay)

            should_stop = False
            if validation is not None and (
                completed % 2 == 0 or completed == epochs
            ):
                vx, vy = validation
                with torch.inference_mode():
                    outputs = torch.cat(
                        [average(part) for part in vx.split(1024)], dim=0
                    )
                    error = int((outputs.argmax(1) != vy).sum().item())
                    cross_entropy = float(F.cross_entropy(outputs, vy).item())
                key = (error, cross_entropy)
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = completed
                    last_improvement = completed
                    best_state = self._state(average)
                should_stop = (
                    completed >= 160 and completed - last_improvement >= 100
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append(time.monotonic() - epoch_start)
            if should_stop:
                break

        if validation is None or best_state is None:
            best_state = self._state(average)
            best_epoch = completed

        return {
            "state": best_state,
            "epoch": best_epoch,
            "score": best_key,
            "seconds_per_epoch": float(np.mean(timings)) if timings else 1.0,
        }

    def _assemble(self, statistics, config, result):
        features = _Features(*statistics, config["frequencies"])
        network = self._network(
            features.output_dim, config, 0, torch.device("cpu")
        )
        network.load_state_dict(result["state"])
        model = nn.Sequential(features, network)
        model.eval()
        model.requires_grad_(False)
        return model

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        deadline = start + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.models = []
        self.constant_label = None

        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        y_train = np.ascontiguousarray(y_train, dtype=np.int64)
        if len(y_train) == 0:
            raise ValueError("Training data must not be empty.")
        unique = np.unique(y_train)
        if len(unique) == 1:
            self.constant_label = int(unique[0])
            return self

        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(0.85, device)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        else:
            device = torch.device("cpu")

        counts = np.bincount(y_train, minlength=7)
        stratify = y_train if counts[counts > 0].min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            np.arange(len(y_train)),
            test_size=0.15,
            random_state=int(seed) + 137,
            stratify=stratify,
        )
        x = torch.from_numpy(X_train).to(device)
        y = torch.from_numpy(y_train).to(device)
        ti = torch.as_tensor(train_indices, dtype=torch.long, device=device)
        vi = torch.as_tensor(valid_indices, dtype=torch.long, device=device)

        configurations = [
            {
                "intervals": 32,
                "frequencies": (0.5, 1.0, 2.0, 4.0, 8.0),
                "width": 256,
                "dropout": 0.10,
                "lr": 0.0012,
                "epochs": 440,
                "weight_decay": 0.0002,
                "smoothing": 0.01,
            },
            {
                "intervals": 48,
                "frequencies": (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
                "width": 256,
                "dropout": 0.15,
                "lr": 0.0010,
                "epochs": 440,
                "weight_decay": 0.0003,
                "smoothing": 0.015,
            },
        ]

        selections = []
        selection_end = start + 1250.0
        for index, config in enumerate(configurations):
            now = time.monotonic()
            if now + 10.0 >= selection_end:
                break
            local_deadline = now + (
                selection_end - now
            ) / (len(configurations) - index)
            statistics = self._statistics(
                X_train[train_indices], config["intervals"]
            )
            feature_model = _Features(
                *statistics, config["frequencies"]
            ).to(device)
            with torch.no_grad():
                features = feature_model(x)
            result = self._train(
                features[ti],
                y[ti],
                config,
                int(seed) + 1009 * index,
                local_deadline,
                validation=(features[vi], y[vi]),
            )
            if result["epoch"] > 0:
                selections.append((config, statistics, result))
            del features, feature_model

        if not selections:
            raise RuntimeError("Time budget expired before an epoch completed.")

        selections.sort(
            key=lambda item: (
                item[2]["score"]
                if item[2]["score"] is not None
                else (len(valid_indices), float("inf"))
            )
        )
        del ti, vi

        best_errors = selections[0][2]["score"]
        diverse = (
            len(selections) > 1
            and best_errors is not None
            and selections[1][2]["score"] is not None
            and selections[1][2]["score"][0] <= best_errors[0] + 15
        )
        member_count = 4
        for member in range(member_count):
            now = time.monotonic()
            if deadline - now < 15.0:
                break
            selection_index = member % 2 if diverse else 0
            config, _, selected = selections[selection_index]
            statistics = self._statistics(X_train, config["intervals"])
            feature_model = _Features(
                *statistics, config["frequencies"]
            ).to(device)
            with torch.no_grad():
                features = feature_model(x)

            target_epochs = max(1, selected["epoch"])
            estimated_epoch = selected["seconds_per_epoch"] / 0.85
            now = time.monotonic()
            available = deadline - now - 3.0
            remaining_members = member_count - member
            allocation = min(
                available,
                max(
                    available / remaining_members,
                    1.10 * estimated_epoch * target_epochs,
                ),
            )
            if allocation < estimated_epoch * min(35, target_epochs):
                del features, feature_model
                break

            result = self._train(
                features,
                y,
                config,
                int(seed) + 20011 + member * 1013,
                min(deadline - 2.0, now + allocation),
                target_epochs=target_epochs,
            )
            if result["epoch"] >= min(35, target_epochs):
                self.models.append(self._assemble(statistics, config, result))
            del features, feature_model

        if not self.models:
            config, statistics, result = selections[0]
            self.models.append(self._assemble(statistics, config, result))

        del x, y, selections
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.inference_mode():
            row = torch.from_numpy(X_train[:1].copy())
            for model in self.models:
                model(row)
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = np.empty(len(X), dtype=np.int64)
        if self.constant_label is not None:
            predictions.fill(self.constant_label)
            return predictions
        if not self.models:
            raise RuntimeError("Call fit before predict.")

        for index in range(len(X)):
            row = torch.from_numpy(
                np.array(X[index:index + 1], dtype=np.float32, copy=True)
            )
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            predictions[index] = int(probabilities.argmax(dim=1).item())
        return predictions
