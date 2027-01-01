import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


class _Features:
    def __init__(self, X, intervals=32):
        numeric = np.asarray(X[:, :10], dtype=np.float64)
        self.center = numeric.mean(0).astype(np.float32)
        self.scale = np.maximum(numeric.std(0), 1.0).astype(np.float32)
        self.knots = np.quantile(
            numeric, np.linspace(0.0, 1.0, intervals + 1), axis=0
        ).T.astype(np.float32)
        self.left = self.knots[:, :-1].copy()
        self.span = np.maximum(
            self.knots[:, 1:] - self.knots[:, :-1], 1.0
        ).astype(np.float32)

        extra = self._extra(numeric)
        self.extra_center = extra.mean(0).astype(np.float32)
        self.extra_scale = np.maximum(extra.std(0), 1e-3).astype(np.float32)
        self.dimension = 54 + 10 * intervals + 2 + extra.shape[1]

    @staticmethod
    def _extra(n):
        horizontal = n[:, 3]
        vertical = n[:, 4]
        road = n[:, 5]
        fire = n[:, 9]
        return np.stack(
            (
                n[:, 0] - vertical,
                np.hypot(horizontal, vertical),
                np.arctan2(vertical, horizontal + 1.0),
                np.log1p(np.maximum(horizontal, 0.0)),
                np.sign(vertical) * np.log1p(np.abs(vertical)),
                np.log1p(np.maximum(road, 0.0)),
                np.log1p(np.maximum(fire, 0.0)),
                road - fire,
                n[:, 6] - n[:, 8],
                n[:, 7] - 0.5 * (n[:, 6] + n[:, 8]),
            ),
            axis=1,
        )

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        n = X[:, :10]
        standardized = np.clip((n - self.center) / self.scale, -8.0, 8.0)
        piecewise = np.clip(
            (n[:, :, None] - self.left) / self.span, 0.0, 1.0
        )
        angle = n[:, 1:2] * np.float32(math.pi / 180.0)
        extra = self._extra(n.astype(np.float64)).astype(np.float32)
        extra = np.clip(
            (extra - self.extra_center) / self.extra_scale, -8.0, 8.0
        )
        return np.ascontiguousarray(
            np.concatenate(
                (
                    standardized,
                    X[:, 10:],
                    piecewise.reshape(len(X), -1) - 0.5,
                    np.sin(angle),
                    np.cos(angle),
                    extra,
                ),
                axis=1,
            ),
            dtype=np.float32,
        )


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.fc1(self.norm(x))
        z = self.dropout(F.gelu(z))
        return x + 0.5 * self.dropout(self.fc2(z))


class _ForestNet(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        count = config["frequencies"]
        scales = torch.logspace(
            math.log10(0.15), math.log10(config["frequency_max"]), count
        )
        frequencies = scales.unsqueeze(0).repeat(10, 1)
        frequencies *= 0.8 + 0.4 * torch.rand_like(frequencies)
        self.frequencies = nn.Parameter(frequencies)
        self.phase = nn.Parameter(torch.zeros(10, count))
        self.spectral_gain = nn.Parameter(torch.full((10, count), 0.5))

        width = config["width"]
        self.input = nn.Linear(input_dim + 20 * count, width)
        self.blocks = nn.Sequential(
            _Block(width, config["dropout"]),
            _Block(width, config["dropout"]),
            _Block(width, config["dropout"]),
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 7)
        self.linear = nn.Linear(input_dim, 7, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        angles = (
            x[:, :10, None] * self.frequencies[None] * (2.0 * math.pi)
            + self.phase[None]
        )
        gain = self.spectral_gain[None]
        spectral = torch.cat(
            (
                (torch.sin(angles) * gain).flatten(1),
                (torch.cos(angles) * gain).flatten(1),
            ),
            dim=1,
        )
        h = self.input(torch.cat((x, spectral), dim=1))
        h = self.blocks(h)
        return self.head(F.gelu(self.norm(h))) + self.linear(x)


class Classifier:
    def __init__(self):
        self.models = []
        self.constant_label = None

    @staticmethod
    def _copy_state(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _new_model(input_dim, config, seed, device):
        torch.manual_seed(int(seed))
        return _ForestNet(input_dim, config).to(device)

    def _train(
        self,
        x,
        y,
        config,
        seed,
        deadline,
        validation=None,
        target_epochs=None,
    ):
        model = self._new_model(x.shape[1], config, seed, x.device)
        average = self._new_model(x.shape[1], config, seed, x.device)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        average.eval()

        spectral_parameters = [
            model.frequencies, model.phase, model.spectral_gain
        ]
        spectral_ids = {id(p) for p in spectral_parameters}
        other_parameters = [
            p for p in model.parameters() if id(p) not in spectral_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": other_parameters,
                    "weight_decay": config["weight_decay"],
                    "lr_multiplier": 1.0,
                },
                {
                    "params": spectral_parameters,
                    "weight_decay": 0.0,
                    "lr_multiplier": 0.2,
                },
            ],
            lr=config["lr"],
        )

        generator = torch.Generator(device=x.device)
        generator.manual_seed(int(seed) + 7919)
        epochs = config["epochs"] if target_epochs is None else target_epochs
        best_state = None
        best_key = None
        best_epoch = 0
        last_improvement = 0
        completed = 0
        epoch_times = []

        for epoch in range(epochs):
            now = time.monotonic()
            expected = (
                1.25 * float(np.mean(epoch_times[-5:]))
                if epoch_times else 0.0
            )
            if now + expected >= deadline:
                break

            epoch_start = now
            warmup = min(1.0, (epoch + 1) / 6.0)
            progress = max(
                0.0, (epoch - 6) / max(1, config["epochs"] - 6)
            )
            rate = config["lr"] * warmup * (
                0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = rate * group["lr_multiplier"]

            model.train()
            order = torch.randperm(
                len(y), device=x.device, generator=generator
            )
            finished = True
            for step, indices in enumerate(order.split(config["batch_size"])):
                if step % 12 == 0 and time.monotonic() >= deadline:
                    finished = False
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = F.cross_entropy(
                    logits, y[indices], label_smoothing=config["smoothing"]
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if not finished:
                break

            completed = epoch + 1
            with torch.no_grad():
                decay = 0.9 if completed > 20 else 0.0
                for destination, source in zip(
                    average.parameters(), model.parameters()
                ):
                    destination.lerp_(source, 1.0 - decay)

            if validation is not None and (
                completed % 3 == 0 or completed == epochs
            ):
                vx, vy = validation
                with torch.inference_mode():
                    logits = torch.cat(
                        [average(part) for part in vx.split(1024)], dim=0
                    )
                    errors = int((logits.argmax(1) != vy).sum().item())
                    ce = float(F.cross_entropy(logits, vy).item())
                key = (errors, ce)
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = completed
                    last_improvement = completed
                    best_state = self._copy_state(average)

                if completed >= 180 and completed - last_improvement >= 105:
                    if x.device.type == "cuda":
                        torch.cuda.synchronize()
                    epoch_times.append(time.monotonic() - epoch_start)
                    break

            if x.device.type == "cuda":
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)

        if validation is None or best_state is None:
            best_state = self._copy_state(average)
            best_epoch = completed

        return {
            "state": best_state,
            "epoch": best_epoch,
            "score": best_key,
            "seconds_per_epoch": (
                float(np.mean(epoch_times[-20:])) if epoch_times else 1.0
            ),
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

        counts = np.bincount(y_train, minlength=7)
        stratify = y_train if counts[counts > 0].min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            np.arange(len(y_train)),
            test_size=0.15,
            random_state=int(seed) + 137,
            stratify=stratify,
        )

        configurations = [
            {
                "intervals": 32,
                "width": 256,
                "dropout": 0.10,
                "frequencies": 12,
                "frequency_max": 3.0,
                "lr": 0.0012,
                "weight_decay": 0.0003,
                "smoothing": 0.01,
                "batch_size": 256,
                "epochs": 510,
            },
            {
                "intervals": 48,
                "width": 256,
                "dropout": 0.13,
                "frequencies": 16,
                "frequency_max": 10.0,
                "lr": 0.0010,
                "weight_decay": 0.0004,
                "smoothing": 0.01,
                "batch_size": 256,
                "epochs": 510,
            },
        ]

        selections = []
        selection_end = start + 1350.0
        ty = torch.as_tensor(y_train[train_indices], device=device)
        vy = torch.as_tensor(y_train[valid_indices], device=device)

        for index, config in enumerate(configurations):
            now = time.monotonic()
            if now >= selection_end - 5.0:
                break
            local_deadline = now + (
                selection_end - now
            ) / (len(configurations) - index)
            features = _Features(
                X_train[train_indices], intervals=config["intervals"]
            )
            tx = torch.from_numpy(
                features.transform(X_train[train_indices])
            ).to(device)
            vx = torch.from_numpy(
                features.transform(X_train[valid_indices])
            ).to(device)

            result = self._train(
                tx,
                ty,
                config,
                int(seed) + index * 1009,
                local_deadline,
                validation=(vx, vy),
            )
            selections.append((config, features, result))
            del tx, vx

        del ty, vy

        if not selections:
            raise RuntimeError("Training budget exhausted before fitting.")

        selections.sort(
            key=lambda entry: (
                entry[2]["score"]
                if entry[2]["score"] is not None
                else (len(valid_indices), float("inf"))
            )
        )

        best_errors = (
            selections[0][2]["score"][0]
            if selections[0][2]["score"] is not None
            else len(valid_indices)
        )
        eligible = [
            entry for entry in selections
            if entry[2]["score"] is not None
            and entry[2]["score"][0] <= best_errors + 8
        ]
        if not eligible:
            eligible = selections[:1]

        y = torch.as_tensor(y_train, device=device)
        prepared = {}

        for member in range(4):
            now = time.monotonic()
            if now >= deadline - 10.0:
                break

            config, _, selected = eligible[member % len(eligible)]
            key = config["intervals"]
            if key not in prepared:
                features = _Features(X_train, intervals=key)
                full_x = torch.from_numpy(
                    features.transform(X_train)
                ).to(device)
                prepared[key] = (features, full_x)
            features, full_x = prepared[key]

            target_epochs = max(1, selected["epoch"])
            estimate = selected["seconds_per_epoch"] / 0.85
            available = deadline - time.monotonic() - 5.0
            remaining_members = 4 - member
            allocation = min(
                available,
                max(
                    available / remaining_members,
                    1.12 * estimate * target_epochs,
                ),
            )
            if allocation < estimate * min(45, target_epochs):
                break

            result = self._train(
                full_x,
                y,
                config,
                int(seed) + 20011 + member * 1013,
                min(deadline - 5.0, time.monotonic() + allocation),
                target_epochs=target_epochs,
            )

            if result["epoch"] >= min(45, target_epochs):
                model = self._new_model(
                    features.dimension,
                    config,
                    int(seed),
                    torch.device("cpu"),
                )
                model.load_state_dict(result["state"])
                model.requires_grad_(False)
                model.eval()
                self.models.append((features, model))

        if not self.models:
            config, features, result = selections[0]
            model = self._new_model(
                features.dimension, config, int(seed), torch.device("cpu")
            )
            model.load_state_dict(result["state"])
            model.requires_grad_(False)
            model.eval()
            self.models.append((features, model))

        prepared.clear()
        del y
        if "full_x" in locals():
            del full_x
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.inference_mode():
            for features, model in self.models:
                row = torch.from_numpy(features.transform(X_train[:1]))
                model(row)

        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        predictions = np.empty(len(X), dtype=np.int64)
        if self.constant_label is not None:
            predictions.fill(self.constant_label)
            return predictions
        if len(X) == 0:
            return predictions

        for index in range(len(X)):
            row = X[index:index + 1]
            transformed = {}
            probabilities = None
            for features, model in self.models:
                key = id(features)
                if key not in transformed:
                    transformed[key] = torch.from_numpy(
                        features.transform(row)
                    )
                current = F.softmax(model(transformed[key]), dim=1)
                if probabilities is None:
                    probabilities = current
                else:
                    probabilities = probabilities + current
            predictions[index] = int(probabilities.argmax(1).item())
        return predictions
