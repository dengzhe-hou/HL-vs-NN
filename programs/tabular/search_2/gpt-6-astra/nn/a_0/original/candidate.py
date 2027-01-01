import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


def _numeric_features(x):
    a = x[:, :10]
    horizontal = a[:, 3:4]
    vertical = a[:, 4:5]
    road = a[:, 5:6]
    fire = a[:, 9:10]
    return torch.cat(
        (
            a,
            torch.sqrt(horizontal.square() + vertical.square()),
            a[:, 0:1] - vertical,
            horizontal + road,
            horizontal - road,
            horizontal + fire,
            horizontal - fire,
            road + fire,
            road - fire,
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


class _ForestNet(nn.Module):
    def __init__(self, statistics, config):
        super().__init__()
        center, scale, knots = statistics
        self.register_buffer("center", center.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "span", (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-5)
        )

        numeric_count = len(center)
        frequencies = config["frequencies"]
        initial = torch.randn(numeric_count, frequencies)
        initial *= config["frequency_scale"]
        self.frequency = nn.Parameter(initial)
        self.phase = nn.Parameter(torch.zeros(numeric_count, frequencies))

        input_size = (
            numeric_count
            + 44
            + numeric_count * (knots.shape[1] - 1)
            + 2 * numeric_count * frequencies
            + 4
        )
        width = config["width"]
        self.input = nn.Linear(input_size, width)
        self.blocks = nn.Sequential(
            *[
                _ResidualBlock(width, config["dropout"])
                for _ in range(config["depth"])
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 7)
        )

    def forward(self, x):
        numeric = _numeric_features(x)
        standardized = ((numeric - self.center) / self.scale).clamp(-10, 10)
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) / self.span
        ).clamp(0, 1)
        periodic = (
            standardized.unsqueeze(-1) * self.frequency.unsqueeze(0)
            + self.phase.unsqueeze(0)
        ) * (2.0 * math.pi)
        angle = x[:, 1:2] * (math.pi / 180.0)
        slope = x[:, 2:3] * (math.pi / 180.0)
        features = torch.cat(
            (
                standardized,
                x[:, 10:],
                piecewise.flatten(1),
                periodic.sin().flatten(1),
                periodic.cos().flatten(1),
                angle.sin(),
                angle.cos(),
                slope.sin() * angle.sin(),
                slope.sin() * angle.cos(),
            ),
            dim=1,
        )
        return self.head(self.blocks(self.input(features)))


class Classifier:
    def __init__(self):
        self.models = []
        self.constant_label = None

    @staticmethod
    def _statistics(x, intervals):
        numeric = _numeric_features(torch.from_numpy(x)).numpy().astype(np.float64)
        center = numeric.mean(axis=0).astype(np.float32)
        scale = np.maximum(numeric.std(axis=0), 1.0).astype(np.float32)
        knots = np.quantile(
            numeric, np.linspace(0.0, 1.0, intervals + 1), axis=0
        ).T.astype(np.float32)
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

    @staticmethod
    def _new_model(statistics, config, seed, device):
        torch.manual_seed(int(seed))
        return _ForestNet(statistics, config).to(device)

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
        model = self._new_model(statistics, config, seed, x.device)
        average = self._new_model(statistics, config, seed, x.device)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        average.eval()

        regular_parameters = []
        embedding_parameters = []
        for name, parameter in model.named_parameters():
            if name in ("frequency", "phase"):
                embedding_parameters.append(parameter)
            else:
                regular_parameters.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": regular_parameters, "weight_decay": config["decay"]},
                {"params": embedding_parameters, "weight_decay": 0.0},
            ],
            lr=config["lr"],
            foreach=False,
        )
        generator = torch.Generator(device=x.device)
        generator.manual_seed(int(seed) + 7919)
        maximum_epochs = config["epochs"] if target_epochs is None else target_epochs
        best_state = None
        best_epoch = 0
        best_key = None
        last_improvement = 0
        completed = 0
        epoch_times = []
        batch_size = 256

        for epoch in range(maximum_epochs):
            now = time.monotonic()
            if now >= deadline:
                break
            if epoch_times and now + 1.15 * np.mean(epoch_times[-5:]) >= deadline:
                break
            epoch_start = now

            warmup = min(1.0, (epoch + 1) / 6.0)
            progress = min(
                1.0, max(0.0, (epoch - 6) / max(1, config["epochs"] - 6))
            )
            lr = config["lr"] * warmup * (
                0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            permutation = torch.randperm(
                len(y), device=x.device, generator=generator
            )
            finished = True
            for step, indices in enumerate(permutation.split(batch_size)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    finished = False
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = F.cross_entropy(
                    logits, y[indices], label_smoothing=config["smoothing"]
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=False)
                optimizer.step()

            if not finished:
                break

            completed = epoch + 1
            with torch.no_grad():
                decay = 0.85 if completed > 15 else 0.0
                for destination, source in zip(
                    average.parameters(), model.parameters()
                ):
                    destination.lerp_(source, 1.0 - decay)

            if validation is not None and (
                completed % 3 == 0 or completed == maximum_epochs
            ):
                vx, vy = validation
                with torch.inference_mode():
                    outputs = torch.cat(
                        [average(part) for part in vx.split(512)], dim=0
                    )
                    error = int((outputs.argmax(1) != vy).sum().item())
                    cross_entropy = float(F.cross_entropy(outputs, vy).item())
                key = (error, cross_entropy)
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = completed
                    last_improvement = completed
                    best_state = self._copy_state(average)
                if completed >= 180 and completed - last_improvement >= 105:
                    epoch_times.append(time.monotonic() - epoch_start)
                    break

            if x.device.type == "cuda":
                torch.cuda.synchronize(x.device)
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

    def _install(self, statistics, config, result, seed):
        model = self._new_model(
            statistics, config, seed, torch.device("cpu")
        )
        model.load_state_dict(result["state"])
        model.eval()
        model.requires_grad_(False)
        self.models.append(model)

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        deadline = start + 4030.0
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

        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.models = []
        self.constant_label = None

        unique = np.unique(y_train)
        if len(unique) == 1:
            self.constant_label = int(unique[0])
            return self

        counts = np.bincount(y_train, minlength=7)
        stratify = y_train if counts[counts > 0].min() >= 2 else None
        training_indices, validation_indices = train_test_split(
            np.arange(len(y_train)),
            test_size=0.15,
            random_state=int(seed) + 137,
            stratify=stratify,
        )

        x = torch.as_tensor(X_train, device=device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=device)
        ti = torch.as_tensor(training_indices, device=device)
        vi = torch.as_tensor(validation_indices, device=device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        configurations = [
            {
                "intervals": 32,
                "width": 256,
                "depth": 3,
                "dropout": 0.10,
                "frequencies": 12,
                "frequency_scale": 0.45,
                "lr": 0.0010,
                "decay": 0.0002,
                "smoothing": 0.005,
                "epochs": 480,
            },
            {
                "intervals": 48,
                "width": 256,
                "depth": 3,
                "dropout": 0.15,
                "frequencies": 12,
                "frequency_scale": 1.0,
                "lr": 0.0009,
                "decay": 0.0003,
                "smoothing": 0.01,
                "epochs": 480,
            },
        ]

        selections = []
        selection_deadline = start + 1450.0
        for index, config in enumerate(configurations):
            now = time.monotonic()
            if now >= selection_deadline:
                break
            local_deadline = now + (
                selection_deadline - now
            ) / (len(configurations) - index)
            statistics = self._statistics(
                X_train[training_indices], config["intervals"]
            )
            result = self._train(
                tx,
                ty,
                statistics,
                config,
                int(seed) + 1009 * index,
                local_deadline,
                validation=(vx, vy),
            )
            if result["epoch"] > 0:
                selections.append((config, statistics, result))

        del tx, ty, vx, vy, ti, vi

        if not selections:
            raise RuntimeError("Training budget exhausted before completing an epoch.")

        selections.sort(
            key=lambda item: (
                item[2]["score"]
                if item[2]["score"] is not None
                else (len(validation_indices), float("inf"))
            )
        )

        eligible = [selections[0]]
        if len(selections) > 1:
            best_score = selections[0][2]["score"]
            other_score = selections[1][2]["score"]
            if (
                best_score is not None
                and other_score is not None
                and other_score[0] <= best_score[0] + 12
            ):
                eligible.append(selections[1])

        full_statistics = {}
        for config, _, _ in eligible:
            intervals = config["intervals"]
            if intervals not in full_statistics:
                full_statistics[intervals] = self._statistics(X_train, intervals)

        for member in range(4):
            now = time.monotonic()
            if deadline - now < 10.0:
                break
            config, _, selected = eligible[member % len(eligible)]
            statistics = full_statistics[config["intervals"]]
            target_epochs = max(30, selected["epoch"])
            estimated_epoch = selected["seconds_per_epoch"] / 0.85
            available = deadline - now - 3.0
            allocation = min(
                available,
                max(
                    available / (4 - member),
                    estimated_epoch * target_epochs * 1.10,
                ),
            )
            if allocation < estimated_epoch * min(30, target_epochs):
                break

            result = self._train(
                x,
                y,
                statistics,
                config,
                int(seed) + 20011 + 1013 * member,
                min(deadline - 2.0, now + allocation),
                target_epochs=target_epochs,
            )
            if result["epoch"] >= min(30, target_epochs):
                self._install(statistics, config, result, int(seed))

        if not self.models:
            config, statistics, result = selections[0]
            self._install(statistics, config, result, int(seed))

        del x, y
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

        for index in range(len(X)):
            row = torch.from_numpy(
                np.array(X[index:index + 1], dtype=np.float32, copy=True)
            )
            probabilities = torch.zeros((1, 7), dtype=torch.float32)
            for model in self.models:
                probabilities.add_(F.softmax(model(row), dim=1))
            predictions[index] = probabilities.argmax(dim=1).item()
        return predictions
