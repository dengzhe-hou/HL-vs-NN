import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import train_test_split


def _continuous_features(x):
    elevation = x[:, 0]
    horizontal = x[:, 3]
    vertical = x[:, 4]
    road = x[:, 5]
    fire = x[:, 9]
    extras = torch.stack(
        (
            elevation - vertical,
            torch.sqrt(horizontal.square() + vertical.square()),
            torch.log1p(horizontal.clamp_min(0)),
            torch.sign(vertical) * torch.log1p(vertical.abs()),
            torch.log1p(road.clamp_min(0)),
            torch.log1p(fire.clamp_min(0)),
            road - fire,
            x[:, 6] - x[:, 8],
        ),
        dim=1,
    )
    return torch.cat((x[:, :10], extras), dim=1)


class _Block(nn.Module):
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
            "span", (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-4)
        )
        n_features = len(center)
        intervals = knots.shape[1] - 1
        embedding = config["embedding"]
        self.piecewise_weight = nn.Parameter(
            torch.empty(n_features, intervals, embedding)
        )
        nn.init.normal_(self.piecewise_weight, std=1.0 / math.sqrt(intervals))

        self.frequency = nn.Parameter(
            torch.randn(10, config["frequencies"]) * config["frequency_scale"]
        )
        input_size = (
            n_features
            + 44
            + 2
            + n_features * embedding
            + 20 * config["frequencies"]
        )
        width = config["width"]
        self.input = nn.Linear(input_size, width)
        self.blocks = nn.Sequential(
            *[_Block(width, config["dropout"]) for _ in range(3)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 7)
        )

    def forward(self, x):
        numeric = _continuous_features(x)
        standardized = ((numeric - self.center) / self.scale).clamp(-10, 10)
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) / self.span
        ).clamp(0, 1)
        embedded = torch.einsum(
            "bni,nie->bne", piecewise, self.piecewise_weight
        ).flatten(1)
        phase = (
            standardized[:, :10].unsqueeze(-1)
            * self.frequency
            * (2.0 * math.pi)
        )
        angle = x[:, 1:2] * (math.pi / 180.0)
        features = torch.cat(
            (
                standardized,
                x[:, 10:],
                angle.sin(),
                angle.cos(),
                embedded,
                phase.sin().flatten(1),
                phase.cos().flatten(1),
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
        with torch.no_grad():
            numeric = _continuous_features(torch.from_numpy(x)).numpy()
        center = numeric.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(
            numeric.std(axis=0, dtype=np.float64), 1.0
        ).astype(np.float32)
        knots = np.quantile(
            numeric, np.linspace(0, 1, intervals + 1), axis=0
        ).T.astype(np.float32)
        return (
            torch.from_numpy(center),
            torch.from_numpy(scale),
            torch.from_numpy(knots.copy()),
        )

    @staticmethod
    def _state(model):
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

    @staticmethod
    def _model(statistics, config, seed, device):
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
        model = self._model(statistics, config, seed, x.device)
        average = self._model(statistics, config, seed, x.device)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        average.eval()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            foreach=True,
        )
        generator = torch.Generator(device=x.device)
        generator.manual_seed(int(seed) + 7919)
        total_epochs = (
            config["epochs"] if target_epochs is None else int(target_epochs)
        )
        best_state = None
        best_key = None
        best_epoch = 0
        completed = 0
        last_improvement = 0
        epoch_times = []

        for epoch in range(total_epochs):
            now = time.monotonic()
            estimated = np.mean(epoch_times[-5:]) if epoch_times else 0.0
            if now + estimated * 1.2 >= deadline:
                break
            epoch_start = now
            warmup = min(1.0, (epoch + 1) / 6.0)
            progress = max(
                0.0, (epoch - 6) / max(1, config["epochs"] - 6)
            )
            rate = config["lr"] * warmup * (
                0.05 + 0.475 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = rate

            model.train()
            order = torch.randperm(
                len(y), generator=generator, device=x.device
            )
            finished = True
            for step, indices in enumerate(order.split(256)):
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
                decay = 0.85 if completed > 15 else 0.0
                for destination, source in zip(
                    average.parameters(), model.parameters()
                ):
                    destination.lerp_(source, 1.0 - decay)

            if validation is not None and (
                completed % 3 == 0 or completed == total_epochs
            ):
                vx, vy = validation
                with torch.inference_mode():
                    logits = torch.cat(
                        [average(part) for part in vx.split(1024)]
                    )
                    errors = int((logits.argmax(1) != vy).sum().item())
                    loss_value = float(F.cross_entropy(logits, vy).item())
                key = (errors, loss_value)
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = completed
                    best_state = self._state(average)
                    last_improvement = completed
                if completed >= 180 and completed - last_improvement >= 105:
                    epoch_times.append(time.monotonic() - epoch_start)
                    break

            if x.device.type == "cuda":
                torch.cuda.synchronize(x.device)
            epoch_times.append(time.monotonic() - epoch_start)

        if validation is None or best_state is None:
            best_state = self._state(average)
            best_epoch = completed
        return {
            "state": best_state,
            "epoch": best_epoch,
            "score": best_key,
            "seconds_per_epoch": (
                float(np.mean(epoch_times)) if epoch_times else 1.0
            ),
        }

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        deadline = start + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.models = []
        self.constant_label = None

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
        labels = np.unique(y_train)
        if len(labels) == 1:
            self.constant_label = int(labels[0])
            return self

        indices = np.arange(len(y_train))
        counts = np.bincount(y_train, minlength=7)
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.15,
            random_state=int(seed) + 137,
            stratify=y_train if counts[counts > 0].min() >= 2 else None,
        )
        x = torch.as_tensor(X_train, device=device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=device)
        ti = torch.as_tensor(train_indices, device=device)
        vi = torch.as_tensor(valid_indices, device=device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        configurations = [
            {
                "intervals": 32,
                "embedding": 12,
                "frequencies": 12,
                "frequency_scale": 0.45,
                "width": 256,
                "dropout": 0.10,
                "lr": 0.0010,
                "weight_decay": 0.0003,
                "smoothing": 0.005,
                "epochs": 480,
            },
            {
                "intervals": 64,
                "embedding": 12,
                "frequencies": 16,
                "frequency_scale": 0.9,
                "width": 256,
                "dropout": 0.15,
                "lr": 0.0008,
                "weight_decay": 0.0005,
                "smoothing": 0.01,
                "epochs": 480,
            },
        ]
        selections = []
        selection_deadline = start + 1450.0

        for index, config in enumerate(configurations):
            now = time.monotonic()
            if now + 5.0 >= selection_deadline:
                break
            local_deadline = now + (
                selection_deadline - now
            ) / (len(configurations) - index)
            statistics = self._statistics(
                X_train[train_indices], config["intervals"]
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
            raise RuntimeError("No training epoch completed within the fit budget.")

        selections.sort(
            key=lambda entry: (
                entry[2]["score"]
                if entry[2]["score"] is not None
                else (len(valid_indices), float("inf"))
            )
        )
        best_error = (
            selections[0][2]["score"][0]
            if selections[0][2]["score"] is not None
            else len(valid_indices)
        )
        eligible = [
            entry
            for entry in selections
            if entry[2]["score"] is not None
            and entry[2]["score"][0] <= best_error + 12
        ]
        if not eligible:
            eligible = selections[:1]

        config, statistics, result = selections[0]
        estimate = result["seconds_per_epoch"] / 0.85 * result["epoch"]
        remaining = max(0.0, deadline - time.monotonic() - 10.0)
        member_count = max(1, min(4, int(remaining / max(estimate * 1.1, 1.0))))

        for member in range(member_count):
            now = time.monotonic()
            if deadline - now < 5.0:
                break
            config, _, selected = eligible[member % len(eligible)]
            statistics = self._statistics(X_train, config["intervals"])
            target_epochs = max(1, selected["epoch"])
            allocation = (deadline - now - 5.0) / (member_count - member)
            result = self._train(
                x,
                y,
                statistics,
                config,
                int(seed) + 20011 + 1013 * member,
                min(deadline - 3.0, now + allocation),
                target_epochs=target_epochs,
            )
            if result["epoch"] >= min(30, target_epochs):
                model = self._model(
                    statistics, config, seed, torch.device("cpu")
                )
                model.load_state_dict(result["state"])
                model.eval()
                model.requires_grad_(False)
                self.models.append(model)

        if not self.models:
            config, statistics, result = selections[0]
            model = self._model(
                statistics, config, seed, torch.device("cpu")
            )
            model.load_state_dict(result["state"])
            model.eval()
            model.requires_grad_(False)
            self.models.append(model)

        del x, y, selections, eligible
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
            predictions[index] = int(probabilities.argmax(dim=1).item())
        return predictions
