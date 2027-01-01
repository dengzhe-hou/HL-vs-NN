import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


class _Network(nn.Module):
    def __init__(self, statistics, width, dropout, seed):
        super().__init__()
        lower, span, mean, scale = statistics
        self.register_buffer("lower", torch.from_numpy(lower))
        self.register_buffer("span", torch.from_numpy(span))
        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("scale", torch.from_numpy(scale))

        generator = torch.Generator().manual_seed(seed)
        frequencies = torch.randn(10, 8, generator=generator)
        frequencies *= torch.logspace(-0.5, 0.8, 8)[None, :]
        self.frequencies = nn.Parameter(frequencies)

        bins = lower.shape[1]
        self.numeric_weight = nn.Parameter(torch.empty(10, bins, 16))
        nn.init.normal_(self.numeric_weight, std=0.035)
        self.numeric_bias = nn.Parameter(torch.zeros(10, 16))

        self.input = nn.Linear(54 + 160 + 160 + 8, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
                nn.Dropout(dropout),
            )
            for _ in range(3)
        ])
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 7),
        )
        self.linear_output = nn.Linear(54, 7)

    def forward(self, x):
        numeric = x[:, :10]
        standardized = (numeric - self.mean) / self.scale
        ramps = (
            (numeric.unsqueeze(-1) - self.lower) / self.span
        ).clamp(0.0, 1.0)
        embedded = torch.einsum(
            "bfi,fie->bfe", ramps, self.numeric_weight
        ) + self.numeric_bias

        angles = standardized.unsqueeze(-1) * self.frequencies
        periodic = torch.cat((angles.sin(), angles.cos()), dim=-1)

        aspect = numeric[:, 1] * (math.pi / 180.0)
        slope = numeric[:, 2] * (math.pi / 180.0)
        horizontal = numeric[:, 3]
        vertical = numeric[:, 4]
        extras = torch.stack(
            (
                aspect.sin(),
                aspect.cos(),
                slope.sin() * aspect.sin(),
                slope.sin() * aspect.cos(),
                torch.log1p(horizontal.clamp_min(0.0)) / 7.0,
                vertical.sign() * torch.log1p(vertical.abs()) / 6.0,
                torch.log1p(numeric[:, 5].clamp_min(0.0)) / 9.0,
                torch.log1p(numeric[:, 9].clamp_min(0.0)) / 9.0,
            ),
            dim=1,
        )

        base = torch.cat((standardized, x[:, 10:]), dim=1)
        features = torch.cat(
            (base, embedded.flatten(1), periodic.flatten(1), extras),
            dim=1,
        )
        h = self.input(features)
        for block in self.blocks:
            h = h + 0.5 * block(h)
        return self.output(h) + self.linear_output(base)


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _statistics(x, y, bins, seed, supervised):
        numeric = np.asarray(x[:, :10], dtype=np.float32)
        mean = numeric.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = numeric.std(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(scale, 1.0)

        lower = np.empty((10, bins), dtype=np.float32)
        span = np.empty((10, bins), dtype=np.float32)

        for feature in range(10):
            values = numeric[:, feature]
            minimum = float(values.min())
            maximum = float(values.max())

            if supervised and maximum > minimum:
                leaves = max(8, bins // 2)
                tree = DecisionTreeClassifier(
                    max_leaf_nodes=leaves,
                    min_samples_leaf=max(20, len(y) // 220),
                    random_state=(seed + feature) % (2**32),
                )
                tree.fit(values.reshape(-1, 1), y)
                thresholds = tree.tree_.threshold[
                    tree.tree_.children_left >= 0
                ]
                quantiles = np.quantile(
                    values, np.linspace(0.0, 1.0, bins - leaves + 2)
                )
                knots = np.unique(
                    np.concatenate(([minimum], thresholds, quantiles, [maximum]))
                )
            else:
                knots = np.unique(
                    np.quantile(values, np.linspace(0.0, 1.0, bins + 1))
                )

            if len(knots) > bins + 1:
                positions = np.linspace(0, len(knots) - 1, bins + 1)
                knots = knots[np.rint(positions).astype(np.int64)]

            count = max(0, len(knots) - 1)
            lower[feature].fill(maximum)
            span[feature].fill(scale[feature])
            if count:
                lower[feature, :count] = knots[:-1]
                span[feature, :count] = np.maximum(
                    np.diff(knots), scale[feature] * 1e-5
                )

        return lower, span, mean, scale

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    @torch.inference_mode()
    def _validate(model, x, y):
        model.eval()
        loss_sum = torch.zeros((), device=x.device)
        correct = torch.zeros((), device=x.device)
        for start in range(0, len(y), 1024):
            target = y[start:start + 1024]
            logits = model(x[start:start + 1024])
            loss_sum += nn.functional.cross_entropy(
                logits, target, reduction="sum"
            )
            correct += (logits.argmax(1) == target).sum()
        loss = float(loss_sum) / len(y)
        error = 1.0 - float(correct) / len(y)
        return loss + 0.5 * error

    def _train(
        self, model, x, y, epochs, schedule_epochs, deadline,
        seed, validation=None, learning_rate=0.0015,
    ):
        torch.manual_seed(seed)
        if x.is_cuda:
            torch.cuda.manual_seed_all(seed)

        decay = []
        no_decay = []
        for name, parameter in model.named_parameters():
            if parameter.ndim < 2 or "frequencies" in name:
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.006},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )

        best_state = None
        best_score = float("inf")
        best_epoch = 0
        completed = 0
        stale = 0
        epoch_duration = 0.0
        averaged = None
        average_count = 0
        average_start = max(1, epochs - min(20, max(4, epochs // 8)))

        for epoch in range(epochs):
            now = time.monotonic()
            if now + max(1.0, 1.2 * epoch_duration) >= deadline:
                break
            epoch_started = now

            warmup = min(1.0, (epoch + 1) / 6.0)
            progress = min(1.0, epoch / max(1, schedule_epochs - 1))
            lr = learning_rate * warmup * (
                0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            order = torch.randperm(len(y), device=x.device)
            finished = True
            for batch_number, indices in enumerate(order.split(256)):
                if batch_number % 8 == 0 and time.monotonic() >= deadline:
                    finished = False
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.008
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if not finished:
                break

            completed = epoch + 1
            if validation is not None:
                score = self._validate(model, *validation)
                if score < best_score - 0.00015:
                    best_score = score
                    best_epoch = completed
                    best_state = self._snapshot(model)
                    stale = 0
                else:
                    stale += 1
                if completed >= 110 and stale >= 65:
                    break
            elif completed >= average_start:
                with torch.no_grad():
                    if averaged is None:
                        averaged = {
                            name: parameter.detach().clone()
                            for name, parameter in model.named_parameters()
                        }
                        average_count = 1
                    else:
                        average_count += 1
                        for name, parameter in model.named_parameters():
                            averaged[name].lerp_(
                                parameter.detach(), 1.0 / average_count
                            )

            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            epoch_duration = time.monotonic() - epoch_started

        if best_state is not None:
            model.load_state_dict(best_state)
        elif averaged is not None and average_count >= 4:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(averaged[name])

        model.eval()
        return best_epoch if validation is not None else completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        seed = int(seed) % (2**32)
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.models = []
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.set_per_process_memory_fraction(0.88, device)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        full_x = torch.as_tensor(x, device=device)
        full_y = torch.as_tensor(y, dtype=torch.long, device=device)

        configurations = [
            (48, 256, 0.07, True),
            (64, 256, 0.09, True),
            (40, 288, 0.06, False),
        ]

        _, class_counts = np.unique(y, return_counts=True)
        validation_size = int(math.ceil(0.16 * len(y)))
        can_stratify = (
            class_counts.min() >= 2
            and validation_size >= len(class_counts)
            and len(y) - validation_size >= len(class_counts)
        )

        for member, (bins, width, dropout, supervised) in enumerate(configurations):
            now = time.monotonic()
            if self.models and now >= deadline - 45.0:
                break

            member_seed = (seed + 1009 * (member + 1)) % (2**32)
            remaining = len(configurations) - member
            member_deadline = now + (deadline - now) / remaining
            selection_deadline = now + (member_deadline - now) * 0.54

            train_indices, valid_indices = train_test_split(
                np.arange(len(y)),
                test_size=0.16,
                stratify=y if can_stratify else None,
                random_state=(seed + 137 + member * 31) % (2**32),
            )
            train_idx = torch.as_tensor(
                train_indices, dtype=torch.long, device=device
            )
            valid_idx = torch.as_tensor(
                valid_indices, dtype=torch.long, device=device
            )
            train_x = full_x[train_idx]
            train_y = full_y[train_idx]
            valid_x = full_x[valid_idx]
            valid_y = full_y[valid_idx]

            torch.manual_seed(member_seed)
            statistics = self._statistics(
                x[train_indices], y[train_indices],
                bins, member_seed, supervised,
            )
            selected = _Network(
                statistics, width, dropout, member_seed
            ).to(device)

            chosen_epochs = self._train(
                selected, train_x, train_y,
                epochs=400,
                schedule_epochs=400,
                deadline=selection_deadline,
                seed=member_seed,
                validation=(valid_x, valid_y),
            )
            chosen_epochs = max(25, chosen_epochs)
            del train_x, train_y, valid_x, valid_y, train_idx, valid_idx

            if time.monotonic() >= member_deadline - 20.0:
                self.models.append(selected.cpu().eval())
                continue

            fallback_state = self._snapshot(selected)
            del selected

            torch.manual_seed(member_seed)
            statistics = self._statistics(
                x, y, bins, member_seed, supervised
            )
            model = _Network(
                statistics, width, dropout, member_seed
            ).to(device)
            completed = self._train(
                model, full_x, full_y,
                epochs=chosen_epochs,
                schedule_epochs=400,
                deadline=member_deadline - 3.0,
                seed=member_seed,
            )

            if completed < max(15, int(chosen_epochs * 0.65)):
                model.load_state_dict(fallback_state)
            self.models.append(model.cpu().eval())
            del fallback_state, model

        del full_x, full_y
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Classifier must be fitted before prediction.")

        x = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(x), dtype=np.int64)

        for index in range(len(x)):
            row = torch.from_numpy(x[index:index + 1])
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = int(probabilities.argmax(dim=1).item())

        return result
