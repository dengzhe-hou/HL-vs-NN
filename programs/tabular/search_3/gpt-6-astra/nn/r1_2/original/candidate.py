import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, lower, span, mean, scale, width, dropout, seed):
        super().__init__()
        self.register_buffer("lower", torch.tensor(lower, dtype=torch.float32))
        self.register_buffer("span", torch.tensor(span, dtype=torch.float32))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

        generator = torch.Generator().manual_seed(seed)
        frequencies = torch.randn(10, 8, generator=generator)
        frequencies *= torch.logspace(-0.7, 0.65, 8).unsqueeze(0)
        self.register_buffer("frequencies", frequencies)

        bins = lower.shape[1]
        self.numeric_weight = nn.Parameter(torch.empty(10, bins, 16))
        nn.init.normal_(self.numeric_weight, std=0.08)
        self.numeric_bias = nn.Parameter(torch.zeros(10, 16))

        self.input = nn.Linear(54 + 160 + 160, width)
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

    def forward(self, x):
        numeric = x[:, :10]
        standardized = (numeric - self.mean) / self.scale
        piecewise = (
            (numeric.unsqueeze(-1) - self.lower) / self.span
        ).clamp(0.0, 1.0)
        embedded = (
            piecewise.unsqueeze(-1) * self.numeric_weight.unsqueeze(0)
        ).sum(2) + self.numeric_bias

        angles = standardized.unsqueeze(-1) * self.frequencies
        periodic = torch.cat((angles.sin(), angles.cos()), dim=-1)
        features = torch.cat(
            (
                standardized,
                x[:, 10:],
                embedded.flatten(1),
                periodic.flatten(1),
            ),
            dim=1,
        )
        h = self.input(features)
        for block in self.blocks:
            h = h + 0.5 * block(h)
        return self.output(h)


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _statistics(x, bins):
        numeric = np.asarray(x[:, :10], dtype=np.float32)
        mean = numeric.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = numeric.std(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(scale, 1.0)

        quantiles = np.linspace(0.0, 1.0, bins + 1)
        knots = np.quantile(numeric, quantiles, axis=0).T.astype(np.float32)
        lower = knots[:, :-1].copy()
        span = np.maximum(
            knots[:, 1:] - lower, scale[:, None] * 1e-5
        ).astype(np.float32)
        return lower, span, mean, scale

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    def _validation_loss(model, x, y):
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for start in range(0, len(y), 1024):
                logits = model(x[start:start + 1024])
                loss = nn.functional.cross_entropy(
                    logits, y[start:start + 1024], reduction="sum"
                )
                total += float(loss)
        return total / len(y)

    def _train(
        self, model, x, y, epochs, deadline, seed,
        validation=None, schedule_epochs=360
    ):
        torch.manual_seed(seed)
        if x.is_cuda:
            torch.cuda.manual_seed_all(seed)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0015, weight_decay=0.008
        )
        best_state = None
        best_loss = float("inf")
        best_epoch = 0
        stale = 0
        completed = 0
        batch_size = 256

        for epoch in range(epochs):
            if epoch and time.monotonic() >= deadline:
                break

            warmup = min(1.0, (epoch + 1) / 8.0)
            progress = min(1.0, epoch / max(1, schedule_epochs - 1))
            lr = 0.0015 * warmup * (
                0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            order = torch.randperm(len(y), device=x.device)
            for indices in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.015
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            completed = epoch + 1
            if validation is not None:
                value = self._validation_loss(model, *validation)
                if value < best_loss - 0.0001:
                    best_loss = value
                    best_epoch = completed
                    best_state = self._snapshot(model)
                    stale = 0
                else:
                    stale += 1
                if completed >= 100 and stale >= 55:
                    break

        if validation is not None and best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        return best_epoch if validation is not None else completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4080.0

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.models = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        all_indices = np.arange(len(y))
        train_indices, valid_indices = train_test_split(
            all_indices,
            test_size=0.18,
            stratify=y,
            random_state=seed + 137,
        )

        full_x = torch.as_tensor(x, device=device)
        full_y = torch.as_tensor(y, dtype=torch.long, device=device)
        train_idx = torch.as_tensor(
            train_indices, dtype=torch.long, device=device
        )
        valid_idx = torch.as_tensor(
            valid_indices, dtype=torch.long, device=device
        )
        train_x, train_y = full_x[train_idx], full_y[train_idx]
        valid_x, valid_y = full_x[valid_idx], full_y[valid_idx]

        configurations = [
            (32, 256, 0.08),
            (48, 256, 0.10),
            (24, 320, 0.06),
        ]

        for member, (bins, width, dropout) in enumerate(configurations):
            if self.models and time.monotonic() >= deadline - 30.0:
                break

            member_seed = seed + 1009 * (member + 1)
            remaining_members = len(configurations) - member
            available = max(1.0, deadline - time.monotonic())
            member_deadline = time.monotonic() + available / remaining_members
            selection_deadline = time.monotonic() + (
                member_deadline - time.monotonic()
            ) * 0.52

            torch.manual_seed(member_seed)
            selection_statistics = self._statistics(x[train_indices], bins)
            selected = _Network(
                *selection_statistics, width, dropout, member_seed
            ).to(device)

            chosen_epochs = self._train(
                selected,
                train_x,
                train_y,
                epochs=360,
                deadline=selection_deadline,
                seed=member_seed,
                validation=(valid_x, valid_y),
                schedule_epochs=360,
            )
            chosen_epochs = max(20, chosen_epochs)

            if time.monotonic() >= member_deadline - 10.0:
                self.models.append(selected.cpu().eval())
                continue

            del selected
            torch.manual_seed(member_seed)
            full_statistics = self._statistics(x, bins)
            model = _Network(
                *full_statistics, width, dropout, member_seed
            ).to(device)

            self._train(
                model,
                full_x,
                full_y,
                epochs=chosen_epochs,
                deadline=member_deadline,
                seed=member_seed,
                validation=None,
                schedule_epochs=360,
            )
            self.models.append(model.cpu().eval())

        del full_x, full_y, train_x, train_y, valid_x, valid_y
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Classifier must be fitted before prediction.")

        x = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(x), dtype=np.int64)

        # A fixed singleton computation makes predictions independent of
        # batch size, sample order, and surrounding samples.
        for index in range(len(x)):
            row = torch.from_numpy(x[index:index + 1])
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = int(probabilities.argmax(dim=1).item())

        return result
