import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def _continuous_features(x):
    z = x[:, :10]
    aspect = z[:, 1:2] * (math.pi / 180.0)
    hydro = torch.sqrt(z[:, 3:4].square() + z[:, 4:5].square())
    return torch.cat(
        (
            z,
            aspect.sin(),
            aspect.cos(),
            hydro,
            z[:, 0:1] - z[:, 4:5],
            torch.log1p(z[:, 5:6].clamp_min(0)),
            torch.log1p(z[:, 9:10].clamp_min(0)),
        ),
        dim=1,
    )


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * 2)
        self.down = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.up(self.norm(x))
        h = nn.functional.gelu(h)
        h = self.dropout(h)
        return x + 0.5 * self.dropout(self.down(h))


class _Network(nn.Module):
    def __init__(self, statistics, width, dropout, seed):
        super().__init__()
        mean, scale, lower, span = statistics
        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("scale", torch.from_numpy(scale))
        self.register_buffer("lower", torch.from_numpy(lower))
        self.register_buffer("span", torch.from_numpy(span))

        features, bins = lower.shape
        self.numeric_weight = nn.Parameter(torch.empty(features, bins, 12))
        self.numeric_bias = nn.Parameter(torch.zeros(features, 12))
        nn.init.normal_(self.numeric_weight, std=0.06)

        generator = torch.Generator().manual_seed(seed)
        frequencies = torch.randn(features, 8, generator=generator)
        frequencies *= torch.logspace(-0.6, 0.8, 8)[None, :]
        self.frequencies = nn.Parameter(frequencies)
        self.phase = nn.Parameter(torch.zeros(features, 8))

        input_width = features + 44 + features * 12 + features * 16
        self.input = nn.Linear(input_width, width)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(width, dropout) for _ in range(3)]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 7),
        )
        self.linear = nn.Linear(features + 44, 7)

    def forward(self, x):
        numeric = _continuous_features(x)
        standardized = ((numeric - self.mean) / self.scale).clamp(-15, 15)
        piecewise = (
            (numeric.unsqueeze(-1) - self.lower) / self.span
        ).clamp(0, 1)
        embedded = torch.einsum(
            "nfb,fbe->nfe", piecewise, self.numeric_weight
        )
        embedded = embedded + self.numeric_bias

        angles = standardized.unsqueeze(-1) * self.frequencies + self.phase
        periodic = torch.cat((angles.sin(), angles.cos()), dim=-1)
        basic = torch.cat((standardized, x[:, 10:]), dim=1)
        h = self.input(
            torch.cat(
                (basic, embedded.flatten(1), periodic.flatten(1)), dim=1
            )
        )
        for block in self.blocks:
            h = block(h)
        return self.output(h) + self.linear(basic)


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _statistics(x, y, bins, supervised, seed):
        with torch.no_grad():
            numeric = _continuous_features(torch.from_numpy(x)).numpy()

        mean = numeric.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = numeric.std(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(scale, 1e-4)
        lower = np.empty((numeric.shape[1], bins), dtype=np.float32)
        span = np.empty_like(lower)

        for feature in range(numeric.shape[1]):
            column = numeric[:, feature]
            minimum = float(column.min())
            maximum = float(column.max())

            if supervised and maximum > minimum:
                tree = DecisionTreeClassifier(
                    max_leaf_nodes=bins // 2,
                    min_samples_leaf=max(20, len(y) // 250),
                    random_state=seed + feature,
                )
                tree.fit(column[:, None], y)
                thresholds = tree.tree_.threshold[
                    tree.tree_.children_left != -1
                ]
                quantiles = np.quantile(
                    column, np.linspace(0, 1, bins // 2 + 1)
                )
                knots = np.unique(
                    np.concatenate(
                        (quantiles, thresholds, [minimum, maximum])
                    )
                )
            else:
                knots = np.unique(
                    np.quantile(column, np.linspace(0, 1, bins + 1))
                )

            if len(knots) < 2:
                knots = np.array([minimum, minimum + float(scale[feature])])
            if len(knots) > bins + 1:
                positions = np.linspace(0, len(knots) - 1, bins + 1)
                knots = np.interp(
                    positions, np.arange(len(knots)), knots
                )

            count = len(knots) - 1
            lower[feature].fill(float(knots[-1]))
            span[feature].fill(float(scale[feature]))
            lower[feature, :count] = knots[:-1]
            span[feature, :count] = np.maximum(
                np.diff(knots), scale[feature] * 1e-5
            )

        return mean, scale, lower, span

    @staticmethod
    def _snapshot(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    @torch.inference_mode()
    def _evaluate(model, x, y):
        model.eval()
        loss = 0.0
        correct = 0
        for start in range(0, len(y), 512):
            target = y[start:start + 512]
            logits = model(x[start:start + 512])
            loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                )
            )
            correct += int((logits.argmax(1) == target).sum())
        return correct / len(y) - 0.035 * loss / len(y)

    def _train(
        self, model, x, y, epochs, deadline, seed,
        validation=None, schedule_epochs=320,
    ):
        torch.manual_seed(seed)
        if x.is_cuda:
            torch.cuda.manual_seed_all(seed)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0012,
            weight_decay=0.006,
            foreach=False,
        )
        best_state = None
        best_score = -float("inf")
        best_epoch = 0
        completed = 0
        stale = 0

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break

            progress = min(1.0, epoch / max(1, schedule_epochs - 1))
            warmup = min(1.0, (epoch + 1) / 6.0)
            learning_rate = 0.0012 * warmup * (
                0.07 + 0.93 * (1.0 + math.cos(math.pi * progress)) / 2.0
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            model.train()
            order = torch.randperm(len(y), device=x.device)
            finished_epoch = True
            for step, indices in enumerate(order.split(256)):
                if step % 8 == 0 and time.monotonic() >= deadline:
                    finished_epoch = False
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.008
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if not finished_epoch:
                break
            completed = epoch + 1

            if validation is not None:
                score = self._evaluate(model, *validation)
                if score > best_score + 1e-5:
                    best_score = score
                    best_epoch = completed
                    best_state = self._snapshot(model)
                    stale = 0
                else:
                    stale += 1

                if completed >= 110 and stale >= 65:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best_epoch if validation is not None else completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4070.0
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
        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.16,
            stratify=y,
            random_state=seed + 137,
        )
        full_x = torch.as_tensor(x, device=device)
        full_y = torch.as_tensor(y, device=device, dtype=torch.long)
        train_idx = torch.as_tensor(train_indices, device=device)
        valid_idx = torch.as_tensor(valid_indices, device=device)
        train_x = full_x[train_idx]
        train_y = full_y[train_idx]
        valid_x = full_x[valid_idx]
        valid_y = full_y[valid_idx]

        configurations = [
            (64, True, 256, 0.08),
            (64, False, 256, 0.10),
            (96, True, 320, 0.07),
        ]

        for member, (bins, supervised, width, dropout) in enumerate(configurations):
            now = time.monotonic()
            if self.models and now >= deadline - 90:
                break

            member_seed = seed + 1009 * (member + 1)
            member_deadline = now + (
                deadline - now
            ) / (len(configurations) - member)
            selection_deadline = now + 0.46 * (member_deadline - now)

            statistics = self._statistics(
                x[train_indices],
                y[train_indices],
                bins,
                supervised,
                member_seed,
            )
            torch.manual_seed(member_seed)
            selected = _Network(
                statistics, width, dropout, member_seed
            ).to(device)

            selection_start = time.monotonic()
            chosen_epochs = self._train(
                selected,
                train_x,
                train_y,
                epochs=380,
                deadline=selection_deadline,
                seed=member_seed,
                validation=(valid_x, valid_y),
                schedule_epochs=320,
            )
            selection_elapsed = time.monotonic() - selection_start

            if chosen_epochs == 0:
                self.models.append(selected.cpu().eval())
                break

            available = member_deadline - time.monotonic()
            if available < max(20.0, selection_elapsed * 0.3):
                self.models.append(selected.cpu().eval())
                continue

            fallback = selected.cpu().eval()
            statistics = self._statistics(
                x, y, bins, supervised, member_seed
            )
            torch.manual_seed(member_seed)
            model = _Network(
                statistics, width, dropout, member_seed
            ).to(device)

            target_epochs = max(
                20, int(round(chosen_epochs * len(train_indices) / len(y)))
            )
            completed = self._train(
                model,
                full_x,
                full_y,
                epochs=target_epochs,
                deadline=member_deadline,
                seed=member_seed,
                schedule_epochs=max(
                    1, int(round(320 * len(train_indices) / len(y)))
                ),
            )

            if completed >= max(12, int(target_epochs * 0.85)):
                self.models.append(model.cpu().eval())
            else:
                self.models.append(fallback)
            del model, selected, fallback

        del full_x, full_y, train_x, train_y, valid_x, valid_y
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Classifier must be fitted before prediction.")

        x = np.ascontiguousarray(X, dtype=np.float32)
        predictions = np.empty(len(x), dtype=np.int64)

        for index in range(len(x)):
            row = torch.from_numpy(x[index:index + 1])
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            predictions[index] = probabilities.argmax(dim=1).item()

        return predictions
