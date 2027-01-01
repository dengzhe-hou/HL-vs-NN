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
        self.first = nn.Linear(width, width * 2)
        self.second = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.first(self.norm(x))
        z = self.dropout(F.silu(z))
        z = self.dropout(self.second(z))
        return x + z * 0.5


class _Network(nn.Module):
    def __init__(self, bins, width, depth, dropout, embedding_dim=16):
        super().__init__()
        self.bins = bins
        self.embedding_dim = embedding_dim

        self.knots = nn.Parameter(torch.empty(10, bins + 1, embedding_dim))
        nn.init.normal_(self.knots, std=0.15)

        self.frequencies = nn.Parameter(torch.randn(10, 8) * 1.5)
        self.register_buffer(
            "column_offsets",
            torch.arange(10, dtype=torch.long) * (bins + 1),
        )

        input_dim = 64 + 10 * embedding_dim + 160
        self.input_layer = nn.Linear(input_dim, width)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(width, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_layer = nn.Linear(width, 7)

    def forward(self, x):
        continuous = x[:, :10]
        positions = x[:, 10:20] * self.bins
        lower = positions.long().clamp(0, self.bins - 1)
        fraction = (positions - lower.to(positions.dtype)).unsqueeze(-1)

        table = self.knots.reshape(-1, self.embedding_dim)
        indices = lower + self.column_offsets
        left = F.embedding(indices, table)
        right = F.embedding(indices + 1, table)
        piecewise = (left + fraction * (right - left)).flatten(1)

        angles = continuous.unsqueeze(-1) * self.frequencies.unsqueeze(0)
        periodic = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        features = torch.cat((x, piecewise, periodic.flatten(1)), dim=1)

        h = F.silu(self.input_layer(features))
        for block in self.blocks:
            h = block(h)
        return self.output_layer(self.output_norm(h))


class Classifier:
    def __init__(self):
        self.models = []

    def _fit_preprocessor(self, X):
        continuous = np.asarray(X[:, :10], dtype=np.float64)
        self.medians = np.nanmedian(continuous, axis=0)
        self.medians = np.where(np.isfinite(self.medians), self.medians, 0.0)

        continuous = np.where(
            np.isfinite(continuous), continuous, self.medians
        )
        self.mean = continuous.mean(axis=0)
        self.scale = continuous.std(axis=0)
        self.scale = np.maximum(self.scale, 1e-5)

        probabilities = np.linspace(0.0, 1.0, 129)
        self.quantiles = []
        self.quantile_positions = []

        for column in range(10):
            values = np.quantile(continuous[:, column], probabilities)
            unique, first, counts = np.unique(
                values, return_index=True, return_counts=True
            )
            positions = (
                probabilities[first] + probabilities[first + counts - 1]
            ) * 0.5
            if len(unique) == 1:
                unique = np.array([unique[0] - 1.0, unique[0] + 1.0])
                positions = np.array([0.0, 1.0])
            else:
                positions[0] = 0.0
                positions[-1] = 1.0
            self.quantiles.append(unique)
            self.quantile_positions.append(positions)

    def _transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        result = np.empty((len(X), 64), dtype=np.float32)

        continuous = np.asarray(X[:, :10], dtype=np.float64)
        continuous = np.where(
            np.isfinite(continuous), continuous, self.medians
        )
        result[:, :10] = np.clip(
            (continuous - self.mean) / self.scale, -12.0, 12.0
        )

        for column in range(10):
            result[:, 10 + column] = np.interp(
                continuous[:, column],
                self.quantiles[column],
                self.quantile_positions[column],
            )

        result[:, 20:] = np.nan_to_num(
            X[:, 10:], nan=0.0, posinf=1.0, neginf=0.0
        )
        return result

    @staticmethod
    def _split(y, seed):
        rng = np.random.default_rng(seed)
        training, validation = [], []
        for label in np.unique(y):
            indices = np.flatnonzero(y == label)
            rng.shuffle(indices)
            count = min(len(indices) - 1, max(1, int(len(indices) * 0.15)))
            if count > 0:
                validation.extend(indices[:count])
                training.extend(indices[count:])
            else:
                training.extend(indices)
        training = np.asarray(training, dtype=np.int64)
        validation = np.asarray(validation, dtype=np.int64)
        rng.shuffle(training)
        rng.shuffle(validation)
        return training, validation

    @staticmethod
    def _seed(seed):
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    @staticmethod
    def _learning_rate(epoch, maximum_epochs, peak):
        if epoch < 8:
            return peak * (epoch + 1) / 8.0
        progress = min(1.0, (epoch - 8) / max(1, maximum_epochs - 8))
        return peak * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def _train_epoch(self, model, optimizer, x, y, batch_size):
        model.train()
        permutation = torch.randperm(len(y), device=x.device)
        for indices in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = F.cross_entropy(logits, y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    @staticmethod
    @torch.no_grad()
    def _validation_score(model, x, y):
        model.eval()
        losses = []
        correct = []
        for start in range(0, len(y), 2048):
            target = y[start:start + 2048]
            logits = model(x[start:start + 2048])
            losses.append(F.cross_entropy(logits, target, reduction="sum"))
            correct.append((logits.argmax(1) == target).sum())
        loss = torch.stack(losses).sum().item() / len(y)
        accuracy = torch.stack(correct).sum().item() / len(y)
        return loss + 0.4 * (1.0 - accuracy)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)

        self.models = []
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        if X_train.ndim != 2 or X_train.shape[1] != 54:
            raise ValueError("X_train must have shape (N, 54).")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training inputs and labels must be nonempty and aligned.")
        if np.any((y_train < 0) | (y_train > 6)):
            raise ValueError("Labels must be integers from 0 through 6.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self._fit_preprocessor(X_train)
        transformed = self._transform(X_train)
        x = torch.as_tensor(transformed, device=device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=device)

        train_indices, validation_indices = self._split(y_train, seed + 173)
        train_indices = torch.as_tensor(train_indices, device=device)
        validation_indices = torch.as_tensor(validation_indices, device=device)
        x_fit, y_fit = x[train_indices], y[train_indices]
        x_valid, y_valid = x[validation_indices], y[validation_indices]

        configurations = [
            (32, 256, 3, 0.10, 0.0012, 0.00015),
            (64, 256, 3, 0.12, 0.0010, 0.00020),
            (32, 192, 3, 0.07, 0.0013, 0.00010),
            (64, 256, 2, 0.09, 0.0011, 0.00012),
            (48, 256, 3, 0.14, 0.0010, 0.00020),
        ]
        maximum_epochs = 360
        batch_size = 256

        for member, configuration in enumerate(configurations):
            remaining = deadline - time.monotonic()
            if remaining < 20.0 and self.models:
                break

            bins, width, depth, dropout, peak_lr, weight_decay = configuration
            member_budget = remaining / (len(configurations) - member)
            member_deadline = min(deadline, time.monotonic() + member_budget)
            selection_deadline = time.monotonic() + member_budget * 0.48

            member_seed = seed + 1009 * member
            self._seed(member_seed)
            model = _Network(bins, width, depth, dropout).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=peak_lr, weight_decay=weight_decay
            )

            best_score = float("inf")
            best_epoch = 1
            best_state = None
            last_improvement = 0

            for epoch in range(maximum_epochs):
                learning_rate = self._learning_rate(
                    epoch, maximum_epochs, peak_lr
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                self._train_epoch(model, optimizer, x_fit, y_fit, batch_size)

                if len(y_valid):
                    score = self._validation_score(model, x_valid, y_valid)
                else:
                    score = float(maximum_epochs - epoch)

                if score < best_score - 0.00015:
                    best_score = score
                    best_epoch = epoch + 1
                    last_improvement = epoch
                    best_state = {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    }

                if epoch >= 90 and epoch - last_improvement >= 55:
                    break
                if time.monotonic() >= selection_deadline:
                    break

            del optimizer

            refit_epochs = max(1, best_epoch)
            if time.monotonic() + 5.0 < member_deadline:
                del model
                self._seed(member_seed + 400003)
                model = _Network(bins, width, depth, dropout).to(device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=peak_lr, weight_decay=weight_decay
                )

                completed_epochs = 0
                averaged_state = None
                averaged_count = 0
                averaging_start = max(15, int(refit_epochs * 0.85))

                for epoch in range(refit_epochs):
                    learning_rate = self._learning_rate(
                        epoch, maximum_epochs, peak_lr
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate

                    self._train_epoch(model, optimizer, x, y, batch_size)
                    completed_epochs = epoch + 1

                    if epoch >= averaging_start:
                        with torch.no_grad():
                            if averaged_state is None:
                                averaged_state = {
                                    name: parameter.detach().clone()
                                    for name, parameter in model.named_parameters()
                                }
                                averaged_count = 1
                            else:
                                averaged_count += 1
                                for name, parameter in model.named_parameters():
                                    averaged_state[name].lerp_(
                                        parameter.detach(), 1.0 / averaged_count
                                    )

                    if time.monotonic() >= member_deadline - 3.0:
                        break

                if completed_epochs < max(1, int(refit_epochs * 0.65)):
                    if best_state is not None:
                        model.load_state_dict(best_state)
                elif averaged_state is not None:
                    with torch.no_grad():
                        for name, parameter in model.named_parameters():
                            parameter.copy_(averaged_state[name])

                del optimizer, averaged_state
            elif best_state is not None:
                model.load_state_dict(best_state)

            model = model.cpu().eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append(model)
            del best_state

            if time.monotonic() >= deadline:
                break

        del x, y, x_fit, y_fit, x_valid, y_valid
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("X must have shape (N, 54).")

        features = torch.from_numpy(self._transform(X))
        predictions = np.empty(len(X), dtype=np.int64)

        # A fixed one-row computation makes inference independent of batching.
        for index in range(len(X)):
            row = features[index:index + 1]
            probabilities = torch.zeros(1, 7)
            for model in self.models:
                probabilities.add_(torch.softmax(model(row), dim=1))
            predictions[index] = int(probabilities.argmax(dim=1).item())

        return predictions
