import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _Features:
    def fit(self, X):
        a = np.asarray(X, dtype=np.float32)[:, :10]
        self.median = np.median(a, axis=0).astype(np.float32)
        q = np.quantile(a, [0.25, 0.75], axis=0)
        self.scale = np.maximum((q[1] - q[0]) / 1.349, 1.0).astype(np.float32)
        self.knots = []
        for j in range(10):
            k = np.unique(
                np.quantile(a[:, j], np.linspace(0.0, 1.0, 33))
            ).astype(np.float32)
            if len(k) < 2:
                k = np.array([k[0] - 1.0, k[0] + 1.0], dtype=np.float32)
            self.knots.append(k)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        a = X[:, :10]
        z = np.clip((a - self.median) / self.scale, -15.0, 15.0)
        parts = [z, X[:, 10:54]]

        aspect = a[:, 1] * np.float32(math.pi / 180.0)
        slope = a[:, 2] * np.float32(math.pi / 180.0)
        horizontal = a[:, 3]
        vertical = a[:, 4]
        hydro_distance = np.hypot(horizontal, vertical)
        extras = np.stack(
            [
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope),
                np.cos(slope),
                np.sin(aspect) * np.sin(slope),
                np.cos(aspect) * np.sin(slope),
                np.arcsinh(horizontal / 100.0),
                np.arcsinh(vertical / 30.0),
                np.arcsinh(a[:, 5] / 500.0),
                np.arcsinh(a[:, 9] / 500.0),
                np.arcsinh(hydro_distance / 100.0),
                vertical / np.maximum(hydro_distance, 1.0),
                (a[:, 0] - vertical - self.median[0]) / self.scale[0],
                (a[:, 6] - a[:, 8]) / 128.0,
            ],
            axis=1,
        ).astype(np.float32)
        parts.append(extras)

        rows = np.arange(len(X))
        for j, knots in enumerate(self.knots):
            v = a[:, j]
            left = np.searchsorted(knots, v, side="right") - 1
            left = np.clip(left, 0, len(knots) - 2)
            fraction = np.clip(
                (v - knots[left]) / (knots[left + 1] - knots[left]),
                0.0,
                1.0,
            )
            encoded = np.zeros((len(X), len(knots)), dtype=np.float32)
            encoded[rows, left] = 1.0 - fraction
            encoded[rows, left + 1] = fraction
            parts.append(encoded)

        return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = self.dropout(torch.nn.functional.silu(h))
        h = self.fc2(h)
        return x + self.dropout(h) * 0.5


class _Network(nn.Module):
    def __init__(self, input_dim, width=256, dropout=0.12):
        super().__init__()
        frequencies = torch.exp(
            torch.empty(10, 8).uniform_(math.log(0.08), math.log(2.0))
        )
        self.frequencies = nn.Parameter(frequencies)
        self.input = nn.Linear(input_dim + 160, width)
        self.blocks = nn.Sequential(
            _Block(width, dropout),
            _Block(width, dropout),
            _Block(width, dropout),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, 7),
        )

    def forward(self, x):
        phase = x[:, :10, None] * self.frequencies[None] * (2.0 * math.pi)
        periodic = torch.cat((phase.sin(), phase.cos()), dim=2).flatten(1)
        h = self.input(torch.cat((x, periodic), dim=1))
        return self.output(self.blocks(h))


class Classifier:
    def __init__(self):
        self.models = []
        self.preprocessors = []

    @staticmethod
    def _state(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def _train(
        self, features, labels, seed, deadline, epochs,
        validation=None, schedule_epochs=420
    ):
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = _Network(features.shape[1]).to(self.device)
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        if validation is not None:
            xv = torch.as_tensor(
                validation[0], dtype=torch.float32, device=self.device
            )
            yv = torch.as_tensor(
                validation[1], dtype=torch.long, device=self.device
            )

        regular, unregular = [], []
        for name, parameter in model.named_parameters():
            if parameter.ndim < 2 or name == "frequencies":
                unregular.append(parameter)
            else:
                regular.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": regular, "weight_decay": 0.015},
                {"params": unregular, "weight_decay": 0.0},
            ],
            lr=0.0015,
        )

        best_score = -float("inf")
        best_state = None
        best_epoch = 0
        completed = 0
        batch_size = 256

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break

            progress = min(epoch / max(schedule_epochs - 1, 1), 1.0)
            lr = 0.000035 + 0.001465 * 0.5 * (1.0 + math.cos(math.pi * progress))
            if epoch < 5:
                lr *= (epoch + 1) / 5.0
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            order = torch.randperm(len(y), device=self.device)
            interrupted = False
            for start in range(0, len(y), batch_size):
                if start % (batch_size * 16) == 0 and time.monotonic() >= deadline:
                    interrupted = True
                    break
                idx = order[start:start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[idx])
                loss = torch.nn.functional.cross_entropy(
                    logits, y[idx], label_smoothing=0.005
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if interrupted:
                break
            completed = epoch + 1

            if validation is not None:
                model.eval()
                with torch.no_grad():
                    logits = torch.cat(
                        [model(xv[s:s + 1024]) for s in range(0, len(yv), 1024)],
                        dim=0,
                    )
                    accuracy = (logits.argmax(1) == yv).float().mean().item()
                    ce = torch.nn.functional.cross_entropy(logits, yv).item()
                score = accuracy - 0.025 * ce
                if score > best_score:
                    best_score = score
                    best_state = self._state(model)
                    best_epoch = completed
                if completed >= 140 and completed - best_epoch >= 85:
                    break

        if validation is not None and best_state is not None:
            model.load_state_dict(best_state)
        else:
            best_epoch = completed

        model.eval()
        model.cpu()
        return model, best_epoch, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4070.0

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != 54 or len(X) != len(y):
            raise ValueError("Expected X with shape (N, 54) and matching labels.")
        if len(y) == 0:
            raise ValueError("Training data must not be empty.")

        self.models = []
        self.preprocessors = []

        indices = np.arange(len(y))
        train_idx, valid_idx = train_test_split(
            indices,
            test_size=0.15,
            random_state=int(seed),
            stratify=y,
        )

        validation_preprocessor = _Features().fit(X[train_idx])
        train_features = validation_preprocessor.transform(X[train_idx])
        valid_features = validation_preprocessor.transform(X[valid_idx])

        full_preprocessor = _Features().fit(X)
        full_features = full_preprocessor.transform(X)

        members = 3 if self.device.type == "cuda" else 2
        for member in range(members):
            now = time.monotonic()
            if now >= deadline - 15.0:
                break

            remaining_members = members - member
            member_deadline = now + (deadline - now) / remaining_members
            selection_deadline = now + (member_deadline - now) * 0.54
            member_seed = int(seed) + 1009 * member

            selection_start = time.monotonic()
            selected, best_epoch, completed = self._train(
                train_features,
                y[train_idx],
                member_seed,
                selection_deadline,
                epochs=420,
                validation=(valid_features, y[valid_idx]),
            )
            selection_elapsed = time.monotonic() - selection_start

            if completed == 0:
                if not self.models:
                    self.models.append(selected)
                    self.preprocessors.append(validation_preprocessor)
                break

            target_epochs = max(20, best_epoch)
            seconds_per_epoch = selection_elapsed / max(completed, 1)
            estimated_refit = seconds_per_epoch * target_epochs * 1.18
            remaining = member_deadline - time.monotonic()

            if remaining >= estimated_refit * 0.90:
                refitted, _, refit_completed = self._train(
                    full_features,
                    y,
                    member_seed,
                    member_deadline - 2.0,
                    epochs=target_epochs,
                )
                if refit_completed >= max(15, int(target_epochs * 0.80)):
                    self.models.append(refitted)
                    self.preprocessors.append(full_preprocessor)
                else:
                    self.models.append(selected)
                    self.preprocessors.append(validation_preprocessor)
            else:
                self.models.append(selected)
                self.preprocessors.append(validation_preprocessor)

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if not self.models:
            raise RuntimeError("Training time budget expired before a model was fitted.")

        for model in self.models:
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("Expected X with shape (N, 54).")
        result = np.empty(len(X), dtype=np.int64)
        if len(X) == 0:
            return result

        transformed = {}
        inputs = []
        for preprocessor in self.preprocessors:
            key = id(preprocessor)
            if key not in transformed:
                transformed[key] = torch.from_numpy(preprocessor.transform(X))
            inputs.append(transformed[key])

        # Fixed singleton evaluation makes predictions independent of batch layout.
        for i in range(len(X)):
            probability = torch.zeros(7, dtype=torch.float32)
            for model, features in zip(self.models, inputs):
                logits = model(features[i:i + 1])
                probability.add_(torch.softmax(logits[0], dim=0))
            result[i] = int(probability.argmax())
        return result
