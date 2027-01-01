import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


def _numeric_features(x):
    z = x[:, :10]
    elevation, aspect, slope, horizontal, vertical, roads, h9, h12, h15, fire = z.T
    radians = aspect * (math.pi / 180.0)
    slope_radians = slope * (math.pi / 180.0)
    extra = np.column_stack((
        np.sin(radians),
        np.cos(radians),
        np.sin(slope_radians) * np.sin(radians),
        np.sin(slope_radians) * np.cos(radians),
        np.hypot(horizontal, vertical),
        elevation - vertical,
        np.log1p(np.maximum(horizontal, 0.0)),
        np.log1p(np.maximum(roads, 0.0)),
        np.log1p(np.maximum(fire, 0.0)),
        h9 - h15,
        h12 - 0.5 * (h9 + h15),
    ))
    return np.ascontiguousarray(np.column_stack((z, extra)), dtype=np.float32)


class _Encoder:
    def __init__(self, x, bins, seed):
        numeric = _numeric_features(x)
        self.mean = numeric.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = numeric.std(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = np.maximum(self.scale, 1e-4)
        knots = np.quantile(
            numeric, np.linspace(0.0, 1.0, bins + 1), axis=0
        ).T.astype(np.float32)
        self.lower = knots[:, :-1].copy()
        self.span = np.maximum(
            knots[:, 1:] - self.lower,
            self.scale[:, None] * 1e-5,
        )
        rng = np.random.RandomState(seed)
        self.frequency = (
            rng.normal(size=(10, 6)).astype(np.float32)
            * np.logspace(-0.6, 0.6, 6).astype(np.float32)
        )
        self.bins = bins
        self.n_numeric = numeric.shape[1]
        self.base_size = self.n_numeric + 44 + 120

    def transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        numeric = _numeric_features(x)
        standardized = (numeric - self.mean) / self.scale
        piecewise = np.clip(
            (numeric[:, :, None] - self.lower) / self.span, 0.0, 1.0
        )
        angles = standardized[:, :10, None] * self.frequency
        periodic = np.concatenate(
            (np.sin(angles), np.cos(angles)), axis=2
        ).reshape(len(x), 120)
        base = np.concatenate(
            (standardized, x[:, 10:], periodic), axis=1
        )
        return np.ascontiguousarray(
            np.concatenate((base, piecewise.reshape(len(x), -1)), axis=1),
            dtype=np.float32,
        )


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.first = nn.Linear(width, width * 2)
        self.second = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.first(self.norm(x))
        h = self.dropout(nn.functional.gelu(h))
        h = self.dropout(self.second(h))
        return x + 0.5 * h


class _Network(nn.Module):
    def __init__(self, encoder, width, dropout):
        super().__init__()
        self.base_size = encoder.base_size
        self.n_numeric = encoder.n_numeric
        self.bins = encoder.bins
        self.embedding = nn.Parameter(
            torch.empty(self.n_numeric, self.bins, 12)
        )
        nn.init.normal_(self.embedding, std=0.10)
        self.embedding_bias = nn.Parameter(torch.zeros(self.n_numeric, 12))
        self.input = nn.Linear(self.base_size + self.n_numeric * 12, width)
        self.blocks = nn.ModuleList([
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
        ])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 7)

    def forward(self, x):
        piecewise = x[:, self.base_size:].reshape(
            -1, self.n_numeric, self.bins
        )
        embedded = torch.einsum(
            "bnk,nkd->bnd", piecewise, self.embedding
        ) + self.embedding_bias
        h = self.input(torch.cat(
            (x[:, :self.base_size], embedded.flatten(1)), dim=1
        ))
        for block in self.blocks:
            h = block(h)
        return self.head(nn.functional.gelu(self.norm(h)))


class Classifier:
    def __init__(self):
        self.models = []
        self.encoders = []

    @staticmethod
    def _snapshot(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _validate(model, x, y):
        model.eval()
        correct = 0
        loss = 0.0
        with torch.inference_mode():
            for start in range(0, len(y), 512):
                target = y[start:start + 512]
                logits = model(x[start:start + 512])
                correct += int((logits.argmax(1) == target).sum())
                loss += float(nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ))
        return correct / len(y), loss / len(y)

    def _train(self, model, x, y, seed, epochs, deadline,
               validation=None, schedule_epochs=320):
        torch.manual_seed(seed)
        if x.is_cuda:
            torch.cuda.manual_seed_all(seed)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0013,
            weight_decay=0.012,
            foreach=False,
        )
        average = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        best_state = None
        best_score = -float("inf")
        best_epoch = 1
        completed = 0
        stale = 0
        interrupted = False

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break

            warmup = min(1.0, (epoch + 1) / 6.0)
            progress = min(1.0, epoch / max(1, schedule_epochs - 1))
            lr = 0.0013 * warmup * (
                0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            order = torch.randperm(len(y), device=x.device)
            for step, indices in enumerate(order.split(256)):
                if step % 8 == 0 and time.monotonic() >= deadline:
                    interrupted = True
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.008
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                with torch.no_grad():
                    decay = 0.97 if epoch >= 5 else 0.0
                    for name, parameter in model.named_parameters():
                        average[name].lerp_(parameter, 1.0 - decay)

            if interrupted:
                break
            completed = epoch + 1

            if validation is not None and (
                completed % 2 == 0 or completed == epochs
            ):
                with torch.no_grad():
                    current = {
                        name: parameter.detach().clone()
                        for name, parameter in model.named_parameters()
                    }
                    for name, parameter in model.named_parameters():
                        parameter.copy_(average[name])

                accuracy, cross_entropy = self._validate(
                    model, validation[0], validation[1]
                )
                score = accuracy - 0.025 * cross_entropy
                if score > best_score + 1e-5:
                    best_score = score
                    best_epoch = completed
                    best_state = self._snapshot(model)
                    stale = 0
                else:
                    stale += 2

                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        parameter.copy_(current[name])

                if completed >= 100 and stale >= 65:
                    break

        if validation is not None and best_state is not None:
            model.load_state_dict(best_state)
        else:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(average[name])
        model.eval()
        return best_epoch if best_state is not None else max(1, completed)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(seed)
        np.random.seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.88, torch.cuda.current_device())
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        self.models = []
        self.encoders = []

        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed + 137,
        )
        train_y = torch.as_tensor(y[train_indices], device=device)
        valid_y = torch.as_tensor(y[valid_indices], device=device)
        full_y = torch.as_tensor(y, device=device)

        configurations = (
            (32, 256, 0.10),
            (48, 256, 0.13),
            (24, 320, 0.08),
        )
        for member, (bins, width, dropout) in enumerate(configurations):
            now = time.monotonic()
            if self.models and now >= deadline - 45.0:
                break

            member_deadline = now + (
                deadline - now
            ) / (len(configurations) - member)
            selection_deadline = now + 0.47 * (member_deadline - now)
            member_seed = seed + 1009 * (member + 1)

            encoder = _Encoder(x[train_indices], bins, member_seed)
            train_x = torch.as_tensor(
                encoder.transform(x[train_indices]), device=device
            )
            valid_x = torch.as_tensor(
                encoder.transform(x[valid_indices]), device=device
            )
            torch.manual_seed(member_seed)
            model = _Network(encoder, width, dropout).to(device)
            selection_start = time.monotonic()
            chosen_epochs = self._train(
                model,
                train_x,
                train_y,
                member_seed,
                epochs=320,
                deadline=selection_deadline,
                validation=(valid_x, valid_y),
                schedule_epochs=320,
            )
            selection_duration = time.monotonic() - selection_start
            del train_x, valid_x

            remaining = member_deadline - time.monotonic()
            if remaining < max(20.0, 0.08 * selection_duration):
                self.models.append(model.cpu().eval())
                self.encoders.append(encoder)
                continue

            selected_model = model.cpu().eval()
            full_encoder = _Encoder(x, bins, member_seed)
            full_x = torch.as_tensor(
                full_encoder.transform(x), device=device
            )
            torch.manual_seed(member_seed)
            full_model = _Network(full_encoder, width, dropout).to(device)
            completed = self._train(
                full_model,
                full_x,
                full_y,
                member_seed,
                epochs=chosen_epochs,
                deadline=member_deadline - 2.0,
                schedule_epochs=320,
            )
            if completed >= max(1, int(0.80 * chosen_epochs)):
                self.models.append(full_model.cpu().eval())
                self.encoders.append(full_encoder)
            else:
                self.models.append(selected_model)
                self.encoders.append(encoder)
            del full_model, selected_model, full_x, model

        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Classifier must be fitted before prediction.")
        x = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(x), dtype=np.int64)
        if len(x) == 0:
            return result

        for start in range(0, len(x), 512):
            stop = min(start + 512, len(x))
            encoded = [
                torch.from_numpy(encoder.transform(x[start:stop]))
                for encoder in self.encoders
            ]
            for offset in range(stop - start):
                probabilities = None
                for model, features in zip(self.models, encoded):
                    p = model(features[offset:offset + 1]).softmax(dim=1)
                    if probabilities is None:
                        probabilities = p
                    else:
                        probabilities.add_(p)
                result[start + offset] = int(probabilities.argmax(1).item())
        return result
