import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _Features:
    def __init__(self, bins, frequency_scale):
        self.bins = bins
        self.frequency_scale = frequency_scale

    @staticmethod
    def numeric(x):
        a = x[:, :10]
        aspect = a[:, 1] * (math.pi / 180.0)
        slope = a[:, 2] * (math.pi / 180.0)
        water = np.hypot(a[:, 3], a[:, 4])
        extra = np.column_stack((
            np.sin(aspect),
            np.cos(aspect),
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            water,
            a[:, 0] - a[:, 4],
            a[:, 5] - a[:, 9],
            np.minimum(a[:, 5], a[:, 9]),
            a[:, 6] - a[:, 8],
            a[:, 7] - 0.5 * (a[:, 6] + a[:, 8]),
        ))
        return np.concatenate((a, extra), axis=1).astype(np.float32)

    def fit(self, x):
        a = self.numeric(x)
        self.mean = a.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.scale = np.maximum(
            a.std(axis=0, dtype=np.float64), 1e-4
        ).astype(np.float32)
        knots = np.quantile(
            a, np.linspace(0.0, 1.0, self.bins + 1), axis=0
        ).T.astype(np.float32)
        self.lower = knots[:, :-1].copy()
        self.span = np.maximum(
            np.diff(knots, axis=1), self.scale[:, None] * 1e-5
        )
        self.frequencies = (
            np.geomspace(0.35, 9.0, 6).astype(np.float32)
            * self.frequency_scale
        )
        return self

    def transform(self, x):
        a = self.numeric(x)
        z = ((a - self.mean) / self.scale).clip(-12.0, 12.0)
        piecewise = np.clip(
            (a[:, :, None] - self.lower) / self.span, 0.0, 1.0
        )
        piecewise = (piecewise - 0.5) * (2.0 / math.sqrt(self.bins))
        angles = z[:, :10, None] * self.frequencies
        return np.ascontiguousarray(np.concatenate((
            z,
            x[:, 10:],
            piecewise.reshape(len(x), -1),
            np.sin(angles).reshape(len(x), -1),
            np.cos(angles).reshape(len(x), -1),
        ), axis=1), dtype=np.float32)


class _Block(nn.Module):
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
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.blocks = nn.ModuleList(
            [_Block(width, dropout) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        h = self.input(x)
        for block in self.blocks:
            h = block(h)
        return self.output(nn.functional.gelu(self.norm(h)))


class Classifier:
    def __init__(self):
        self.models = []
        self.transforms = []

    @staticmethod
    def _snapshot(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _evaluate(model, x, y):
        model.eval()
        loss = 0.0
        correct = 0
        with torch.inference_mode():
            for start in range(0, len(y), 512):
                target = y[start:start + 512]
                logits = model(x[start:start + 512])
                loss += nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
                correct += (logits.argmax(1) == target).sum().item()
        return loss / len(y), correct / len(y)

    def _train(
        self, model, x, y, seed, deadline, epochs,
        validation=None, schedule_epochs=420, use_ema=False
    ):
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0014,
            weight_decay=0.012,
            foreach=False,
        )
        ema = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }
        best_state = None
        best_score = float("inf")
        best_epoch = 0
        best_ema = False
        completed = 0
        stale = 0

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break

            progress = min(1.0, epoch / max(1, schedule_epochs - 1))
            rate = (
                0.0014
                * min(1.0, (epoch + 1) / 6.0)
                * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            )
            for group in optimizer.param_groups:
                group["lr"] = rate

            model.train()
            order = torch.randperm(len(y), device=x.device)
            interrupted = False

            for batch_number, indices in enumerate(order.split(256)):
                if batch_number % 16 == 0 and time.monotonic() >= deadline:
                    interrupted = True
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.005
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if interrupted:
                break

            completed = epoch + 1
            with torch.no_grad():
                decay = 0.80 if completed >= 20 else 0.0
                for name, parameter in model.named_parameters():
                    ema[name].lerp_(parameter, 1.0 - decay)

            if validation is not None and (
                completed % 3 == 0 or completed == epochs
            ):
                current = self._snapshot(model)
                candidates = [(False, self._evaluate(model, *validation))]
                if completed >= 24:
                    model.load_state_dict(ema)
                    candidates.append(
                        (True, self._evaluate(model, *validation))
                    )
                    model.load_state_dict(current)

                improved = False
                for averaged, (valid_loss, accuracy) in candidates:
                    score = valid_loss + 0.65 * (1.0 - accuracy)
                    if score < best_score - 0.00015:
                        best_score = score
                        best_epoch = completed
                        best_ema = averaged
                        best_state = (
                            {
                                name: value.detach().cpu().clone()
                                for name, value in ema.items()
                            }
                            if averaged else current
                        )
                        improved = True
                stale = 0 if improved else stale + 3
                if completed >= 120 and stale >= 75:
                    break

        if validation is not None:
            if best_state is not None:
                model.load_state_dict(best_state)
            else:
                best_epoch = max(1, completed)
        elif use_ema and completed:
            model.load_state_dict(ema)

        model.eval()
        return best_epoch, best_ema, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

        torch.manual_seed(seed)
        np.random.seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.models = []
        self.transforms = []
        x = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.16,
            stratify=y,
            random_state=seed + 137,
        )
        train_y = torch.as_tensor(y[train_indices], device=device)
        valid_y = torch.as_tensor(y[valid_indices], device=device)
        full_y = torch.as_tensor(y, device=device)

        configurations = (
            (32, 256, 0.10, 1.0),
            (48, 256, 0.08, 0.75),
            (24, 320, 0.12, 1.35),
        )

        for member, (bins, width, dropout, frequency_scale) in enumerate(
            configurations
        ):
            now = time.monotonic()
            if self.models and now >= deadline - 40.0:
                break
            member_deadline = now + (
                deadline - now
            ) / (len(configurations) - member)
            selection_deadline = now + 0.49 * (member_deadline - now)
            member_seed = seed + 1009 * (member + 1)

            selection_features = _Features(bins, frequency_scale).fit(
                x[train_indices]
            )
            train_x = torch.from_numpy(
                selection_features.transform(x[train_indices])
            ).to(device)
            valid_x = torch.from_numpy(
                selection_features.transform(x[valid_indices])
            ).to(device)

            torch.manual_seed(member_seed)
            selected = _Network(train_x.shape[1], width, dropout).to(device)
            chosen_epochs, chosen_ema, _ = self._train(
                selected,
                train_x,
                train_y,
                member_seed,
                selection_deadline,
                420,
                validation=(valid_x, valid_y),
                schedule_epochs=420,
            )
            selected = selected.cpu().eval()
            del train_x, valid_x

            if time.monotonic() >= member_deadline - 20.0:
                self.models.append(selected)
                self.transforms.append(selection_features)
                continue

            full_features = _Features(bins, frequency_scale).fit(x)
            full_x = torch.from_numpy(
                full_features.transform(x)
            ).to(device)

            torch.manual_seed(member_seed)
            model = _Network(full_x.shape[1], width, dropout).to(device)
            target_epochs = max(24, chosen_epochs)
            _, _, completed = self._train(
                model,
                full_x,
                full_y,
                member_seed,
                member_deadline - 3.0,
                target_epochs,
                schedule_epochs=420,
                use_ema=chosen_ema,
            )
            del full_x

            if completed >= max(12, int(0.65 * target_epochs)):
                self.models.append(model.cpu().eval())
                self.transforms.append(full_features)
            else:
                self.models.append(selected)
                self.transforms.append(selection_features)
            del model, selected

        if not self.models:
            raise RuntimeError("Training did not produce a classifier.")

        del train_y, valid_y, full_y
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Classifier must be fitted before prediction.")

        x = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(x), dtype=np.int64)

        for start in range(0, len(x), 256):
            batch = x[start:start + 256]
            transformed = [
                torch.from_numpy(transform.transform(batch))
                for transform in self.transforms
            ]
            for offset in range(len(batch)):
                probabilities = None
                for model, features in zip(self.models, transformed):
                    p = model(features[offset:offset + 1]).softmax(dim=1)
                    if probabilities is None:
                        probabilities = p
                    else:
                        probabilities.add_(p)
                result[start + offset] = probabilities.argmax(1).item()

        return result
