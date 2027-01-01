import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _PeriodicNetwork(nn.Module):
    def __init__(self, n_features, width=192, frequencies=16, scale=1.0):
        super().__init__()
        self.frequency = nn.Parameter(
            torch.randn(10, frequencies) * scale
        )
        self.input = nn.Linear(n_features + 20 * frequencies, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Dropout(0.08),
                nn.Linear(width * 2, width),
            )
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        phase = x[:, :10, None] * self.frequency[None] * (2.0 * math.pi)
        z = torch.cat(
            (x, phase.sin().flatten(1), phase.cos().flatten(1)), dim=1
        )
        z = self.input(z)
        for block in self.blocks:
            z = z + block(z) * 0.5
        return self.output(self.norm(z))


class Classifier:
    def __init__(self):
        self.models = []

    def _features(self, X):
        a = np.asarray(X, dtype=np.float32)
        numeric = (a[:, :10] - self.mean) / self.std
        numeric = np.clip(numeric, -12.0, 12.0)

        aspect = a[:, 1:2] * np.float32(math.pi / 180.0)
        slope = a[:, 2:3] * np.float32(math.pi / 180.0)
        horizontal = a[:, 3:4]
        vertical = a[:, 4:5]

        extra = np.concatenate(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.log1p(np.maximum(horizontal, 0.0)) / 7.0,
                np.sign(vertical) * np.log1p(np.abs(vertical)) / 6.0,
                np.log1p(np.maximum(a[:, 5:6], 0.0)) / 9.0,
                np.log1p(np.maximum(a[:, 9:10], 0.0)) / 9.0,
                np.sqrt(horizontal * horizontal + vertical * vertical) / 1000.0,
            ),
            axis=1,
        )
        return np.ascontiguousarray(
            np.concatenate((numeric, a[:, 10:54], extra), axis=1),
            dtype=np.float32,
        )

    @staticmethod
    def _copy_state(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    def _learning_rate(epoch, total):
        if epoch < 8:
            return 0.0015 * (epoch + 1) / 8.0
        progress = (epoch - 8) / max(1, total - 8)
        return 0.000025 + 0.5 * (0.0015 - 0.000025) * (
            1.0 + math.cos(math.pi * min(progress, 1.0))
        )

    def _train(self, x, y, seed, scale, epochs, deadline,
               validation=None, patience=65):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = _PeriodicNetwork(x.shape[1], scale=scale).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0015,
            weight_decay=0.015,
        )

        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        completed = 0
        average_state = None
        average_count = 0
        epoch_duration = 0.0

        for epoch in range(epochs):
            if completed and time.monotonic() + max(1.0, epoch_duration) >= deadline:
                break

            epoch_start = time.monotonic()
            model.train()
            lr = self._learning_rate(epoch, epochs)
            for group in optimizer.param_groups:
                group["lr"] = lr

            permutation = torch.randperm(len(y), device=self.device)
            for indices in permutation.split(256):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(logits, y[indices])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            completed = epoch + 1
            model.eval()

            if validation is not None:
                vx, vy = validation
                with torch.inference_mode():
                    total_loss = torch.zeros((), device=self.device)
                    for start in range(0, len(vy), 2048):
                        logits = model(vx[start:start + 2048])
                        total_loss += nn.functional.cross_entropy(
                            logits, vy[start:start + 2048], reduction="sum"
                        )
                    score = float(total_loss.item()) / len(vy)

                if score < best_loss - 0.0001:
                    best_loss = score
                    best_epoch = completed
                    best_state = self._copy_state(model)

                if completed >= 100 and completed - best_epoch >= patience:
                    break
            elif completed >= max(1, epochs - 11):
                state = self._copy_state(model)
                average_count += 1
                if average_state is None:
                    average_state = state
                else:
                    for name in average_state:
                        average_state[name].add_(
                            (state[name] - average_state[name]) / average_count
                        )

            epoch_duration = time.monotonic() - epoch_start

        if validation is not None and best_state is not None:
            model.load_state_dict(best_state)
        elif average_state is not None:
            model.load_state_dict(average_state)

        model = model.cpu().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, best_epoch or completed, best_loss, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        a = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        self.mean = a[:, :10].mean(axis=0, dtype=np.float64).astype(np.float32)
        self.std = a[:, :10].std(axis=0, dtype=np.float64).astype(np.float32)
        self.std = np.maximum(self.std, np.float32(1e-5))
        features = self._features(a)

        x = torch.as_tensor(features, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        indices = np.arange(len(labels))
        counts = np.bincount(labels, minlength=7)
        present_counts = counts[counts > 0]
        stratify = labels if len(present_counts) and present_counts.min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.15,
            random_state=int(seed) + 913,
            stratify=stratify,
        )
        ti = torch.as_tensor(train_indices, device=self.device)
        vi = torch.as_tensor(valid_indices, device=self.device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        pilot_epochs = 360 if self.device == "cuda" else 180
        pilot_deadline = min(deadline - 120.0, started + 1050.0)
        pilot, selected_epochs, _, completed = self._train(
            tx, ty, int(seed) + 101, 0.7,
            pilot_epochs, pilot_deadline, validation=(vx, vy),
        )

        self.models = []
        del tx, ty, vx, vy, ti, vi

        target_epochs = max(90, min(400, int(selected_epochs * 1.08)))
        scales = (0.7, 0.35, 1.3, 0.7)
        for member, scale in enumerate(scales):
            remaining = deadline - time.monotonic()
            if remaining < 15.0:
                break

            members_left = len(scales) - member
            allowance = remaining / members_left
            if self.device == "cpu":
                allowance = remaining
            member_deadline = min(deadline, time.monotonic() + allowance)
            model, _, _, trained_epochs = self._train(
                x, y,
                int(seed) + 1009 + member * 7919,
                scale,
                target_epochs,
                member_deadline,
            )
            if trained_epochs >= 15:
                self.models.append(model)
            if self.device == "cpu":
                break

        if not self.models:
            self.models = [pilot]
        del pilot, x, y
        self.classes_ = np.arange(7, dtype=np.int64)
        return self

    @torch.inference_mode()
    def predict(self, X):
        features = self._features(X)
        result = np.empty(len(features), dtype=np.int64)
        x = torch.from_numpy(features)

        # Fixed singleton computation makes predictions independent of batching.
        for index in range(len(features)):
            row = x[index:index + 1]
            probabilities = None
            for model in self.models:
                current = model(row).softmax(dim=1)
                if probabilities is None:
                    probabilities = current
                else:
                    probabilities = probabilities + current
            result[index] = int(probabilities.argmax(dim=1).item())
        return result
