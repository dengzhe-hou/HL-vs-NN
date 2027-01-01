import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, knots, n_features, scale, dropout, width=192):
        super().__init__()
        left = torch.as_tensor(knots[:, :-1], dtype=torch.float32)
        span = torch.as_tensor(
            np.maximum(np.diff(knots, axis=1), 1e-4), dtype=torch.float32
        )
        self.register_buffer("left", left)
        self.register_buffer("span", span)
        self.frequency = nn.Parameter(torch.randn(10, 12) * scale)

        embedding_size = 10 * left.shape[1] + 240
        self.input = nn.Linear(n_features + embedding_size, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
            )
            for _ in range(3)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 7),
        )

    def forward(self, x):
        numeric = x[:, :10, None]
        piecewise = ((numeric - self.left) / self.span).clamp(0.0, 1.0)
        phase = numeric * self.frequency * (2.0 * math.pi)
        embedded = torch.cat(
            (
                x,
                piecewise.flatten(1),
                phase.sin().flatten(1),
                phase.cos().flatten(1),
            ),
            dim=1,
        )
        h = self.input(embedded)
        for block in self.blocks:
            h = h + 0.5 * block(h)
        return self.head(h)


class Classifier:
    def __init__(self):
        self.models = []

    def _features(self, X):
        a = np.asarray(X, dtype=np.float32)
        numeric = np.clip((a[:, :10] - self.mean) / self.std, -12.0, 12.0)

        aspect = a[:, 1:2] * np.float32(math.pi / 180.0)
        slope = a[:, 2:3] * np.float32(math.pi / 180.0)
        horizontal = a[:, 3:4]
        vertical = a[:, 4:5]
        distance = np.hypot(horizontal, vertical)

        extras = np.concatenate(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.cos(slope),
                np.log1p(np.maximum(horizontal, 0.0)) / 7.0,
                np.sign(vertical) * np.log1p(np.abs(vertical)) / 6.0,
                np.log1p(np.maximum(a[:, 5:6], 0.0)) / 9.0,
                np.log1p(np.maximum(a[:, 9:10], 0.0)) / 9.0,
                distance / 1000.0,
                vertical / (distance + 10.0),
                (a[:, 6:7] - a[:, 8:9]) / 255.0,
                (a[:, 7:8] - 0.5 * (a[:, 6:7] + a[:, 8:9])) / 255.0,
            ),
            axis=1,
        )
        return np.ascontiguousarray(
            np.concatenate((numeric, a[:, 10:54], extras), axis=1),
            dtype=np.float32,
        )

    @staticmethod
    def _knots(features):
        return np.ascontiguousarray(
            np.quantile(
                features[:, :10],
                np.linspace(0.0, 1.0, 33),
                axis=0,
            ).T,
            dtype=np.float32,
        )

    @staticmethod
    def _state(model):
        return {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _lr(epoch, epochs):
        peak = 0.0012
        warmup = 6
        if epoch < warmup:
            return peak * (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup - 1)
        return 0.000025 + 0.5 * (peak - 0.000025) * (
            1.0 + math.cos(math.pi * min(progress, 1.0))
        )

    def _train(
        self, x, y, knots, config, seed, epochs, deadline, validation=None
    ):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)

        scale, dropout, decay = config
        model = _Network(
            knots, x.shape[1], scale=scale, dropout=dropout
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0012,
            weight_decay=decay,
            fused=self.device == "cuda",
        )

        best_state = None
        best_score = float("inf")
        best_epoch = 0
        completed = 0
        duration = 0.0
        average = None
        average_count = 0

        for epoch in range(epochs):
            if time.monotonic() + max(2.0, duration * 1.25) >= deadline:
                break

            epoch_start = time.monotonic()
            model.train()
            rate = self._lr(epoch, epochs)
            for group in optimizer.param_groups:
                group["lr"] = rate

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
                    correct = torch.zeros((), device=self.device)
                    for start in range(0, len(vy), 1024):
                        target = vy[start:start + 1024]
                        logits = model(vx[start:start + 1024])
                        total_loss += nn.functional.cross_entropy(
                            logits, target, reduction="sum"
                        )
                        correct += (logits.argmax(1) == target).sum()

                    validation_loss = float(total_loss.item()) / len(vy)
                    error = 1.0 - float(correct.item()) / len(vy)
                    score = error + 0.12 * validation_loss

                if score < best_score - 0.00005:
                    best_score = score
                    best_epoch = completed
                    best_state = self._state(model)

                if completed >= 140 and completed - best_epoch >= 85:
                    break
            elif completed >= max(1, epochs - 11):
                state = model.state_dict()
                average_count += 1
                if average is None:
                    average = self._state(model)
                else:
                    for key in average:
                        average[key].lerp_(
                            state[key].detach(), 1.0 / average_count
                        )

            if self.device == "cuda":
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_start

        if best_state is not None:
            model.load_state_dict(best_state)
        elif average is not None:
            model.load_state_dict(average)

        model.cpu().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        return model, best_epoch or completed, best_score, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4020.0
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        seed = int(seed)
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            usable = min(39 * 1024**3, free_bytes - 4 * 1024**3)
            if usable <= 0:
                raise RuntimeError("Insufficient GPU memory for the required reserve.")
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, usable / total_bytes)
            )

        a = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        self.models = []
        self.classes_ = np.arange(7, dtype=np.int64)

        indices = np.arange(len(labels))
        train_ids, valid_ids = train_test_split(
            indices,
            test_size=0.18,
            random_state=seed + 913,
            stratify=labels,
        )

        self.mean = a[train_ids, :10].mean(
            axis=0, dtype=np.float64
        ).astype(np.float32)
        self.std = a[train_ids, :10].std(
            axis=0, dtype=np.float64
        ).astype(np.float32)
        self.std = np.maximum(self.std, np.float32(1e-5))

        features = self._features(a)
        knots = self._knots(features[train_ids])
        x = torch.as_tensor(features, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        ti = torch.as_tensor(train_ids, device=self.device)
        vi = torch.as_tensor(valid_ids, device=self.device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        configs = [
            (0.20, 0.06, 0.008),
            (0.65, 0.08, 0.015),
            (1.20, 0.06, 0.008),
        ]
        trials = []
        best_pilot = None
        best_pilot_score = float("inf")
        pilot_epochs = 360 if self.device == "cuda" else 200
        pilot_budget = 1500.0 if self.device == "cuda" else 1300.0
        pilot_end = min(deadline - 120.0, started + pilot_budget)

        for index, config in enumerate(configs):
            now = time.monotonic()
            remaining = pilot_end - now
            if remaining < 8.0:
                break
            allowance = remaining / (len(configs) - index)
            model, selected, score, completed = self._train(
                tx,
                ty,
                knots,
                config,
                seed + 101 + 1297 * index,
                pilot_epochs,
                now + allowance,
                validation=(vx, vy),
            )
            if completed:
                trials.append((score, config, selected))
                if score < best_pilot_score:
                    best_pilot_score = score
                    best_pilot = model
            del model

        del tx, ty, vx, vy, ti, vi, x, y
        if not trials:
            raise RuntimeError("Training budget expired before a model was fitted.")

        trials.sort(key=lambda trial: trial[0])
        self.validation_results_ = [
            {
                "score": float(score),
                "scale": float(config[0]),
                "epochs": int(selected),
            }
            for score, config, selected in trials
        ]

        self.mean = a[:, :10].mean(
            axis=0, dtype=np.float64
        ).astype(np.float32)
        self.std = np.maximum(
            a[:, :10].std(axis=0, dtype=np.float64).astype(np.float32),
            np.float32(1e-5),
        )
        full_features = self._features(a)
        full_knots = self._knots(full_features)
        x = torch.as_tensor(full_features, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        member_count = 4 if self.device == "cuda" else 2
        candidates = trials[:2]
        for member in range(member_count):
            now = time.monotonic()
            remaining = deadline - now
            if remaining < 10.0:
                break

            _, config, selected = candidates[member % len(candidates)]
            epochs = max(110, min(440, int(round(selected * 1.10))))
            allowance = remaining / (member_count - member)
            model, _, _, completed = self._train(
                x,
                y,
                full_knots,
                config,
                seed + 1009 + 7919 * member,
                epochs,
                min(deadline, now + allowance),
            )
            if completed >= 15:
                self.models.append(model)
            del model

        if not self.models:
            self.mean = a[train_ids, :10].mean(
                axis=0, dtype=np.float64
            ).astype(np.float32)
            self.std = np.maximum(
                a[train_ids, :10].std(
                    axis=0, dtype=np.float64
                ).astype(np.float32),
                np.float32(1e-5),
            )
            self.models = [best_pilot]

        del best_pilot, x, y
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        features = self._features(X)
        result = np.empty(len(features), dtype=np.int64)
        tensor = torch.from_numpy(features)

        # Every sample uses exactly the same singleton arithmetic.
        for index in range(len(features)):
            row = tensor[index:index + 1]
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = probabilities.argmax(dim=1).item()

        return result
