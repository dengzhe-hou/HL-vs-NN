import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _TabularNetwork(nn.Module):
    def __init__(self, n_features, knots, scale, width=192):
        super().__init__()
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "interval", (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-4)
        )

        frequencies = 12
        initial = torch.randn(10, frequencies) * scale
        initial[:, :4] *= 0.2
        self.frequency = nn.Parameter(initial)

        embedding_inputs = knots.shape[1] - 1 + 2 * frequencies
        self.embedding_weight = nn.Parameter(
            torch.randn(10, embedding_inputs, 24)
            / math.sqrt(embedding_inputs)
        )
        self.embedding_bias = nn.Parameter(torch.zeros(10, 24))

        self.input = nn.Linear(n_features + 240, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(2 * width, width),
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
        piecewise = (
            (numeric.unsqueeze(-1) - self.left) / self.interval
        ).clamp(0.0, 1.0)
        piecewise = piecewise - 0.5

        phase = numeric.unsqueeze(-1) * self.frequency * (2.0 * math.pi)
        basis = torch.cat((piecewise, phase.sin(), phase.cos()), dim=-1)
        embedded = torch.einsum(
            "bfi,fio->bfo", basis, self.embedding_weight
        )
        embedded = nn.functional.gelu(embedded + self.embedding_bias)

        z = self.input(torch.cat((x, embedded.flatten(1)), dim=1))
        for block in self.blocks:
            z = z + 0.5 * block(z)
        return self.output(z)


class Classifier:
    def __init__(self):
        self.models = []

    def _features(self, X):
        a = np.asarray(X, dtype=np.float32)
        numeric = np.clip(
            (a[:, :10] - self.mean) / self.std, -12.0, 12.0
        )

        aspect = a[:, 1:2] * np.float32(math.pi / 180.0)
        slope = a[:, 2:3] * np.float32(math.pi / 180.0)
        horizontal = a[:, 3:4]
        vertical = a[:, 4:5]

        extra = np.concatenate((
            np.sin(aspect),
            np.cos(aspect),
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            np.log1p(np.maximum(horizontal, 0.0)) / 7.0,
            np.sign(vertical) * np.log1p(np.abs(vertical)) / 6.0,
            np.log1p(np.maximum(a[:, 5:6], 0.0)) / 9.0,
            np.log1p(np.maximum(a[:, 9:10], 0.0)) / 9.0,
            np.hypot(horizontal, vertical) / 1000.0,
            (
                a[:, 0:1] - vertical - self.mean[0]
            ) / self.std[0],
            (a[:, 6:7] - a[:, 8:9]) / 128.0,
            (
                a[:, 6:7] + a[:, 8:9] - 2.0 * a[:, 7:8]
            ) / 128.0,
        ), axis=1)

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
    def _learning_rate(epoch, epochs):
        peak = 0.0015
        warmup = 6
        if epoch < warmup:
            return peak * (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup - 1)
        return 0.00004 + 0.5 * (peak - 0.00004) * (
            1.0 + math.cos(math.pi * min(1.0, progress))
        )

    @staticmethod
    def _make_knots(x, bins):
        quantiles = torch.linspace(
            0.0, 1.0, bins + 1, device=x.device
        )
        return torch.quantile(
            x[:, :10], quantiles, dim=0
        ).transpose(0, 1).contiguous()

    def _train(self, x, y, seed, config, epochs, deadline,
               validation=None):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)

        knots = self._make_knots(x, config["bins"])
        model = _TabularNetwork(
            x.shape[1], knots, config["scale"], config["width"]
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0015,
            weight_decay=0.008,
        )

        best_state = None
        best_score = -float("inf")
        best_epoch = 0
        completed = 0
        duration = 1.0
        average_state = None
        average_count = 0

        for epoch in range(epochs):
            if time.monotonic() + max(1.0, duration * 1.15) >= deadline:
                break

            epoch_start = time.monotonic()
            model.train()
            lr = self._learning_rate(epoch, epochs)
            for group in optimizer.param_groups:
                group["lr"] = lr

            permutation = torch.randperm(len(y), device=self.device)
            interrupted = False
            for batch_number, indices in enumerate(permutation.split(256)):
                if batch_number % 8 == 0 and time.monotonic() >= deadline:
                    interrupted = True
                    break

                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.01
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if interrupted:
                break

            completed = epoch + 1
            model.eval()

            if validation is not None:
                vx, vy = validation
                with torch.inference_mode():
                    correct = torch.zeros((), device=self.device)
                    loss_sum = torch.zeros((), device=self.device)
                    for start in range(0, len(vy), 1024):
                        logits = model(vx[start:start + 1024])
                        target = vy[start:start + 1024]
                        correct += (logits.argmax(1) == target).sum()
                        loss_sum += nn.functional.cross_entropy(
                            logits, target, reduction="sum"
                        )
                    accuracy = float(correct.item()) / len(vy)
                    validation_loss = float(loss_sum.item()) / len(vy)

                score = accuracy - 0.025 * validation_loss
                if score > best_score + 1e-5:
                    best_score = score
                    best_epoch = completed
                    best_state = self._copy_state(model)

                if completed >= 130 and completed - best_epoch >= 70:
                    break

            elif completed >= max(1, epochs - 9):
                state = self._copy_state(model)
                average_count += 1
                if average_state is None:
                    average_state = state
                else:
                    for name, value in average_state.items():
                        if value.is_floating_point():
                            value.add_(
                                (state[name] - value) / average_count
                            )

            if self.device == "cuda":
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_start

        if best_state is not None:
            model.load_state_dict(best_state)
        elif average_state is not None:
            model.load_state_dict(average_state)

        model = model.cpu().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        return (
            model,
            best_epoch if best_epoch else completed,
            best_score,
            completed,
        )

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        seed = int(seed)

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.models = []
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            free_memory, total_memory = torch.cuda.mem_get_info()
            allocation_limit = min(
                40 * 1024 ** 3,
                max(0, free_memory - 4 * 1024 ** 3),
            )
            if allocation_limit < 1024 ** 3:
                self.device = "cpu"
            else:
                torch.cuda.set_per_process_memory_fraction(
                    allocation_limit / total_memory
                )

        a = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        self.mean = a[:, :10].mean(
            axis=0, dtype=np.float64
        ).astype(np.float32)
        self.std = a[:, :10].std(
            axis=0, dtype=np.float64
        ).astype(np.float32)
        self.std = np.maximum(self.std, np.float32(1e-5))
        self.classes_ = np.arange(7, dtype=np.int64)

        features = self._features(a)
        x = torch.as_tensor(features, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        counts = np.bincount(labels, minlength=7)
        present = counts[counts > 0]
        stratification = labels if present.min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            np.arange(len(labels)),
            test_size=0.15,
            random_state=seed + 913,
            stratify=stratification,
        )
        ti = torch.as_tensor(train_indices, device=self.device)
        vi = torch.as_tensor(valid_indices, device=self.device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        configurations = [
            {"bins": 32, "scale": 0.35, "width": 192},
            {"bins": 64, "scale": 0.8, "width": 192},
        ]

        pilots = []
        pilot_epochs = 360 if self.device == "cuda" else 220
        pilot_allowance = 650.0 if self.device == "cuda" else 500.0

        for index, config in enumerate(configurations):
            if time.monotonic() + 30.0 >= deadline:
                break
            pilot_deadline = min(
                deadline - 120.0,
                time.monotonic() + pilot_allowance,
            )
            model, selected, score, completed = self._train(
                tx, ty,
                seed + 101 + 1543 * index,
                config,
                pilot_epochs,
                pilot_deadline,
                validation=(vx, vy),
            )
            pilots.append({
                "model": model,
                "epochs": max(1, selected),
                "score": score,
                "config": config,
                "completed": completed,
            })

        del tx, ty, vx, vy, ti, vi

        pilots.sort(key=lambda item: item["score"], reverse=True)
        members = 4 if self.device == "cuda" else 2

        for member in range(members):
            remaining = deadline - time.monotonic()
            if remaining < 20.0:
                break

            chosen = pilots[0] if member % 3 != 1 else pilots[-1]
            epochs = max(
                100,
                min(420, int(round(chosen["epochs"] * 1.15))),
            )
            member_deadline = min(
                deadline,
                time.monotonic() + remaining / (members - member),
            )
            model, _, _, completed = self._train(
                x, y,
                seed + 1009 + 7919 * member,
                chosen["config"],
                epochs,
                member_deadline,
            )
            if completed >= 20:
                self.models.append(model)

        if not self.models:
            self.models = [pilots[0]["model"]]

        del pilots, x, y
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        features = self._features(X)
        result = np.empty(len(features), dtype=np.int64)
        x = torch.from_numpy(features)

        for index in range(len(features)):
            row = x[index:index + 1]
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = probabilities.argmax(dim=1).item()

        return result
