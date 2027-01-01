import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, mean, scale, edges, width=256):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("scale", scale.clone())
        self.register_buffer("left", edges[:, :-1].clone())
        self.register_buffer(
            "span", (edges[:, 1:] - edges[:, :-1]).clamp_min(1e-4)
        )
        self.register_buffer(
            "frequencies",
            torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float32),
        )
        bins = edges.shape[1] - 1
        self.input = nn.Linear(54 + 10 * bins + 80, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(width * 2, width),
                nn.Dropout(0.05),
            )
            for _ in range(3)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, 7),
        )

    def forward(self, x):
        z = ((x - self.mean) / self.scale).clamp(-12.0, 12.0)
        numerical = z[:, :10]
        piecewise = (
            (numerical.unsqueeze(-1) - self.left) / self.span
        ).clamp(0.0, 1.0)
        angles = numerical.unsqueeze(-1) * self.frequencies * math.pi
        features = torch.cat(
            [
                z,
                piecewise.flatten(1),
                torch.sin(angles).flatten(1),
                torch.cos(angles).flatten(1),
            ],
            dim=1,
        )
        h = self.input(features)
        for block in self.blocks:
            h = h + 0.5 * block(h)
        return self.head(h)


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _statistics(x):
        mean = x.mean(dim=0)
        scale = x.std(dim=0, unbiased=False).clamp_min(1e-3)
        mean[10:] = 0.0
        scale[10:] = 1.0
        numerical = (x[:, :10] - mean[:10]) / scale[:10]
        quantiles = torch.linspace(0.0, 1.0, 33, device=x.device)
        edges = torch.quantile(numerical, quantiles, dim=0).transpose(0, 1)
        return mean, scale, edges

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    def _learning_rate(epoch):
        warmup = min(1.0, (epoch + 1) / 8.0)
        progress = min(1.0, max(0.0, (epoch - 8) / 392.0))
        return warmup * (
            0.00008 + 0.00172 * 0.5 * (1.0 + math.cos(math.pi * progress))
        )

    @torch.no_grad()
    def _evaluate(self, model, x, y):
        model.eval()
        correct = 0
        total_loss = 0.0
        for start in range(0, len(y), 1024):
            logits = model(x[start:start + 1024])
            target = y[start:start + 1024]
            correct += int((logits.argmax(1) == target).sum().item())
            total_loss += float(
                nn.functional.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
            )
        return correct / len(y), total_loss / len(y)

    def _train(self, model, x, y, epochs, deadline, validation=None):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0018,
            weight_decay=0.002,
        )
        best_state = None
        best_accuracy = -1.0
        best_loss = float("inf")
        best_epoch = 1
        completed = 0

        for epoch in range(epochs):
            if time.perf_counter() >= deadline:
                break
            model.train()
            lr = self._learning_rate(epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            order = torch.randperm(len(y), device=x.device)

            for batch_number, indices in enumerate(order.split(256)):
                if batch_number % 8 == 0 and time.perf_counter() >= deadline:
                    return best_state, best_epoch, completed
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.01
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            completed = epoch + 1

            if validation is not None and (
                completed % 4 == 0 or completed == epochs
            ):
                accuracy, val_loss = self._evaluate(
                    model, validation[0], validation[1]
                )
                improved = (
                    accuracy > best_accuracy
                    or (
                        accuracy == best_accuracy
                        and val_loss < best_loss
                    )
                )
                if improved:
                    best_accuracy = accuracy
                    best_loss = val_loss
                    best_epoch = completed
                    best_state = self._snapshot(model)
                if completed >= 120 and completed - best_epoch >= 72:
                    break

        return best_state, best_epoch, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        deadline = started + 4080.0
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allowed_memory = min(
                36 * 1024 ** 3,
                max(0, total_memory - 4 * 1024 ** 3),
            )
            if allowed_memory <= 0:
                raise RuntimeError("Insufficient GPU memory reservation.")
            torch.cuda.set_per_process_memory_fraction(
                allowed_memory / total_memory, 0
            )
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        x_numpy = np.asarray(X_train, dtype=np.float32)
        y_numpy = np.asarray(y_train, dtype=np.int64)
        x = torch.as_tensor(x_numpy, device=self.device)
        y = torch.as_tensor(y_numpy, device=self.device)

        indices = np.arange(len(y_numpy))
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.16,
            random_state=seed,
            stratify=y_numpy,
        )
        train_indices = torch.as_tensor(
            train_indices, device=self.device, dtype=torch.long
        )
        valid_indices = torch.as_tensor(
            valid_indices, device=self.device, dtype=torch.long
        )
        xt, yt = x[train_indices], y[train_indices]
        xv, yv = x[valid_indices], y[valid_indices]

        selection_model = _Network(*self._statistics(xt)).to(self.device)
        selection_deadline = min(
            deadline - 120.0, started + 1300.0
        )
        best_state, selected_epochs, completed = self._train(
            selection_model,
            xt,
            yt,
            epochs=400,
            deadline=selection_deadline,
            validation=(xv, yv),
        )
        if best_state is not None:
            selection_model.load_state_dict(best_state)
        else:
            selected_epochs = max(1, completed)

        selection_model.eval()
        fallback = selection_model.cpu()
        self.models = []
        del xt, yt, xv, yv, best_state

        full_statistics = self._statistics(x)
        target_epochs = min(400, max(80, selected_epochs))

        for member in range(3):
            now = time.perf_counter()
            remaining = deadline - now
            if remaining < 30.0:
                break

            member_seed = seed + 1009 * (member + 1)
            torch.manual_seed(member_seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed)

            model = _Network(*full_statistics).to(self.device)
            member_deadline = now + remaining / (3 - member)
            _, _, trained_epochs = self._train(
                model,
                x,
                y,
                epochs=target_epochs,
                deadline=member_deadline,
            )
            if trained_epochs >= min(40, target_epochs):
                self.models.append(model.eval().cpu())
            del model

        if not self.models:
            self.models = [fallback]
        del fallback

        for model in self.models:
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

        self.classes_ = np.arange(7, dtype=np.int64)
        return self

    @torch.inference_mode()
    def predict(self, X):
        x_numpy = np.asarray(X, dtype=np.float32)
        predictions = np.empty(len(x_numpy), dtype=np.int64)

        # Fixed singleton execution makes predictions independent of batching
        # and ordering, including floating-point reduction behavior.
        for index in range(len(x_numpy)):
            row = torch.from_numpy(
                np.array(x_numpy[index:index + 1], dtype=np.float32, copy=True)
            )
            probabilities = None
            for model in self.models:
                current = torch.softmax(model(row), dim=1)
                if probabilities is None:
                    probabilities = current
                else:
                    probabilities.add_(current)
            predictions[index] = int(probabilities.argmax(dim=1).item())

        return predictions
