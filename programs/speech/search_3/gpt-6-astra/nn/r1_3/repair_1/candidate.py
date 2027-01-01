import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        low = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
        high = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
        mel = torch.linspace(low, high, 66)
        edges = 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)
        frequencies = torch.arange(257).float() * (16000.0 / 512.0)
        left = frequencies[None] - edges[:-2, None]
        left = left / (edges[1:-1] - edges[:-2])[:, None]
        right = edges[2:, None] - frequencies[None]
        right = right / (edges[2:] - edges[1:-1])[:, None]
        filters = torch.minimum(left, right).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters)

    def forward(self, pcm):
        x = pcm.float() / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        spectrum = torch.stft(
            x,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        z = torch.matmul(self.filters, power).clamp_min(1e-8).log()
        mean = z.mean(dim=(1, 2), keepdim=True)
        variance = (z - mean).square().mean(dim=(1, 2), keepdim=True)
        return ((z - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(
            _Residual(32, 32),
            _Residual(32, 32),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48),
            _Residual(48, 72, (2, 2)),
            _Residual(72, 72),
            _Residual(72, 96, (2, 2)),
            _Residual(96, 96),
        )
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(96 * 4, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Residual):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = x.mean(dim=3).flatten(1)
        return self.head(self.dropout(x))


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x, strength):
        batch, _, height, width = x.shape
        theta = torch.zeros(batch, 2, 3, device=self.device)
        theta[:, 0, 0] = torch.empty(
            batch, device=self.device
        ).uniform_(1.0 - 0.17 * strength, 1.0 + 0.17 * strength)
        theta[:, 1, 1] = torch.empty(
            batch, device=self.device
        ).uniform_(1.0 - 0.06 * strength, 1.0 + 0.06 * strength)
        theta[:, 0, 2] = torch.empty(
            batch, device=self.device
        ).uniform_(-0.20 * strength, 0.20 * strength)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="border", align_corners=False
        )

        time_positions = torch.arange(width, device=self.device)[None, None, :]
        freq_positions = torch.arange(height, device=self.device)[None, None, :]
        time_width = torch.randint(
            0, max(2, int(14 * strength) + 1), (batch, 2, 1),
            device=self.device,
        )
        freq_width = torch.randint(
            0, max(2, int(8 * strength) + 1), (batch, 2, 1),
            device=self.device,
        )
        time_start = (
            torch.rand(batch, 2, 1, device=self.device)
            * (width - time_width + 1)
        ).floor()
        freq_start = (
            torch.rand(batch, 2, 1, device=self.device)
            * (height - freq_width + 1)
        ).floor()
        time_mask = (
            (time_positions >= time_start)
            & (time_positions < time_start + time_width)
        ).any(dim=1)
        freq_mask = (
            (freq_positions >= freq_start)
            & (freq_positions < freq_start + freq_width)
        ).any(dim=1)
        mask = time_mask[:, None, None, :] | freq_mask[:, None, :, None]
        x = x.masked_fill(mask, 0.0)
        noise_scale = torch.rand(
            batch, 1, 1, 1, device=self.device
        ) * (0.025 * strength)
        return x + torch.randn_like(x) * noise_scale

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.use_cuda = self.device.type == "cuda"

        if self.use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            usable_memory = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            if usable_memory <= 0:
                raise RuntimeError("Insufficient GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                usable_memory / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)
        if X_train.ndim != 2 or X_train.shape[1] != 16000:
            raise ValueError("X_train must have shape (N, 16000).")
        if y_train.ndim != 1 or len(y_train) != len(X_train):
            raise ValueError("y_train must contain one label per sample.")
        if len(y_train) == 0:
            raise ValueError("Training data is empty.")
        if y_train.min() < 0 or y_train.max() > 34:
            raise ValueError("Labels must be integers from 0 through 34.")

        self.frontend = _Frontend().to(self.device).eval()
        count = len(X_train)
        features = torch.empty(
            count, 1, 64, 101,
            dtype=torch.float16 if self.use_cuda else torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            for start in range(0, count, 256):
                pcm = torch.as_tensor(
                    np.ascontiguousarray(X_train[start:start + 256]),
                    device=self.device,
                )
                features[start:start + len(pcm)].copy_(self.frontend(pcm))

        labels = torch.as_tensor(
            np.ascontiguousarray(y_train), device=self.device, dtype=torch.long
        )
        model = _Network(35).to(
            device=self.device, memory_format=torch.channels_last
        )
        averaged = _Network(35).to(
            device=self.device, memory_format=torch.channels_last
        )
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        averaged.eval()

        decay_parameters = []
        other_parameters = []
        for parameter in model.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_parameters, "weight_decay": 0.015},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.003,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.use_cuda,
        )
        current_parameters = list(model.parameters())
        average_parameters = list(averaged.parameters())
        current_buffers = list(model.buffers())
        average_buffers = list(averaged.buffers())

        batch_size = 256 if self.use_cuda else 64
        steps_per_epoch = math.ceil(count / batch_size)
        maximum_epochs = 160
        maximum_steps = maximum_epochs * steps_per_epoch
        training_started = time.monotonic()
        training_budget = max(1.0, 4090.0 - (training_started - started))
        deadline = training_started + training_budget
        completed = 0
        progress = 0.0
        stopped = False
        model.train()

        for epoch in range(maximum_epochs):
            permutation = torch.randperm(count, device=self.device)
            for start in range(0, count, batch_size):
                now = time.monotonic()
                if now >= deadline:
                    stopped = True
                    break

                elapsed_progress = (now - training_started) / training_budget
                progress = min(
                    1.0, max(completed / maximum_steps, elapsed_progress)
                )
                warmup = min(1.0, (completed + 1) / (3 * steps_per_epoch))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                learning_rate = warmup * (0.000025 + 0.002975 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                index = permutation[start:start + batch_size]
                x = features[index].float()
                target = labels[index]
                strength = 1.0 if progress < 0.85 else 0.65
                x = self._augment(x, strength)

                mix = (
                    len(index) > 1
                    and self.rng.random() < (0.55 if progress < 0.85 else 0.2)
                )
                if mix:
                    coefficient = float(self.rng.beta(0.3, 0.3))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    partner = torch.randperm(len(index), device=self.device)
                    x = coefficient * x + (1.0 - coefficient) * x[partner]
                    second_target = target[partner]

                x = x.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_cuda,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.float(), target, label_smoothing=0.035
                    )
                    if mix:
                        loss = coefficient * loss + (
                            1.0 - coefficient
                        ) * F.cross_entropy(
                            logits.float(),
                            second_target,
                            label_smoothing=0.035,
                        )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    current_parameters, 5.0, foreach=True
                )
                optimizer.step()
                completed += 1

                with torch.no_grad():
                    averaging_decay = min(
                        0.995, (1.0 + completed) / (10.0 + completed)
                    )
                    torch._foreach_lerp_(
                        average_parameters,
                        current_parameters,
                        1.0 - averaging_decay,
                    )
                    for average_buffer, current_buffer in zip(
                        average_buffers, current_buffers
                    ):
                        if average_buffer.is_floating_point():
                            average_buffer.lerp_(
                                current_buffer, 1.0 - averaging_decay
                            )
                        else:
                            average_buffer.copy_(current_buffer)

                if completed % 32 == 0:
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise FloatingPointError("Non-finite training loss.")
                    if self.use_cuda:
                        torch.cuda.synchronize()

            if stopped:
                break

        self.model = averaged.eval()
        del optimizer, model, features, labels
        del current_parameters, average_parameters
        del current_buffers, average_buffers
        if self.use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup_pcm = torch.zeros(
                1, 16000, dtype=torch.int16, device=self.device
            )
            self._predict_one(warmup_pcm)
        return self

    def _predict_one(self, pcm):
        x = self.frontend(pcm)
        x = x.to(
            dtype=torch.float16 if self.use_cuda else torch.float32
        ).float()
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_cuda,
        ):
            return self.model(x).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != 16000:
            raise ValueError("X must have shape (N, 16000).")
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        predictions = torch.empty(
            count, dtype=torch.long, device=self.device
        )
        for start in range(0, count, 256):
            pcm = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 256]),
                device=self.device,
            )
            for offset in range(len(pcm)):
                predictions[start + offset:start + offset + 1].copy_(
                    self._predict_one(pcm[offset:offset + 1])
                )
        return predictions.cpu().numpy()
