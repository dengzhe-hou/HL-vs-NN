import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        hidden = max(8, out_channels // 8)
        self.se1 = nn.Conv2d(out_channels, hidden, 1)
        self.se2 = nn.Conv2d(hidden, out_channels, 1)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels or stride != (1, 1)
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.bn2(self.conv2(z))
        gate = z.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid(self.se2(F.silu(self.se1(gate))))
        return F.silu(residual + z * gate)

    def fuse(self):
        self.conv1 = nn.utils.fusion.fuse_conv_bn_eval(self.conv1, self.bn1)
        self.bn1 = nn.Identity()
        self.conv2 = nn.utils.fusion.fuse_conv_bn_eval(self.conv2, self.bn2)
        self.bn2 = nn.Identity()
        if isinstance(self.shortcut, nn.Sequential):
            self.shortcut = nn.utils.fusion.fuse_conv_bn_eval(
                self.shortcut[0], self.shortcut[1]
            )


class _SpeechNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, 24, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(24, 32),
            _ResidualBlock(32, 32),
            _ResidualBlock(32, 48, (2, 2)),
            _ResidualBlock(48, 48),
            _ResidualBlock(48, 80, (2, 2)),
            _ResidualBlock(80, 80),
            _ResidualBlock(80, 128, (2, 1)),
            _ResidualBlock(128, 128),
        )
        self.attention = nn.Conv2d(128, 1, 1)
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(1536, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.1)

        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        attention = self.attention(x).float().softmax(dim=3)
        x = x.float()
        mean = x.mean(dim=3)
        deviation = (x.var(dim=3, unbiased=False) + 1e-5).sqrt()
        attended = (x * attention).sum(dim=3)
        pooled = torch.cat((mean, deviation, attended), dim=1).flatten(1)
        return self.head(self.dropout(pooled))

    def fuse(self):
        self.eval()
        self.stem = nn.Sequential(
            nn.utils.fusion.fuse_conv_bn_eval(self.stem[0], self.stem[1]),
            nn.SiLU(),
        )
        for block in self.blocks:
            block.fuse()
        return self


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        self.window = torch.hann_window(400, device=self.device)
        low = math.log1p(20.0 / 700.0)
        high = math.log1p(7600.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(low, high, 66, device=self.device).exp() - 1.0
        )
        frequencies = torch.arange(257, device=self.device) * 31.25
        left = (
            (frequencies[None, :] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        right = (
            (edges[2:, None] - frequencies[None, :])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        self.filters = torch.minimum(left, right).clamp_min(0)
        self.filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
        self.frequency_positions = torch.arange(
            64, device=self.device
        ).view(1, 1, 64, 1)
        self.time_positions = torch.arange(
            101, device=self.device
        ).view(1, 1, 1, 101)

    @torch.no_grad()
    def _frontend(self, pcm):
        x = pcm.to(device=self.device, dtype=torch.float32) / 32768.0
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
        return (self.filters @ power).clamp_min_(1e-10).log_()

    def _normalize(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        variance = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + 1e-5)

    def _channels(self, x):
        centered = x - x.mean(dim=3, keepdim=True)
        return torch.cat((x, centered), dim=1).contiguous(
            memory_format=torch.channels_last
        )

    @torch.no_grad()
    def _augment(self, features, strength):
        x = features.float().unsqueeze(1)
        batch = x.shape[0]

        if self.rng.random() < 0.35:
            permutation = torch.randperm(batch, device=self.device)
            background = torch.logsumexp(x[permutation], dim=3, keepdim=True)
            background -= math.log(x.shape[3])
            background -= torch.logsumexp(
                background, dim=2, keepdim=True
            ) - math.log(x.shape[2])
            level = torch.logsumexp(
                x.flatten(2), dim=2, keepdim=True
            ).unsqueeze(3) - math.log(x.shape[2] * x.shape[3])
            attenuation = torch.empty(
                batch, 1, 1, 1, device=self.device
            ).uniform_(3.5, 8.0)
            x = torch.logaddexp(x, background + level - attenuation)

        theta = torch.zeros(batch, 2, 3, device=self.device)
        theta[:, 0, 0] = torch.empty(batch, device=self.device).uniform_(
            1.0 - 0.15 * strength, 1.0 + 0.15 * strength
        )
        theta[:, 1, 1] = torch.empty(batch, device=self.device).uniform_(
            1.0 - 0.08 * strength, 1.0 + 0.08 * strength
        )
        theta[:, 0, 2] = torch.empty(batch, device=self.device).uniform_(
            -0.20 * strength, 0.20 * strength
        )
        theta[:, 1, 2] = torch.empty(batch, device=self.device).uniform_(
            -0.025 * strength, 0.025 * strength
        )
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        floor = x.amin(dim=(2, 3), keepdim=True)
        x = F.grid_sample(
            x - floor,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ) + floor

        x = self._normalize(x)
        tilt = torch.empty(batch, 1, 1, 1, device=self.device).uniform_(
            -0.12 * strength, 0.12 * strength
        )
        x = x + tilt * (self.frequency_positions / 31.5 - 1.0)
        x = self._channels(x)

        for _ in range(2):
            widths = torch.randint(
                0, max(2, int(8 * strength) + 1),
                (batch, 1, 1, 1), device=self.device
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (64 - widths + 1)
            ).floor()
            x.masked_fill_(
                (self.frequency_positions >= starts)
                & (self.frequency_positions < starts + widths),
                0.0,
            )
            widths = torch.randint(
                0, max(2, int(12 * strength) + 1),
                (batch, 1, 1, 1), device=self.device
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (101 - widths + 1)
            ).floor()
            x.masked_fill_(
                (self.time_positions >= starts)
                & (self.time_positions < starts + widths),
                0.0,
            )
        return x

    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"

        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            limit = min(36 * 1024**3, total - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                float(limit / total), device=self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_frontend()
        labels = np.array(y_train, dtype=np.int64, order="C", copy=True)
        count = len(labels)
        classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        features = torch.empty(
            count, 64, 101, device=self.device, dtype=torch.float16
        )
        with torch.no_grad():
            for start in range(0, count, 512):
                stop = min(count, start + 512)
                pcm = torch.as_tensor(
                    np.array(
                        X_train[start:stop],
                        dtype=np.int16,
                        order="C",
                        copy=True,
                    )
                )
                features[start:stop].copy_(self._frontend(pcm))

        model = _SpeechNet(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _SpeechNet(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        source_buffers = list(model.buffers())
        target_buffers = list(ema.buffers())
        float_sources = [
            buffer for buffer in source_buffers if buffer.is_floating_point()
        ]
        float_targets = [
            buffer for buffer in target_buffers if buffer.is_floating_point()
        ]
        integer_pairs = [
            (source, destination)
            for source, destination in zip(source_buffers, target_buffers)
            if not source.is_floating_point()
        ]

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in parameters if p.ndim > 1],
                    "weight_decay": 0.01,
                },
                {
                    "params": [p for p in parameters if p.ndim <= 1],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.003,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=use_cuda,
        )

        frequencies = torch.bincount(
            y, minlength=classes
        ).float().clamp_min(1)
        weights = (frequencies.mean() / frequencies).sqrt()
        weights /= weights.mean()

        batch_size = 256 if use_cuda else 64
        training_deadline = started + 4030.0
        training_started = time.perf_counter()
        training_budget = max(1.0, training_deadline - training_started)
        warmup_seconds = min(90.0, 0.04 * training_budget)
        step = 0
        ema_updates = 0
        stop = False
        model.train()

        while not stop:
            order = torch.randperm(count, device=self.device)
            for indices in order.split(batch_size):
                now = time.perf_counter()
                if now >= training_deadline:
                    stop = True
                    break

                elapsed = now - training_started
                progress = min(1.0, elapsed / training_budget)
                warmup = min(1.0, (elapsed + 1.0) / warmup_seconds)
                cosine_progress = max(
                    0.0,
                    min(
                        1.0,
                        (elapsed - warmup_seconds)
                        / max(1.0, training_budget - warmup_seconds),
                    ),
                )
                learning_rate = warmup * (
                    2e-5 + 0.00298 * 0.5
                    * (1.0 + math.cos(math.pi * cosine_progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                strength = 1.0 if progress < 0.85 else 0.75
                x = self._augment(features[indices], strength)
                targets = y[indices]
                mix = progress < 0.92 and self.rng.random() < 0.60
                coefficient = 1.0

                if mix:
                    coefficient = float(self.rng.beta(0.2, 0.2))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    permutation = torch.randperm(
                        len(indices), device=self.device
                    )
                    x = coefficient * x + (1.0 - coefficient) * x[permutation]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(x).float()
                    losses = F.cross_entropy(
                        logits, targets, reduction="none", label_smoothing=0.025
                    )
                    sample_weights = weights[targets]
                    if mix:
                        other_targets = targets[permutation]
                        other_losses = F.cross_entropy(
                            logits,
                            other_targets,
                            reduction="none",
                            label_smoothing=0.025,
                        )
                        other_weights = weights[other_targets]
                        loss = (
                            coefficient * losses * sample_weights
                            + (1.0 - coefficient) * other_losses * other_weights
                        ).sum() / (
                            coefficient * sample_weights
                            + (1.0 - coefficient) * other_weights
                        ).sum()
                    else:
                        loss = (
                            losses * sample_weights
                        ).sum() / sample_weights.sum()

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    ema_updates += 1
                    decay = min(
                        0.995, (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            float_targets, float_sources, 1.0 - decay
                        )
                        for source, destination in integer_pairs:
                            destination.copy_(source)

                if step % 32 == 0:
                    if not bool(torch.isfinite(loss).item()):
                        raise FloatingPointError("Non-finite training loss")
                    if use_cuda:
                        torch.cuda.synchronize()

            if use_cuda:
                torch.cuda.synchronize()

        if step == 0:
            raise RuntimeError("Training budget exhausted before the first update")
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError("Non-finite training loss")
        if ema_updates == 0:
            ema.load_state_dict(model.state_dict())

        del optimizer, model, parameters, ema_parameters
        del source_buffers, target_buffers, float_sources, float_targets
        del integer_pairs, x, logits, loss

        self.model = ema.eval()
        calibration_deadline = started + 4150.0
        batch_norms = [
            module
            for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]

        if time.perf_counter() < calibration_deadline - 5.0:
            for module in batch_norms:
                module.train()
                module.momentum = 0.1

            with torch.no_grad():
                order = torch.randperm(count, device=self.device)[:12288]
                for indices in order.split(batch_size):
                    if time.perf_counter() >= calibration_deadline:
                        break
                    z = self._channels(
                        self._normalize(features[indices].float().unsqueeze(1))
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.model(z)
                if use_cuda:
                    torch.cuda.synchronize()

        self.model.eval()
        self.model.fuse()
        self.model.to(memory_format=torch.channels_last)
        del features, y, batch_norms

        if use_cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.cuda.empty_cache()

        with torch.inference_mode():
            dummy = torch.zeros(
                1, 16000, dtype=torch.int16, device=self.device
            )
            z = self._channels(
                self._normalize(self._frontend(dummy).unsqueeze(1))
            )
            for _ in range(3):
                self.model(z)
            if use_cuda:
                torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict")
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        self.model.eval()
        predictions = torch.empty(
            count, dtype=torch.long, device=self.device
        )
        for index in range(count):
            pcm = torch.as_tensor(
                np.array(
                    X[index:index + 1],
                    dtype=np.int16,
                    order="C",
                    copy=True,
                )
            )
            z = self._channels(
                self._normalize(self._frontend(pcm).unsqueeze(1))
            )
            predictions[index] = self.model(z).argmax(dim=1)[0]
        return predictions.cpu().numpy()
