import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        edges = 700.0 * (
            torch.linspace(
                math.log1p(40.0 / 700.0),
                math.log1p(7600.0 / 700.0),
                66,
            ).exp() - 1.0
        )
        hz = torch.arange(257) * 31.25
        rising = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        falling = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        filters = torch.minimum(rising, falling).clamp_min(0)
        filters /= filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters)

    def forward(self, waveform):
        waveform = waveform.float() / 32768.0
        waveform = waveform - waveform.mean(-1, keepdim=True)
        spectrum = torch.stft(
            waveform,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        x = (self.filters @ power).clamp_min(1e-8).log()
        variance, mean = torch.var_mean(
            x, dim=(-2, -1), unbiased=False, keepdim=True
        )
        return ((x - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.first = nn.Conv2d(channels, hidden, 1)
        self.second = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean((-2, -1), keepdim=True)
        return x * self.second(F.silu(self.first(gate))).sigmoid()


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(
            outgoing, outgoing, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = _SE(outgoing)
        self.skip = (
            nn.Identity()
            if incoming == outgoing and stride == (1, 1)
            else nn.Sequential(
                nn.Conv2d(
                    incoming, outgoing, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(outgoing),
            )
        )

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.bn1(self.conv1(x)))
        x = self.se(self.bn2(self.conv2(x)))
        return F.silu(x + residual)


class _Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                1, 24, 5, stride=(2, 1), padding=2, bias=False
            ),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _Residual(24, 24),
            _Residual(24, 40, (2, 2)),
            _Residual(40, 40),
            _Residual(40, 64, (2, 2)),
            _Residual(64, 64),
            _Residual(64, 96, (2, 2)),
            _Residual(96, 96),
            _Residual(96, 128),
        )
        self.head = nn.Sequential(
            nn.Linear(640, 192),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(192, 35),
        )
        for module in self.modules():
            if isinstance(module, _Residual):
                nn.init.constant_(module.bn2.weight, 0.1)

    def forward(self, x):
        x = self.blocks(self.stem(x)).float()
        frequency_summary = x.mean(-1).flatten(1)
        std = x.var((-2, -1), unbiased=False).add(1e-5).sqrt()
        return self.head(torch.cat((frequency_summary, std), dim=1))


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x, strength):
        batch, _, frequencies, frames = x.shape
        device = x.device
        transform = torch.zeros(batch, 2, 3, device=device)
        transform[:, 0, 0] = 1.0 + torch.empty(
            batch, device=device
        ).uniform_(-0.15, 0.15) * strength
        frequency_scale = 1.0 + torch.empty(
            batch, device=device
        ).uniform_(-0.07, 0.07) * strength
        transform[:, 1, 1] = frequency_scale
        transform[:, 0, 2] = torch.empty(
            batch, device=device
        ).uniform_(-0.18, 0.18) * strength
        transform[:, 1, 2] = frequency_scale - 1.0
        grid = F.affine_grid(transform, x.shape, align_corners=False)
        x = F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

        tilt = torch.empty(batch, 1, 1, 1, device=device).uniform_(
            -0.12, 0.12
        ) * strength
        x = x + tilt * self.frequency_axis
        time_width = max(2, int(10 * strength))
        frequency_width = max(2, int(6 * strength))

        for _ in range(2):
            width = torch.randint(
                time_width + 1, (batch, 1, 1), device=device
            )
            start = (
                torch.rand(batch, 1, 1, device=device)
                * (frames - width + 1)
            ).floor()
            time_mask = (self.time_positions >= start) & (
                self.time_positions < start + width
            )
            width = torch.randint(
                frequency_width + 1, (batch, 1, 1), device=device
            )
            start = (
                torch.rand(batch, 1, 1, device=device)
                * (frequencies - width + 1)
            ).floor()
            frequency_mask = (self.frequency_positions >= start) & (
                self.frequency_positions < start + width
            )
            x.masked_fill_(
                (time_mask | frequency_mask).unsqueeze(1), 0
            )
        return x

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_cuda = self.device.type == "cuda"
        if self.use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            usable_memory = min(
                36 * 1024**3, total_memory - 4 * 1024**3
            )
            torch.cuda.set_per_process_memory_fraction(
                usable_memory / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        labels_np = np.asarray(y_train, dtype=np.int64)
        if (
            np.ndim(X_train) != 2
            or X_train.shape[1] != 16000
            or labels_np.ndim != 1
            or len(X_train) != len(labels_np)
            or len(labels_np) == 0
        ):
            raise ValueError("Expected X shaped (N,16000) and y shaped (N,).")
        if labels_np.min() < 0 or labels_np.max() > 34:
            raise ValueError("Labels must be integers in 0..34.")

        count = len(labels_np)
        labels = torch.as_tensor(labels_np, device=self.device)
        self.frontend = _LogMel().to(self.device).eval()
        features = torch.empty(
            count, 1, 64, 101,
            dtype=torch.float16,
            device=self.device,
        )
        with torch.no_grad():
            for start in range(0, count, 512):
                waveform = torch.as_tensor(
                    np.asarray(X_train[start:start + 512]),
                    device=self.device,
                    dtype=torch.float32,
                )
                features[start:start + len(waveform)].copy_(
                    self.frontend(waveform)
                )
        del waveform

        self.time_positions = torch.arange(
            101, device=self.device
        )[None, None, :]
        self.frequency_positions = torch.arange(
            64, device=self.device
        )[None, :, None]
        self.frequency_axis = torch.linspace(
            -1, 1, 64, device=self.device
        )[None, None, :, None]

        model = _Network().to(self.device)
        averaged = _Network().to(self.device)
        if self.use_cuda:
            model.to(memory_format=torch.channels_last)
            averaged.to(memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        averaged.eval()

        parameters = list(model.parameters())
        averaged_parameters = list(averaged.parameters())
        source_buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        averaged_buffers = [
            b for b in averaged.buffers() if b.is_floating_point()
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
            lr=0.0025,
            betas=(0.9, 0.98),
            foreach=True,
        )

        frequencies = torch.bincount(labels, minlength=35).float()
        class_weights = frequencies.clamp_min(1).pow(-0.25)
        class_weights /= class_weights.mean()

        batch_size = 256 if self.use_cuda else 64
        batches_per_epoch = math.ceil(count / batch_size)
        maximum_epochs = 160
        total_steps = maximum_epochs * batches_per_epoch
        warmup_steps = 2 * batches_per_epoch
        training_deadline = started + 4030.0
        training_started = time.monotonic()
        available_time = max(1.0, training_deadline - training_started)
        step = 0
        step_seconds = 1.0
        stopped = False
        model.train()

        for epoch in range(maximum_epochs):
            permutation = torch.randperm(count, device=self.device)
            for indices in permutation.split(batch_size):
                step_started = time.monotonic()
                if step_started + max(3.0, 3 * step_seconds) >= training_deadline:
                    stopped = True
                    break

                progress = min(
                    1.0,
                    max(
                        step / total_steps,
                        (step_started - training_started) / available_time,
                    ),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = warmup * (
                    0.000015
                    + 0.5 * (0.0025 - 0.000015)
                    * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 - 0.45 * max(
                    0.0, (progress - 0.75) / 0.25
                )
                batch = self._augment(
                    features[indices].float(), strength
                )
                target = labels[indices]
                mixing = rng.random() < (
                    0.55 if progress < 0.8 else 0.2
                )
                if mixing:
                    coefficient = float(rng.beta(0.2, 0.2))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    partner = torch.randperm(
                        len(indices), device=self.device
                    )
                    batch = batch.lerp(
                        batch[partner], 1.0 - coefficient
                    )

                if self.use_cuda:
                    batch = batch.contiguous(
                        memory_format=torch.channels_last
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_cuda,
                ):
                    logits = model(batch)
                    loss = F.cross_entropy(
                        logits,
                        target,
                        weight=class_weights,
                        label_smoothing=0.025,
                    )
                    if mixing:
                        loss = coefficient * loss + (
                            1.0 - coefficient
                        ) * F.cross_entropy(
                            logits,
                            target[partner],
                            weight=class_weights,
                            label_smoothing=0.025,
                        )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    5.0,
                    error_if_nonfinite=True,
                    foreach=True,
                )
                optimizer.step()
                step += 1

                decay = min(0.995, (step + 1.0) / (step + 10.0))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        averaged_parameters, parameters, 1.0 - decay
                    )
                    torch._foreach_lerp_(
                        averaged_buffers, source_buffers, 1.0 - decay
                    )

                if self.use_cuda:
                    torch.cuda.synchronize(self.device)
                duration = time.monotonic() - step_started
                step_seconds = 0.9 * step_seconds + 0.1 * duration

            if stopped:
                break

        if step == 0:
            raise RuntimeError("Training budget expired before an update.")

        self.model = averaged.eval()
        normalization_layers = [
            m for m in self.model.modules()
            if isinstance(m, nn.BatchNorm2d)
        ]
        saved_statistics = [
            (
                layer.running_mean.clone(),
                layer.running_var.clone(),
                layer.num_batches_tracked.clone(),
                layer.momentum,
            )
            for layer in normalization_layers
        ]
        for layer in normalization_layers:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()

        calibration_batches = 0
        calibration_indices = torch.randperm(count, device=self.device)
        with torch.no_grad():
            for indices in calibration_indices[:min(count, 12288)].split(
                batch_size
            ):
                if time.monotonic() >= started + 4140.0:
                    break
                batch = features[indices].float()
                if self.use_cuda:
                    batch = batch.contiguous(
                        memory_format=torch.channels_last
                    )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_cuda,
                ):
                    self.model(batch)
                calibration_batches += 1
                if self.use_cuda:
                    torch.cuda.synchronize(self.device)

        with torch.no_grad():
            for layer, statistics in zip(
                normalization_layers, saved_statistics
            ):
                mean, variance, tracked, momentum = statistics
                if calibration_batches < 8:
                    layer.running_mean.copy_(mean)
                    layer.running_var.copy_(variance)
                    layer.num_batches_tracked.copy_(tracked)
                layer.momentum = momentum

        self.model.eval()
        del features, model, optimizer, parameters, averaged_parameters
        del source_buffers, averaged_buffers, batch, logits, loss
        del labels, calibration_indices, permutation

        self._waveform = torch.empty(
            (1, 16000), device=self.device, dtype=torch.float32
        )
        with torch.inference_mode():
            self._waveform.zero_()
            for _ in range(3):
                self.model(
                    self.frontend(self._waveform).contiguous(
                        memory_format=torch.channels_last
                    )
                )
        if self.use_cuda:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        if np.ndim(X) != 2 or X.shape[1] != 16000:
            raise ValueError("Expected waveforms with shape (N,16000).")

        predictions = np.empty(len(X), dtype=np.int64)
        for index in range(len(X)):
            waveform = torch.as_tensor(
                np.asarray(X[index:index + 1]),
                dtype=torch.float32,
                device=self.device,
            )
            self._waveform.copy_(waveform)
            features = self.frontend(self._waveform).contiguous(
                memory_format=torch.channels_last
            )
            logits = self.model(features)
            predictions[index] = logits.argmax(1).item()
        return predictions
