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
                math.log1p(20.0 / 700.0),
                math.log1p(7800.0 / 700.0),
                66,
            ).exp() - 1.0
        )
        hz = torch.arange(257) * 31.25
        left = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        filters = torch.minimum(left, right).clamp_min(0)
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


class _ConvNorm(nn.Module):
    def __init__(self, incoming, outgoing, kernel, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(
            incoming, outgoing, kernel, stride=stride,
            padding=padding, bias=False
        )
        self.norm = nn.BatchNorm2d(outgoing)

    def forward(self, x):
        return self.norm(self.conv(x))

    def fuse(self):
        self.conv = torch.nn.utils.fusion.fuse_conv_bn_eval(
            self.conv, self.norm
        )
        self.norm = nn.Identity()


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.first = nn.Conv2d(channels, hidden, 1)
        self.second = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean((-2, -1), keepdim=True)
        gate = self.second(F.silu(self.first(gate))).sigmoid()
        return x * gate


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1)):
        super().__init__()
        self.first = _ConvNorm(incoming, outgoing, 3, stride, 1)
        self.second = _ConvNorm(outgoing, outgoing, 3, 1, 1)
        self.se = _SE(outgoing)
        self.skip = (
            _ConvNorm(incoming, outgoing, 1, stride)
            if incoming != outgoing or stride != (1, 1)
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.first(x))
        return F.silu(self.se(self.second(x)) + residual)


class _Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = _ConvNorm(1, 32, 5, (2, 1), 2)
        self.blocks = nn.Sequential(
            _Residual(32, 32),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48),
            _Residual(48, 80, (2, 2)),
            _Residual(80, 80),
            _Residual(80, 128, (2, 2)),
            _Residual(128, 128),
        )
        # Preserve four frequency regions rather than pooling away pitch structure.
        self.head = nn.Sequential(
            nn.Linear(128 * 4 * 2, 256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        x = self.blocks(F.silu(self.stem(x))).float()
        variance, mean = torch.var_mean(x, dim=-1, unbiased=False)
        pooled = torch.cat((mean, (variance + 1e-5).sqrt()), dim=1)
        return self.head(pooled.flatten(1))

    def fuse(self):
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, _ConvNorm):
                module.fuse()


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x, strength):
        batch, _, frequencies, frames = x.shape
        device = x.device

        transform = torch.zeros(batch, 2, 3, device=device)
        scale_t = torch.empty(batch, device=device).uniform_(
            1.0 - 0.15 * strength, 1.0 + 0.15 * strength
        )
        scale_f = torch.empty(batch, device=device).uniform_(
            1.0 - 0.08 * strength, 1.0 + 0.08 * strength
        )
        transform[:, 0, 0] = scale_t
        transform[:, 1, 1] = scale_f
        transform[:, 0, 2] = torch.empty(batch, device=device).uniform_(
            -0.18 * strength, 0.18 * strength
        )
        transform[:, 1, 2] = scale_f - 1.0

        grid = F.affine_grid(transform, x.shape, align_corners=False)
        floor = x.amin(dim=(-2, -1), keepdim=True)
        x = F.grid_sample(
            x - floor, grid, mode="bilinear",
            padding_mode="zeros", align_corners=False
        ) + floor

        time_positions = self.time_positions
        frequency_positions = self.frequency_positions
        max_time_width = max(1, int(11 * strength))
        max_frequency_width = max(1, int(7 * strength))

        for _ in range(2):
            width = torch.randint(
                0, max_time_width + 1, (batch, 1, 1), device=device
            )
            start = (
                torch.rand(batch, 1, 1, device=device)
                * (frames - width + 1)
            ).floor()
            time_mask = (time_positions >= start) & (
                time_positions < start + width
            )

            width = torch.randint(
                0, max_frequency_width + 1, (batch, 1, 1), device=device
            )
            start = (
                torch.rand(batch, 1, 1, device=device)
                * (frequencies - width + 1)
            ).floor()
            frequency_mask = (frequency_positions >= start) & (
                frequency_positions < start + width
            )
            x.masked_fill_((time_mask | frequency_mask).unsqueeze(1), 0)

        noise = torch.rand(batch, 1, 1, 1, device=device)
        return x + torch.randn_like(x) * (noise * 0.025 * strength)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.use_cuda = self.device.type == "cuda"
        if self.use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            allowed_memory = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            torch.cuda.set_per_process_memory_fraction(
                allowed_memory / total_memory, self.device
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
            raise ValueError("Expected X shaped (N, 16000) and y shaped (N,).")
        if labels_np.min() < 0 or labels_np.max() > 34:
            raise ValueError("Labels must be integers in 0..34.")

        self.frontend = _LogMel().to(self.device).eval()
        self.time_positions = torch.arange(
            101, device=self.device
        )[None, None, :]
        self.frequency_positions = torch.arange(
            64, device=self.device
        )[None, :, None]

        count = len(labels_np)
        labels = torch.as_tensor(labels_np, device=self.device)
        features = torch.empty(
            count, 1, 64, 101, device=self.device, dtype=torch.float16
        )
        with torch.no_grad():
            for start in range(0, count, 512):
                end = min(start + 512, count)
                waveform = torch.as_tensor(
                    np.asarray(X_train[start:end]),
                    device=self.device,
                    dtype=torch.float32,
                )
                features[start:end].copy_(self.frontend(waveform))
        if self.use_cuda:
            torch.cuda.synchronize(self.device)

        model = _Network().to(self.device)
        averaged = _Network().to(self.device)
        if self.use_cuda:
            model.to(memory_format=torch.channels_last)
            averaged.to(memory_format=torch.channels_last)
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
                {"params": decay_parameters, "weight_decay": 0.008},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.0025,
            betas=(0.9, 0.98),
            foreach=True,
        )

        frequencies = torch.bincount(labels, minlength=35).float()
        class_weights = frequencies.clamp_min(1).pow(-0.35)
        class_weights /= class_weights.mean()

        parameters = list(model.parameters())
        average_parameters = list(averaged.parameters())
        source_buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        average_buffers = [
            b for b in averaged.buffers() if b.is_floating_point()
        ]

        batch_size = 256 if self.use_cuda else 64
        batches_per_epoch = math.ceil(count / batch_size)
        maximum_epochs = 160
        maximum_steps = maximum_epochs * batches_per_epoch
        warmup_steps = 2 * batches_per_epoch
        deadline = started + 4030.0
        training_started = time.monotonic()
        available_time = max(1.0, deadline - training_started)

        step = 0
        step_seconds = 1.0
        stopped = False
        model.train()

        for epoch in range(maximum_epochs):
            permutation = torch.randperm(count, device=self.device)
            for indices in permutation.split(batch_size):
                step_started = time.monotonic()
                if step_started + max(3.0, 3 * step_seconds) >= deadline:
                    stopped = True
                    break

                time_progress = (
                    step_started - training_started
                ) / available_time
                progress = min(
                    1.0, max(step / maximum_steps, time_progress)
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = warmup * (
                    0.000012
                    + 0.5 * (0.0025 - 0.000012)
                    * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 - 0.35 * max(
                    0.0, (progress - 0.8) / 0.2
                )
                batch = self._augment(
                    features[indices].float(), strength
                )
                target = labels[indices]

                mixing = progress < 0.9 and rng.random() < 0.4
                if mixing:
                    coefficient = float(rng.beta(0.2, 0.2))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    partner = torch.randperm(
                        len(indices), device=self.device
                    )
                    batch = (
                        batch * coefficient
                        + batch[partner] * (1.0 - coefficient)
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
                        logits, target, weight=class_weights,
                        label_smoothing=0.025
                    )
                    if mixing:
                        loss = coefficient * loss + (
                            1.0 - coefficient
                        ) * F.cross_entropy(
                            logits, target[partner],
                            weight=class_weights,
                            label_smoothing=0.025
                        )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    parameters, 5.0,
                    error_if_nonfinite=True, foreach=True
                )
                optimizer.step()
                step += 1

                decay = min(0.995, (step + 1.0) / (step + 10.0))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        average_parameters, parameters, 1.0 - decay
                    )
                    torch._foreach_lerp_(
                        average_buffers, source_buffers, 1.0 - decay
                    )

                if self.use_cuda:
                    torch.cuda.synchronize(self.device)
                duration = time.monotonic() - step_started
                step_seconds = 0.9 * step_seconds + 0.1 * duration

            if stopped:
                break

        if step == 0:
            raise RuntimeError("Training budget expired before the first update.")

        self.model = averaged.eval()
        normalization_layers = [
            m for m in self.model.modules()
            if isinstance(m, nn.BatchNorm2d)
        ]
        saved_statistics = [
            (
                m.running_mean.clone(),
                m.running_var.clone(),
                m.num_batches_tracked.clone(),
                m.momentum,
            )
            for m in normalization_layers
        ]
        for layer in normalization_layers:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()

        calibration_batches = 0
        calibration_indices = torch.randperm(
            count, device=self.device
        )[:min(count, 8192)]
        with torch.no_grad():
            for indices in calibration_indices.split(batch_size):
                if time.monotonic() + max(
                    2.0, step_seconds
                ) >= started + 4140.0:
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
            for layer, saved in zip(
                normalization_layers, saved_statistics
            ):
                mean, variance, tracked, momentum = saved
                if calibration_batches < 8:
                    layer.running_mean.copy_(mean)
                    layer.running_var.copy_(variance)
                    layer.num_batches_tracked.copy_(tracked)
                layer.momentum = momentum

        self.model.eval()
        self.model.fuse()

        del features, model, optimizer
        del parameters, average_parameters, source_buffers, average_buffers
        del decay_parameters, other_parameters

        # Every prediction uses this exact shape and precision.
        with torch.inference_mode():
            waveform = torch.zeros(1, 16000, device=self.device)
            for _ in range(3):
                batch = self.frontend(waveform)
                if self.use_cuda:
                    batch = batch.contiguous(
                        memory_format=torch.channels_last
                    )
                self.model(batch)
        if self.use_cuda:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        if np.ndim(X) != 2 or X.shape[1] != 16000:
            raise ValueError("Expected waveforms shaped (N, 16000).")

        predictions = np.empty(len(X), dtype=np.int64)
        for index in range(len(X)):
            waveform = torch.as_tensor(
                np.asarray(X[index:index + 1]),
                device=self.device,
                dtype=torch.float32,
            )
            batch = self.frontend(waveform)
            if self.use_cuda:
                batch = batch.contiguous(
                    memory_format=torch.channels_last
                )
            predictions[index] = self.model(batch).argmax(1).item()
        return predictions
