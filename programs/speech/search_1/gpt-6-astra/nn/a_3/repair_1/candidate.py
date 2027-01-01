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
        x = torch.matmul(self.filters, power).clamp_min(1e-8).log()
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
        gate = self.second(F.silu(self.first(gate))).sigmoid()
        return x * gate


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
        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(
                    incoming, outgoing, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(outgoing),
            )
        else:
            self.skip = nn.Identity()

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
                1, 24, 5, stride=(1, 2), padding=2, bias=False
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
            _Residual(64, 96, (2, 1)),
            _Residual(96, 96),
            _Residual(96, 128, (2, 1)),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        x = self.blocks(self.stem(x)).float()
        variance, mean = torch.var_mean(x, dim=-1, unbiased=False)
        std = (variance + 1e-5).sqrt()
        # Retain coarse frequency location while pooling over time.
        x = torch.cat((mean.flatten(1), std.flatten(1)), dim=1)
        return self.head(x)


def _fuse_normalization(model):
    model.eval()
    model.stem[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(
        model.stem[0], model.stem[1]
    )
    model.stem[1] = nn.Identity()
    for block in model.blocks:
        block.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(
            block.conv1, block.bn1
        )
        block.bn1 = nn.Identity()
        block.conv2 = torch.nn.utils.fusion.fuse_conv_bn_eval(
            block.conv2, block.bn2
        )
        block.bn2 = nn.Identity()
        if isinstance(block.skip, nn.Sequential):
            block.skip[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(
                block.skip[0], block.skip[1]
            )
            block.skip[1] = nn.Identity()
    return model


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x, strength):
        batch, _, frequencies, frames = x.shape
        device = x.device
        transform = torch.zeros(batch, 2, 3, device=device)
        transform[:, 0, 0] = torch.empty(
            batch, device=device
        ).uniform_(1.0 - 0.14 * strength, 1.0 + 0.16 * strength)
        frequency_scale = torch.empty(
            batch, device=device
        ).uniform_(1.0 - 0.065 * strength, 1.0 + 0.065 * strength)
        transform[:, 1, 1] = frequency_scale
        transform[:, 0, 2] = torch.empty(
            batch, device=device
        ).uniform_(-0.18 * strength, 0.18 * strength)
        transform[:, 1, 2] = frequency_scale - 1.0

        grid = F.affine_grid(transform, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros",
            align_corners=False,
        )

        t = self.time_positions
        f = self.frequency_positions
        maximum_time = max(2, int(11 * strength))
        maximum_frequency = max(2, int(7 * strength))
        for _ in range(2):
            width = torch.randint(
                maximum_time + 1, (batch, 1, 1), device=device
            )
            start = (
                torch.rand(batch, 1, 1, device=device)
                * (frames - width + 1)
            ).floor()
            mask_t = (t >= start) & (t < start + width)

            width = torch.randint(
                maximum_frequency + 1, (batch, 1, 1), device=device
            )
            start = (
                torch.rand(batch, 1, 1, device=device)
                * (frequencies - width + 1)
            ).floor()
            mask_f = (f >= start) & (f < start + width)
            x.masked_fill_((mask_t | mask_f).unsqueeze(1), 0.0)

        noise = torch.rand(batch, 1, 1, 1, device=device)
        x = x + torch.randn_like(x) * (noise * 0.035 * strength)
        return x

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        if np.ndim(X_train) != 2 or X_train.shape[1] != 16000:
            raise ValueError("Expected X_train with shape (N, 16000).")
        labels_np = np.asarray(y_train, dtype=np.int64)
        if (
            labels_np.ndim != 1
            or len(labels_np) != len(X_train)
            or len(labels_np) == 0
        ):
            raise ValueError("Expected one integer label per waveform.")
        if labels_np.min() < 0 or labels_np.max() > 34:
            raise ValueError("Labels must be in 0..34.")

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
            allowed = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            if allowed <= 0:
                raise RuntimeError("Insufficient GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                allowed / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.frontend = _LogMel().to(self.device).eval()
        count = len(labels_np)
        labels = torch.as_tensor(labels_np, device=self.device)
        features = torch.empty(
            count, 1, 64, 101, dtype=torch.float16,
            device=self.device,
        )

        with torch.inference_mode():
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

        self.time_positions = torch.arange(
            101, device=self.device
        )[None, None, :]
        self.frequency_positions = torch.arange(
            64, device=self.device
        )[None, :, None]

        model = _Network().to(self.device)
        averaged = _Network().to(self.device)
        if self.use_cuda:
            model.to(memory_format=torch.channels_last)
            averaged.to(memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        averaged.eval()

        decay_parameters = [
            p for p in model.parameters() if p.ndim > 1
        ]
        other_parameters = [
            p for p in model.parameters() if p.ndim <= 1
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_parameters, "weight_decay": 0.01},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.0025,
            betas=(0.9, 0.98),
            foreach=True,
        )
        parameters = list(model.parameters())
        averaged_parameters = list(averaged.parameters())
        source_buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        averaged_buffers = [
            b for b in averaged.buffers() if b.is_floating_point()
        ]

        frequencies = torch.bincount(labels, minlength=35).float()
        class_weights = frequencies.clamp_min(1).rsqrt()
        class_weights /= class_weights.mean()

        batch_size = 256 if self.use_cuda else 64
        batches_per_epoch = math.ceil(count / batch_size)
        maximum_epochs = 160
        total_steps = maximum_epochs * batches_per_epoch
        warmup_steps = 2 * batches_per_epoch
        deadline = started + 4030.0
        training_started = time.monotonic()
        training_duration = max(1.0, deadline - training_started)
        step_seconds = 1.0
        step = 0
        stopped = False
        model.train()

        for epoch in range(maximum_epochs):
            permutation = torch.randperm(count, device=self.device)
            for indices in permutation.split(batch_size):
                now = time.monotonic()
                if now + max(3.0, 3.0 * step_seconds) >= deadline:
                    stopped = True
                    break

                progress = min(
                    1.0,
                    max(
                        step / total_steps,
                        (now - training_started) / training_duration,
                    ),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = warmup * (
                    1e-5 + 0.5 * (0.0025 - 1e-5)
                    * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                # Finish with milder distortions and unmixed examples.
                late_fraction = max(0.0, (progress - 0.75) / 0.25)
                strength = 1.0 - 0.45 * late_fraction
                batch = self._augment(
                    features[indices].float(), strength
                )
                target = labels[indices]
                mixing_probability = 0.5 * (1.0 - late_fraction)
                mixing = rng.random() < mixing_probability

                if mixing:
                    coefficient = float(rng.beta(0.3, 0.3))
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
                        label_smoothing=0.025,
                    )
                    if mixing:
                        loss = (
                            coefficient * loss
                            + (1.0 - coefficient)
                            * F.cross_entropy(
                                logits, target[partner],
                                weight=class_weights,
                                label_smoothing=0.025,
                            )
                        )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    parameters, 5.0,
                    error_if_nonfinite=True, foreach=True,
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
                elapsed = time.monotonic() - now
                step_seconds = 0.9 * step_seconds + 0.1 * elapsed

            if stopped:
                break

        if step == 0:
            raise RuntimeError("Time budget expired before training.")

        self.model = averaged.eval()
        normalization_layers = [
            module for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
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
        calibration_indices = torch.randperm(
            count, device=self.device
        )[:min(count, 16384)]
        with torch.no_grad():
            for indices in calibration_indices.split(batch_size):
                if time.monotonic() + max(
                    2.0, step_seconds
                ) >= started + 4145.0:
                    break
                batch = features[indices].float()
                if self.use_cuda:
                    batch = batch.contiguous(
                        memory_format=torch.channels_last
                    )
                # Match the float32 inference arithmetic.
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
        self.model = _fuse_normalization(self.model)
        if self.use_cuda:
            self.model.to(memory_format=torch.channels_last)

        del features, model, optimizer
        del parameters, averaged_parameters
        del decay_parameters, other_parameters
        del source_buffers, averaged_buffers

        with torch.inference_mode():
            waveform = torch.zeros(
                1, 16000, device=self.device, dtype=torch.float32
            )
            for _ in range(3):
                x = self.frontend(waveform)
                if self.use_cuda:
                    x = x.contiguous(memory_format=torch.channels_last)
                self.model(x)
        if self.use_cuda:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        if np.ndim(X) != 2 or X.shape[1] != 16000:
            raise ValueError("Expected X with shape (N, 16000).")

        predictions = np.empty(len(X), dtype=np.int64)
        # Every example uses the identical singleton computation.
        for index in range(len(X)):
            waveform = torch.as_tensor(
                np.asarray(X[index:index + 1]),
                dtype=torch.float32,
                device=self.device,
            )
            features = self.frontend(waveform)
            if self.use_cuda:
                features = features.contiguous(
                    memory_format=torch.channels_last
                )
            predictions[index] = self.model(features).argmax(1).item()
        return predictions
