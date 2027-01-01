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
        lo = math.log1p(40.0 / 700.0)
        hi = math.log1p(7600.0 / 700.0)
        edges = 700.0 * (torch.linspace(lo, hi, 66).exp() - 1.0)
        frequencies = torch.arange(257) * (16000.0 / 512.0)
        rising = (
            (frequencies[None, :] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        falling = (
            (edges[2:, None] - frequencies[None, :])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        filters = torch.minimum(rising, falling).clamp_min(0)
        filters /= filters.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters)

    def forward(self, waveform):
        waveform = waveform.float() / 32768.0
        waveform = waveform - waveform.mean(dim=-1, keepdim=True)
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
        features = torch.matmul(self.filters, power).clamp_min(1e-8).log()
        mean = features.mean(dim=(-2, -1), keepdim=True)
        variance = features.var(dim=(-2, -1), unbiased=False, keepdim=True)
        return ((features - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.first = nn.Conv2d(channels, hidden, 1)
        self.second = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean(dim=(-2, -1), keepdim=True)
        gate = self.second(F.silu(self.first(gate))).sigmoid()
        return x * gate


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = _SE(outgoing)
        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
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
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, padding=2, bias=False),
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
            _Residual(96, 128, (2, 1)),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(192, classes),
        )

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x.float()
        mean = x.mean(dim=(-2, -1))
        std = x.var(dim=(-2, -1), unbiased=False).add(1e-5).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x):
        batch, _, frequencies, frames = x.shape
        device = x.device

        transform = torch.zeros(batch, 2, 3, device=device)
        time_scale = torch.empty(batch, device=device).uniform_(0.87, 1.15)
        frequency_scale = torch.empty(batch, device=device).uniform_(0.94, 1.06)
        transform[:, 0, 0] = time_scale
        transform[:, 1, 1] = frequency_scale
        transform[:, 0, 2] = torch.empty(batch, device=device).uniform_(-0.16, 0.16)
        transform[:, 1, 2] = frequency_scale - 1.0

        grid = F.affine_grid(transform, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

        time_positions = torch.arange(frames, device=device)[None, None, :]
        frequency_positions = torch.arange(frequencies, device=device)[None, :, None]

        for _ in range(2):
            width = torch.randint(0, 11, (batch, 1, 1), device=device)
            start = (
                torch.rand(batch, 1, 1, device=device) * (frames - width + 1)
            ).floor()
            time_mask = (time_positions >= start) & (
                time_positions < start + width
            )

            width = torch.randint(0, 7, (batch, 1, 1), device=device)
            start = (
                torch.rand(batch, 1, 1, device=device) * (frequencies - width + 1)
            ).floor()
            frequency_mask = (frequency_positions >= start) & (
                frequency_positions < start + width
            )
            x.masked_fill_((time_mask | frequency_mask).unsqueeze(1), 0.0)

        noise_scale = torch.rand(batch, 1, 1, 1, device=device) * 0.035
        return x + torch.randn_like(x) * noise_scale

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.use_cuda = self.device.type == "cuda"
        if self.use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.90, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        labels_np = np.asarray(y_train, dtype=np.int64)
        if len(X_train) != len(labels_np) or len(labels_np) == 0:
            raise ValueError("Training waveforms and labels must have equal nonzero length.")
        if np.ndim(X_train) != 2 or X_train.shape[1] != 16000:
            raise ValueError("Expected waveforms with shape (N, 16000).")
        if labels_np.ndim != 1 or labels_np.min() < 0 or labels_np.max() > 34:
            raise ValueError("Expected one-dimensional labels in 0..34.")

        self.frontend = _LogMel().to(self.device).eval()
        count = len(labels_np)
        labels = torch.as_tensor(labels_np, device=self.device)
        features = torch.empty(
            (count, 1, 64, 101), dtype=torch.float16, device=self.device
        )

        with torch.no_grad():
            for start in range(0, count, 384):
                end = min(start + 384, count)
                waveform = torch.as_tensor(
                    np.asarray(X_train[start:end]),
                    device=self.device,
                    dtype=torch.float32,
                )
                features[start:end].copy_(self.frontend(waveform))

        model = _Network(35).to(self.device)
        averaged = _Network(35).to(self.device)
        if self.use_cuda:
            model = model.to(memory_format=torch.channels_last)
            averaged = averaged.to(memory_format=torch.channels_last)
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
                {"params": decay_parameters, "weight_decay": 0.012},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.002,
            betas=(0.9, 0.98),
            foreach=True,
        )

        frequencies = torch.bincount(labels, minlength=35).float()
        class_weights = frequencies.clamp_min(1).rsqrt()
        class_weights /= class_weights.mean()

        parameters = list(model.parameters())
        averaged_parameters = list(averaged.parameters())
        source_buffers = [
            buffer for buffer in model.buffers() if buffer.is_floating_point()
        ]
        averaged_buffers = [
            buffer for buffer in averaged.buffers() if buffer.is_floating_point()
        ]

        batch_size = 256 if self.use_cuda else 64
        maximum_epochs = 120
        training_deadline = started + 4040.0
        training_started = time.monotonic()
        available_training_time = max(1.0, training_deadline - training_started)
        batches_per_epoch = math.ceil(count / batch_size)
        total_steps = maximum_epochs * batches_per_epoch
        warmup_steps = 3 * batches_per_epoch
        step = 0
        stopped = False
        step_seconds = 1.0
        model.train()

        for epoch in range(maximum_epochs):
            permutation = torch.randperm(count, device=self.device)
            for indices in permutation.split(batch_size):
                step_started = time.monotonic()
                if step_started + max(3.0, 2.0 * step_seconds) >= training_deadline:
                    stopped = True
                    break

                elapsed_fraction = (
                    step_started - training_started
                ) / available_training_time
                progress = min(1.0, max(step / total_steps, elapsed_fraction))
                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                learning_rate = (
                    0.000015
                    + 0.5 * (0.002 - 0.000015) * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                batch = self._augment(features[indices].float())
                target = labels[indices]

                mixing = rng.random() < 0.5
                if mixing:
                    coefficient = float(rng.beta(0.25, 0.25))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    partner = torch.randperm(len(indices), device=self.device)
                    batch = batch * coefficient + batch[partner] * (1.0 - coefficient)

                if self.use_cuda:
                    batch = batch.contiguous(memory_format=torch.channels_last)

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
                        label_smoothing=0.04,
                    )
                    if mixing:
                        partner_loss = F.cross_entropy(
                            logits,
                            target[partner],
                            weight=class_weights,
                            label_smoothing=0.04,
                        )
                        loss = coefficient * loss + (1.0 - coefficient) * partner_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    parameters, 5.0, error_if_nonfinite=True, foreach=True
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
            raise RuntimeError("The training time budget expired before the first update.")

        self.model = averaged.eval()

        # Refresh normalization statistics using the final averaged weights.
        normalization_layers = [
            module
            for module in self.model.modules()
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
        calibration_indices = torch.randperm(count, device=self.device)
        with torch.no_grad():
            for indices in calibration_indices[: min(count, 8192)].split(batch_size):
                if time.monotonic() >= started + 4150.0:
                    break
                batch = features[indices].float()
                if self.use_cuda:
                    batch = batch.contiguous(memory_format=torch.channels_last)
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
            for layer, statistics in zip(normalization_layers, saved_statistics):
                mean, variance, tracked, momentum = statistics
                if calibration_batches < 8:
                    layer.running_mean.copy_(mean)
                    layer.running_var.copy_(variance)
                    layer.num_batches_tracked.copy_(tracked)
                layer.momentum = momentum

        self.model.eval()
        del features, model, optimizer, parameters, averaged_parameters
        del source_buffers, averaged_buffers

        # Warm the exact singleton inference path used by every prediction.
        with torch.inference_mode():
            waveform = torch.zeros(1, 16000, device=self.device)
            self.model(self.frontend(waveform))
        if self.use_cuda:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        if np.ndim(X) != 2 or X.shape[1] != 16000:
            raise ValueError("Expected waveforms with shape (N, 16000).")

        predictions = np.empty(len(X), dtype=np.int64)
        # Fixed singleton execution makes outputs independent of batch composition.
        for index in range(len(X)):
            waveform = torch.as_tensor(
                np.asarray(X[index:index + 1]),
                device=self.device,
                dtype=torch.float32,
            )
            features = self.frontend(waveform)
            logits = self.model(features)
            predictions[index] = int(logits.argmax(dim=1).item())
        return predictions
