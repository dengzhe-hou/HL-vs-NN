import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Frontend(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400, device=device))
        edges = 700.0 * (
            torch.linspace(
                math.log1p(20.0 / 700.0),
                math.log1p(7600.0 / 700.0),
                82,
                device=device,
            ).exp() - 1.0
        )
        frequencies = torch.arange(257, device=device) * 31.25
        rising = (
            (frequencies[None, :] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        falling = (
            (edges[2:, None] - frequencies[None, :])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        filters = torch.minimum(rising, falling).clamp_min(0.0)
        self.register_buffer("filters", filters)

    def forward(self, x):
        x = x.float() / 32768.0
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
        features = torch.matmul(self.filters, power).clamp_min_(1e-8).log_()
        peak = features.amax(dim=(1, 2), keepdim=True)
        features = torch.maximum(features, peak - 18.420680744)
        mean = features.mean(dim=(1, 2), keepdim=True)
        variance = (features - mean).square().mean(dim=(1, 2), keepdim=True)
        return ((features - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 4)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean(dim=(2, 3), keepdim=True)
        gate = self.expand(F.silu(self.reduce(gate))).sigmoid()
        return x * gate


class _Residual(nn.Module):
    def __init__(self, inputs, outputs, stride, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.se = _SE(outputs)
        self.drop = drop
        if inputs != outputs or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.se(self.bn2(self.conv2(z)))
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = (
                torch.rand((z.shape[0], 1, 1, 1), device=z.device) < keep
            ).to(z.dtype)
            z = z * mask / keep
        return F.silu(residual + z)


class _Network(nn.Module):
    def __init__(self, classes=35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        blocks = []
        previous = 24
        index = 0
        for stage, channels in enumerate((24, 48, 80, 128)):
            for block in range(2):
                stride = (2, 2) if stage > 0 and block == 0 else (1, 1)
                blocks.append(
                    _Residual(previous, channels, stride, 0.08 * index / 7.0)
                )
                previous = channels
                index += 1
        self.blocks = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(0.15)
        self.classifier = nn.Linear(256, classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        average = x.mean(dim=(2, 3))
        maximum = x.amax(dim=(2, 3))
        return self.classifier(self.dropout(torch.cat((average, maximum), dim=1)))


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, z):
        n, _, height, width = z.shape
        device = z.device
        theta = torch.zeros((n, 2, 3), device=device)
        theta[:, 0, 0] = torch.empty(n, device=device).uniform_(0.85, 1.18)
        theta[:, 1, 1] = torch.empty(n, device=device).uniform_(0.95, 1.05)
        theta[:, 0, 2] = torch.empty(n, device=device).uniform_(-0.16, 0.16)
        theta[:, 1, 2] = torch.empty(n, device=device).uniform_(-0.035, 0.035)
        grid = F.affine_grid(theta, z.shape, align_corners=False)
        z = F.grid_sample(
            z, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

        frequency_mask = torch.zeros((n, height), device=device, dtype=torch.bool)
        time_mask = torch.zeros((n, width), device=device, dtype=torch.bool)
        for _ in range(2):
            fw = torch.randint(0, 9, (n, 1), device=device)
            fs = (torch.rand(n, 1, device=device) * (height - fw + 1)).floor()
            tw = torch.randint(0, 13, (n, 1), device=device)
            ts = (torch.rand(n, 1, device=device) * (width - tw + 1)).floor()
            frequency_mask |= (
                (self._frequency_positions >= fs)
                & (self._frequency_positions < fs + fw)
            )
            time_mask |= (
                (self._time_positions >= ts)
                & (self._time_positions < ts + tw)
            )
        mask = (
            frequency_mask[:, None, :, None]
            | time_mask[:, None, None, :]
        )
        z.masked_fill_(mask, 0.0)
        return z.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.frontend = _Frontend(self.device).eval()
        count = len(y_train)
        if count == 0:
            raise ValueError("The training set must not be empty.")

        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        feature_dtype = torch.float16 if cuda else torch.float32
        features = torch.empty(
            (count, 1, 80, 101), device=self.device, dtype=feature_dtype
        )
        with torch.inference_mode():
            for start in range(0, count, 256):
                stop = min(start + 256, count)
                waveform = torch.as_tensor(
                    np.asarray(X_train[start:stop]), device=self.device
                )
                features[start:stop].copy_(self.frontend(waveform))
        del waveform

        self._frequency_positions = torch.arange(
            80, device=self.device
        ).unsqueeze(0)
        self._time_positions = torch.arange(
            101, device=self.device
        ).unsqueeze(0)

        model = _Network(35).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _Network(35).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())

        optimizer = torch.optim.AdamW(
            parameters,
            lr=0.003,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            fused=cuda,
        )

        batch_size = 256 if cuda else 64
        batches = (count + batch_size - 1) // batch_size
        max_epochs = 140
        maximum_steps = max_epochs * batches
        train_started = time.monotonic()
        deadline = started + 3990.0
        training_budget = max(1.0, deadline - train_started)
        warmup_steps = max(1, 3 * batches)
        step = 0
        finished = False
        model.train()

        for epoch in range(max_epochs):
            permutation = torch.randperm(count, device=self.device)
            for indices in permutation.split(batch_size):
                now = time.monotonic()
                if now >= deadline:
                    finished = True
                    break

                progress = min(
                    1.0,
                    max(
                        step / max(1, maximum_steps - 1),
                        (now - train_started) / training_budget,
                    ),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                learning_rate = (
                    0.000015
                    + 0.5 * (0.003 - 0.000015)
                    * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                optimizer.param_groups[0]["lr"] = learning_rate

                z = self._augment(features[indices].float())
                target = labels[indices]
                mixing = rng.random() < 0.5 and progress < 0.92
                if mixing:
                    coefficient = float(rng.beta(0.2, 0.2))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    partner = torch.randperm(len(indices), device=self.device)
                    z = z * coefficient + z[partner] * (1.0 - coefficient)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = model(z)
                    loss = F.cross_entropy(
                        logits, target, label_smoothing=0.04
                    )
                    if mixing:
                        other_loss = F.cross_entropy(
                            logits, target[partner], label_smoothing=0.04
                        )
                        loss = coefficient * loss + (1.0 - coefficient) * other_loss

                loss.backward()
                optimizer.step()
                step += 1

                if step % 5 == 0:
                    decay = min(0.99, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_parameters, decay)
                        torch._foreach_add_(
                            ema_parameters, parameters, alpha=1.0 - decay
                        )
                        for destination, source in zip(ema_buffers, buffers):
                            destination.copy_(source)

            if step and not bool(torch.isfinite(loss.detach()).item()):
                raise FloatingPointError("Non-finite training loss.")
            if finished:
                break

        if step < 5:
            ema.load_state_dict(model.state_dict())

        del optimizer, model, parameters, buffers, ema_parameters, ema_buffers
        if step:
            del loss, logits, z, target
        if cuda:
            torch.cuda.synchronize()

        ema.eval()
        normalization_layers = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in normalization_layers:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        calibration_order = torch.randperm(count, device=self.device)
        calibration_count = min(count, 16384)
        with torch.inference_mode():
            for start in range(0, calibration_count, batch_size):
                indices = calibration_order[
                    start:min(start + batch_size, calibration_count)
                ]
                z = features[indices].float().contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    ema(z)

        ema.eval()
        self.inference_dtype = torch.bfloat16 if cuda else torch.float32
        self.model = ema.to(dtype=self.inference_dtype)
        del features, labels, calibration_order
        if cuda:
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup = torch.zeros(
                (1, 16000), device=self.device, dtype=torch.int16
            )
            self.model(
                self.frontend(warmup).to(
                    dtype=self.inference_dtype,
                    memory_format=torch.channels_last,
                )
            )
        if cuda:
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        predictions = torch.empty(
            count, device=self.device, dtype=torch.int64
        )
        for start in range(0, count, 256):
            stop = min(start + 256, count)
            waveforms = torch.as_tensor(
                np.asarray(X[start:stop]), device=self.device
            )
            for offset in range(stop - start):
                features = self.frontend(
                    waveforms[offset:offset + 1]
                ).to(
                    dtype=self.inference_dtype,
                    memory_format=torch.channels_last,
                )
                predictions[start + offset] = self.model(features).argmax(dim=1)[0]
        return predictions.cpu().numpy()
