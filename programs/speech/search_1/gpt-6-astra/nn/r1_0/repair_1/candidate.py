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
        edges = 700.0 * (
            torch.exp(torch.linspace(math.log1p(20.0 / 700.0),
                                     math.log1p(7600.0 / 700.0), 66)) - 1.0
        )
        hz = torch.arange(257, dtype=torch.float32) * (16000.0 / 512.0)
        rising = (hz[None, :] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        falling = (edges[2:, None] - hz[None, :]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        filters = torch.minimum(rising, falling).clamp_min(0.0)
        filters /= filters.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters)

    def forward(self, wave):
        wave = wave.float() / 32768.0
        wave = torch.cat(
            (wave[:, :1], wave[:, 1:] - 0.97 * wave[:, :-1]), dim=1
        )
        spectrum = torch.stft(
            wave,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(self.filters, power).clamp_min(1e-8).log()
        mel = torch.maximum(mel, mel.amax(dim=(1, 2), keepdim=True) - 14.0)
        mean = mel.mean(dim=(1, 2), keepdim=True)
        variance = (mel - mean).square().mean(dim=(1, 2), keepdim=True)
        return ((mel - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean(dim=(2, 3), keepdim=True)
        gate = self.expand(F.silu(self.reduce(gate))).sigmoid()
        return x * gate


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = _SE(outgoing)
        self.skip = (
            nn.Identity()
            if incoming == outgoing and stride == 1
            else nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )
        )

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.bn1(self.conv1(x)))
        x = self.se(self.bn2(self.conv2(x)))
        return F.silu(x + residual)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _Residual(24, 24),
            _Residual(24, 32, 2),
            _Residual(32, 32),
            _Residual(32, 48, 2),
            _Residual(48, 48),
            _Residual(48, 80, 2),
            _Residual(80, 80),
        )
        self.head = nn.Sequential(
            nn.Linear(160, 128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        x = self.blocks(self.stem(x))
        mean = x.mean(dim=(2, 3))
        std = (x.square().mean(dim=(2, 3)) - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x):
        n, _, height, width = x.shape
        device = x.device

        affine = torch.zeros(n, 2, 3, device=device)
        affine[:, 0, 0] = torch.empty(n, device=device).uniform_(0.85, 1.18)
        affine[:, 1, 1] = torch.empty(n, device=device).uniform_(0.92, 1.08)
        affine[:, 0, 2] = torch.empty(n, device=device).uniform_(-0.18, 0.18)
        affine[:, 1, 2] = torch.empty(n, device=device).uniform_(-0.035, 0.035)
        grid = F.affine_grid(affine, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

        x = x * torch.empty(n, 1, 1, 1, device=device).uniform_(0.90, 1.10)
        x = x + torch.randn_like(x) * torch.empty(
            n, 1, 1, 1, device=device
        ).uniform_(0.0, 0.035)

        freq_mask = torch.zeros(n, height, dtype=torch.bool, device=device)
        time_mask = torch.zeros(n, width, dtype=torch.bool, device=device)
        for _ in range(2):
            fw = torch.randint(0, 9, (n, 1), device=device)
            fs = (torch.rand(n, 1, device=device) * (height - fw + 1)).long()
            tw = torch.randint(0, 13, (n, 1), device=device)
            ts = (torch.rand(n, 1, device=device) * (width - tw + 1)).long()
            freq_mask |= (self.freq_positions >= fs) & (
                self.freq_positions < fs + fw
            )
            time_mask |= (self.time_positions >= ts) & (
                self.time_positions < ts + tw
            )
        mask = freq_mask[:, None, :, None] | time_mask[:, None, None, :]
        return x.masked_fill(mask, 0.0)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.use_amp = self.device.type == "cuda"

        if self.use_amp:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            memory_limit = min(
                36 * 1024**3, total_memory - 4 * 1024**3
            )
            if memory_limit <= 0:
                raise RuntimeError("Insufficient GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                memory_limit / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        count = len(X_train)
        if count == 0:
            raise ValueError("Training data must not be empty.")
        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        classes = 35
        self.frontend = _Frontend().to(self.device).eval()

        features = torch.empty(
            count, 1, 64, 101,
            dtype=torch.float16 if self.use_amp else torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            for start in range(0, count, 256):
                stop = min(start + 256, count)
                wave = torch.as_tensor(
                    np.asarray(X_train[start:stop]), device=self.device
                )
                features[start:stop].copy_(self.frontend(wave))

        self.freq_positions = torch.arange(64, device=self.device)[None, :]
        self.time_positions = torch.arange(101, device=self.device)[None, :]
        model = _Network(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _Network(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.003,
            betas=(0.9, 0.98),
            weight_decay=0.008,
            fused=self.use_amp,
        )
        train_parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        model_buffers = dict(model.named_buffers())
        ema_buffers = dict(ema.named_buffers())
        float_names = [
            name for name, value in model_buffers.items()
            if value.is_floating_point()
        ]
        model_float_buffers = [model_buffers[name] for name in float_names]
        ema_float_buffers = [ema_buffers[name] for name in float_names]

        frequencies = torch.bincount(labels, minlength=classes).float()
        class_weights = frequencies.clamp_min(1.0).rsqrt()
        present = frequencies > 0
        class_weights /= class_weights[present].mean()
        class_weights = class_weights.clamp(0.65, 1.6)

        batch_size = 128 if self.use_amp else 32
        steps_per_epoch = (count + batch_size - 1) // batch_size
        planned_epochs = 120
        training_deadline = started + 4090.0
        durations = []
        global_step = 0
        exhausted = False

        for epoch in range(planned_epochs):
            if epoch >= planned_epochs or time.monotonic() >= training_deadline:
                break
            epoch_started = time.monotonic()
            model.train()
            permutation = torch.randperm(count, device=self.device)

            for batch_number, indices in enumerate(permutation.split(batch_size)):
                if batch_number % 8 == 0 and time.monotonic() >= training_deadline:
                    exhausted = True
                    break

                progress = (epoch + batch_number / steps_per_epoch) / max(
                    1, planned_epochs
                )
                warmup = min(
                    1.0, (global_step + 1) / max(1, 3 * steps_per_epoch)
                )
                learning_rate = (
                    0.000025
                    + 0.002975 * 0.5 * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                inputs = self._augment(features[indices].float())
                target = F.one_hot(labels[indices], classes).float()
                target = target * 0.96 + 0.04 / classes

                if batch_number % 5 < 3:
                    other = torch.randperm(len(indices), device=self.device)
                    beta = torch.distributions.Beta(0.25, 0.25)
                    lam = beta.sample((len(indices),)).to(self.device)
                    lam = torch.maximum(lam, 1.0 - lam)
                    inputs = (
                        inputs * lam[:, None, None, None]
                        + inputs[other] * (1.0 - lam[:, None, None, None])
                    )
                    target = (
                        target * lam[:, None]
                        + target[other] * (1.0 - lam[:, None])
                    )

                inputs = inputs.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_amp,
                ):
                    logits = model(inputs)
                    weighted_target = target * class_weights[None, :]
                    loss = -(
                        weighted_target * F.log_softmax(logits.float(), dim=1)
                    ).sum(dim=1).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_parameters, 5.0, foreach=True)
                optimizer.step()
                global_step += 1

                decay = min(0.998, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        ema_parameters, train_parameters, 1.0 - decay
                    )
                    torch._foreach_lerp_(
                        ema_float_buffers, model_float_buffers, 1.0 - decay
                    )

            if self.use_amp:
                torch.cuda.synchronize()
            durations.append(time.monotonic() - epoch_started)
            if exhausted:
                break
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss.")

            if epoch >= 1:
                recent_duration = sum(durations[-3:]) / len(durations[-3:])
                remaining = max(0.0, training_deadline - time.monotonic())
                affordable = int(remaining / max(0.001, recent_duration * 1.05))
                planned_epochs = min(
                    planned_epochs, epoch + 1 + max(0, affordable)
                )

        self.model = ema
        del optimizer, model, train_parameters, ema_parameters
        del model_buffers, ema_buffers, model_float_buffers, ema_float_buffers

        batch_norms = [
            module for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        remaining_time = started + 4170.0 - time.monotonic()
        if global_step > 0 and remaining_time > 15.0:
            self.model.eval()
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_indices = torch.randperm(count, device=self.device)[
                :min(count, 8192)
            ]
            with torch.inference_mode():
                for indices in calibration_indices.split(batch_size):
                    inputs = features[indices].float().contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.use_amp,
                    ):
                        self.model(inputs)
                    if self.use_amp:
                        torch.cuda.synchronize()
                    if time.monotonic() > started + 4170.0:
                        break

        self.model.eval()
        del features, labels
        if self.use_amp:
            torch.cuda.empty_cache()

        with torch.inference_mode():
            dummy = torch.zeros(1, 16000, dtype=torch.int16, device=self.device)
            encoded = self.frontend(dummy).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.use_amp,
            ):
                self.model(encoded)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        result = np.empty(len(X), dtype=np.int64)
        self.model.eval()
        for i in range(len(X)):
            wave = torch.as_tensor(
                np.asarray(X[i:i + 1]), device=self.device
            )
            inputs = self.frontend(wave).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.use_amp,
            ):
                logits = self.model(inputs)
            result[i] = int(logits.argmax(dim=1).item())
        return result
