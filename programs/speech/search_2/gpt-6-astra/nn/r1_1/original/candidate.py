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
        if in_channels != out_channels or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.bn2(self.conv2(z))
        gate = z.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid(self.se2(F.silu(self.se1(gate))))
        return F.silu(residual + z * gate)


class _SpeechNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=(2, 1), padding=2, bias=False),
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
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(1024, classes)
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

    def forward(self, x):
        x = self.blocks(self.stem(x))
        mean = x.mean(dim=3)
        deviation = (x.float().var(dim=3, unbiased=False) + 1e-5).sqrt()
        x = torch.cat((mean.float(), deviation), dim=1).flatten(1)
        return self.head(self.dropout(x))


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        self.window = torch.hann_window(400, device=self.device)
        mel_low = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
        mel_high = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
        mel_edges = torch.linspace(
            mel_low, mel_high, 66, device=self.device
        )
        edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
        frequencies = torch.arange(257, device=self.device) * (16000.0 / 512)
        left = (
            (frequencies[None, :] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        right = (
            (edges[2:, None] - frequencies[None, :])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        self.filters = torch.minimum(left, right).clamp_min(0.0)
        self.filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]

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
        mel = torch.matmul(self.filters, power).clamp_min_(1e-10).log_()
        return mel

    def _normalize(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        variance = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + 1e-5)

    @torch.no_grad()
    def _augment(self, features, strength):
        x = features.float().unsqueeze(1)
        batch, _, frequencies, frames = x.shape

        theta = torch.zeros(batch, 2, 3, device=self.device)
        theta[:, 0, 0] = torch.empty(batch, device=self.device).uniform_(
            1.0 - 0.15 * strength, 1.0 + 0.15 * strength
        )
        theta[:, 1, 1] = torch.empty(batch, device=self.device).uniform_(
            1.0 - 0.075 * strength, 1.0 + 0.075 * strength
        )
        theta[:, 0, 2] = torch.empty(batch, device=self.device).uniform_(
            -0.20 * strength, 0.20 * strength
        )
        theta[:, 1, 2] = torch.empty(batch, device=self.device).uniform_(
            -0.035 * strength, 0.035 * strength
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
        x += torch.randn(batch, 1, frequencies, 1, device=self.device) * (
            0.035 * strength
        )

        frequency_positions = torch.arange(
            frequencies, device=self.device
        ).view(1, 1, frequencies, 1)
        time_positions = torch.arange(frames, device=self.device).view(
            1, 1, 1, frames
        )

        for _ in range(2):
            widths = torch.randint(
                0, max(2, int(9 * strength) + 1),
                (batch, 1, 1, 1), device=self.device
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (frequencies - widths + 1)
            ).floor()
            x.masked_fill_(
                (frequency_positions >= starts)
                & (frequency_positions < starts + widths),
                0.0,
            )

            widths = torch.randint(
                0, max(2, int(13 * strength) + 1),
                (batch, 1, 1, 1), device=self.device
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (frames - widths + 1)
            ).floor()
            x.masked_fill_(
                (time_positions >= starts)
                & (time_positions < starts + widths),
                0.0,
            )

        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allocation_limit = min(36 * 1024**3, total_memory - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                allocation_limit / total_memory, device=0
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_frontend()
        labels = np.asarray(y_train, dtype=np.int64)
        count = len(labels)
        classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        features = torch.empty(
            (count, 64, 101), device=self.device, dtype=torch.float16
        )

        with torch.inference_mode():
            for start in range(0, count, 512):
                stop = min(count, start + 512)
                pcm = torch.as_tensor(np.asarray(X_train[start:stop]))
                features[start:stop].copy_(self._frontend(pcm))

        model = _SpeechNet(classes).to(self.device)
        model = model.to(memory_format=torch.channels_last)
        ema = _SpeechNet(classes).to(self.device)
        ema = ema.to(memory_format=torch.channels_last)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        float_buffers = []
        ema_float_buffers = []
        integer_buffers = []
        ema_integer_buffers = []
        for source, destination in zip(model.buffers(), ema.buffers()):
            if source.is_floating_point():
                float_buffers.append(source)
                ema_float_buffers.append(destination)
            else:
                integer_buffers.append(source)
                ema_integer_buffers.append(destination)

        decay_parameters = [p for p in parameters if p.ndim > 1]
        other_parameters = [p for p in parameters if p.ndim <= 1]
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_parameters, "weight_decay": 0.01},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.003,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=use_cuda,
        )

        frequencies = torch.bincount(y, minlength=classes).float().clamp_min(1)
        class_weights = (frequencies.mean() / frequencies).sqrt()
        class_weights /= class_weights.mean()

        batch_size = 256 if use_cuda else 64
        steps_per_epoch = (count + batch_size - 1) // batch_size
        maximum_epochs = 160
        planned_epochs = 100
        training_deadline = started + 4070.0
        epoch_durations = []
        global_step = 0
        completed_epochs = 0
        stop_training = False

        for epoch in range(maximum_epochs):
            if epoch >= planned_epochs:
                break
            epoch_started = time.perf_counter()
            model.train()
            order = torch.randperm(count, device=self.device)
            progress = epoch / max(1, planned_epochs - 1)
            strength = 1.0 if progress < 0.85 else 0.8

            for batch_number, indices in enumerate(order.split(batch_size)):
                if time.perf_counter() >= training_deadline:
                    stop_training = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                warmup = min(1.0, (fractional_epoch + 0.1) / 3.0)
                cosine_progress = max(
                    0.0,
                    min(
                        1.0,
                        (fractional_epoch - 3.0)
                        / max(1.0, planned_epochs - 3.0),
                    ),
                )
                learning_rate = warmup * (
                    0.000025
                    + 0.002975 * 0.5
                    * (1.0 + math.cos(math.pi * cosine_progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(features[indices], strength)
                target = y[indices]
                mix = self.rng.random() < 0.65 and progress < 0.95
                if mix:
                    coefficient = float(self.rng.beta(0.2, 0.2))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    permutation = torch.randperm(len(indices), device=self.device)
                    x = (
                        coefficient * x
                        + (1.0 - coefficient) * x[permutation]
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.float(),
                        target,
                        weight=class_weights,
                        label_smoothing=0.04,
                    )
                    if mix:
                        second_loss = F.cross_entropy(
                            logits.float(),
                            target[permutation],
                            weight=class_weights,
                            label_smoothing=0.04,
                        )
                        loss = coefficient * loss + (1.0 - coefficient) * second_loss

                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0:
                    decay = min(0.99, (1.0 + global_step) / (20.0 + global_step))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            ema_float_buffers, float_buffers, 1.0 - decay
                        )
                        for destination, source in zip(
                            ema_integer_buffers, integer_buffers
                        ):
                            destination.copy_(source)

            if use_cuda:
                torch.cuda.synchronize()
            if stop_training:
                break
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss")

            completed_epochs += 1
            epoch_durations.append(time.perf_counter() - epoch_started)

            if epoch in (1, 3):
                seconds_per_epoch = float(np.mean(epoch_durations[-2:]))
                remaining = max(0.0, training_deadline - time.perf_counter())
                available_epochs = int(0.96 * remaining / seconds_per_epoch)
                planned_epochs = min(
                    maximum_epochs,
                    max(completed_epochs + 1, completed_epochs + available_epochs),
                )

        if global_step < 4:
            ema.load_state_dict(model.state_dict())

        del optimizer, model, parameters, decay_parameters, other_parameters
        del float_buffers, integer_buffers, ema_parameters
        del ema_float_buffers, ema_integer_buffers

        self.model = ema
        self.model.eval()

        calibration_deadline = started + 4170.0
        if time.perf_counter() < calibration_deadline - 4.0:
            batch_norms = [
                module
                for module in self.model.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            for module in batch_norms:
                module.train()
                module.momentum = 0.1
            with torch.inference_mode():
                calibration_order = torch.randperm(count, device=self.device)
                for indices in calibration_order[:8192].split(batch_size):
                    if time.perf_counter() >= calibration_deadline:
                        break
                    x = self._normalize(features[indices].float().unsqueeze(1))
                    x = x.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.model(x)
            self.model.eval()

        del features, y
        if use_cuda:
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()

        with torch.inference_mode():
            dummy = torch.zeros(1, 16000, dtype=torch.int16, device=self.device)
            z = self._normalize(self._frontend(dummy).unsqueeze(1))
            z = z.contiguous(memory_format=torch.channels_last)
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

        predictions = torch.empty(count, dtype=torch.long, device=self.device)
        self.model.eval()
        for index in range(count):
            pcm = torch.as_tensor(np.asarray(X[index:index + 1]))
            features = self._frontend(pcm).unsqueeze(1)
            features = self._normalize(features)
            features = features.contiguous(memory_format=torch.channels_last)
            predictions[index] = self.model(features).argmax(dim=1)[0]
        return predictions.cpu().numpy()
