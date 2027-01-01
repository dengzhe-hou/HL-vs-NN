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
            nn.Conv2d(2, 32, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(32, 32),
            _ResidualBlock(32, 32),
            _ResidualBlock(32, 48, (2, 1)),
            _ResidualBlock(48, 48),
            _ResidualBlock(48, 80, (2, 2)),
            _ResidualBlock(80, 80),
            _ResidualBlock(80, 128, (2, 1)),
            _ResidualBlock(128, 128),
        )
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(2048, classes)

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
        x = self.blocks(self.stem(x)).float()
        mean = x.mean(dim=3)
        deviation = (x.var(dim=3, unbiased=False) + 1e-5).sqrt()
        middle = x.shape[3] // 2
        early = x[:, :, :, :middle].mean(dim=3)
        late = x[:, :, :, middle:].mean(dim=3)
        pooled = torch.cat((mean, deviation, early, late), dim=1).flatten(1)
        return self.head(self.dropout(pooled))

    def fuse(self):
        self.eval()
        self.stem[0] = torch.nn.utils.fuse_conv_bn_eval(
            self.stem[0], self.stem[1]
        )
        self.stem[1] = nn.Identity()
        for block in self.blocks:
            block.conv1 = torch.nn.utils.fuse_conv_bn_eval(
                block.conv1, block.bn1
            )
            block.bn1 = nn.Identity()
            block.conv2 = torch.nn.utils.fuse_conv_bn_eval(
                block.conv2, block.bn2
            )
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut[0] = torch.nn.utils.fuse_conv_bn_eval(
                    block.shortcut[0], block.shortcut[1]
                )
                block.shortcut[1] = nn.Identity()


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        self.window = torch.hann_window(400, device=self.device)
        mel_low = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
        mel_high = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
        mel_edges = torch.linspace(mel_low, mel_high, 66, device=self.device)
        edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
        frequencies = torch.arange(257, device=self.device) * 31.25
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
        return torch.matmul(self.filters, power).clamp_min_(1e-10).log_()

    def _normalize(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        variance = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + 1e-5)

    def _input_channels(self, x):
        centered = x - x.mean(dim=3, keepdim=True)
        return torch.cat((x, centered), dim=1).contiguous(
            memory_format=torch.channels_last
        )

    @torch.no_grad()
    def _augment(self, features, strength):
        x = features.float().unsqueeze(1)
        batch, _, frequencies, frames = x.shape

        theta = torch.zeros(batch, 2, 3, device=self.device)
        theta[:, 0, 0] = torch.empty(batch, device=self.device).uniform_(
            1.0 - 0.17 * strength, 1.0 + 0.17 * strength
        )
        theta[:, 1, 1] = torch.empty(batch, device=self.device).uniform_(
            1.0 - 0.075 * strength, 1.0 + 0.075 * strength
        )
        theta[:, 0, 2] = torch.empty(batch, device=self.device).uniform_(
            -0.22 * strength, 0.22 * strength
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
        x += torch.randn(
            batch, 1, frequencies, 1, device=self.device
        ) * (0.045 * strength)
        x = self._input_channels(x)

        for _ in range(2):
            widths = torch.randint(
                0,
                max(2, int(8 * strength) + 1),
                (batch, 1, 1, 1),
                device=self.device,
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (frequencies - widths + 1)
            ).floor()
            x.masked_fill_(
                (self.frequency_positions >= starts)
                & (self.frequency_positions < starts + widths),
                0.0,
            )

            widths = torch.randint(
                0,
                max(2, int(12 * strength) + 1),
                (batch, 1, 1, 1),
                device=self.device,
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (frames - widths + 1)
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
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            allocation_limit = min(36 * 1024**3, total_memory - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                allocation_limit / total_memory, device=self.device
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
            count, 64, 101, device=self.device, dtype=torch.float16
        )
        with torch.inference_mode():
            for start in range(0, count, 512):
                stop = min(count, start + 512)
                pcm = torch.as_tensor(np.asarray(X_train[start:stop]))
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
        ema_buffers = list(ema.buffers())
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

        frequencies = torch.bincount(
            y, minlength=classes
        ).float().clamp_min_(1)
        class_weights = (frequencies.mean() / frequencies).sqrt()
        class_weights /= class_weights.mean()

        batch_size = 256 if use_cuda else 64
        steps_per_epoch = (count + batch_size - 1) // batch_size
        maximum_epochs = 200
        planned_epochs = 120
        training_deadline = started + 4040.0
        calibration_deadline = started + 4150.0
        epoch_durations = []
        global_step = 0
        stopped = False

        for epoch in range(maximum_epochs):
            if epoch >= planned_epochs:
                break
            epoch_started = time.perf_counter()
            model.train()
            order = torch.randperm(count, device=self.device)
            progress = epoch / max(1, planned_epochs - 1)
            strength = 1.0 - 0.35 * max(0.0, (progress - 0.8) / 0.2)

            for batch_number, indices in enumerate(order.split(batch_size)):
                if time.perf_counter() >= training_deadline:
                    stopped = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                warmup = min(1.0, (fractional_epoch + 0.1) / 3.0)
                cosine_progress = min(
                    1.0,
                    max(
                        0.0,
                        (fractional_epoch - 3.0)
                        / max(1.0, planned_epochs - 3.0),
                    ),
                )
                lr = warmup * (
                    0.00002
                    + 0.00298
                    * 0.5
                    * (1.0 + math.cos(math.pi * cosine_progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(features[indices], strength)
                target = y[indices]
                mix = progress < 0.92 and self.rng.random() < 0.55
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
                    loss = F.cross_entropy(
                        logits,
                        target,
                        weight=class_weights,
                        label_smoothing=0.025,
                    )
                    if mix:
                        second_loss = F.cross_entropy(
                            logits,
                            target[permutation],
                            weight=class_weights,
                            label_smoothing=0.025,
                        )
                        loss = (
                            coefficient * loss
                            + (1.0 - coefficient) * second_loss
                        )

                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0:
                    decay = min(
                        0.99, (1.0 + global_step) / (20.0 + global_step)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        for destination, source in zip(
                            ema_buffers, source_buffers
                        ):
                            destination.copy_(source)

                if use_cuda and global_step % 32 == 0:
                    torch.cuda.synchronize()

            if use_cuda:
                torch.cuda.synchronize()
            if global_step and not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss")
            if stopped:
                break

            epoch_durations.append(time.perf_counter() - epoch_started)
            if epoch in (1, 3):
                seconds_per_epoch = float(np.mean(epoch_durations[-2:]))
                remaining = max(
                    0.0, training_deadline - time.perf_counter()
                )
                available_epochs = int(
                    0.96 * remaining / max(seconds_per_epoch, 1e-6)
                )
                planned_epochs = min(
                    maximum_epochs,
                    max(epoch + 2, epoch + 1 + available_epochs),
                )

        if global_step < 4:
            ema.load_state_dict(model.state_dict())

        optimizer.zero_grad(set_to_none=True)
        del optimizer, model, parameters, ema_parameters
        del source_buffers, ema_buffers, decay_parameters, other_parameters

        self.model = ema
        self.model.eval()

        if time.perf_counter() < calibration_deadline - 15.0:
            batch_norms = [
                module
                for module in self.model.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            with torch.inference_mode():
                calibration_order = torch.randperm(
                    count, device=self.device
                )[:min(count, 16384)]
                for batch_number, indices in enumerate(
                    calibration_order.split(batch_size)
                ):
                    if time.perf_counter() >= calibration_deadline:
                        break
                    z = self._normalize(
                        features[indices].float().unsqueeze(1)
                    )
                    x = self._input_channels(z)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.model(x)
                    if use_cuda and batch_number % 8 == 7:
                        torch.cuda.synchronize()

            self.model.eval()

        del features, y
        self.model.fuse()
        self.model.to(memory_format=torch.channels_last)

        if use_cuda:
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()

        with torch.inference_mode():
            dummy = torch.zeros(
                1, 16000, dtype=torch.int16, device=self.device
            )
            z = self._normalize(self._frontend(dummy).unsqueeze(1))
            x = self._input_channels(z)
            for _ in range(3):
                self.model(x)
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

        predictions = torch.empty(
            count, dtype=torch.long, device=self.device
        )
        self.model.eval()

        # A fixed singleton execution path makes inference independent of
        # batch composition, ordering, and the number of requested samples.
        for index in range(count):
            pcm = torch.as_tensor(np.asarray(X[index:index + 1]))
            z = self._frontend(pcm).unsqueeze(1)
            x = self._input_channels(self._normalize(z))
            predictions[index] = self.model(x).argmax(dim=1)[0]

        return predictions.cpu().numpy()
