import math
import time
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride, drop, use_se, temporal=False):
        super().__init__()
        kernel = (1, 5) if temporal else (3, 3)
        padding = (0, 2) if temporal else (1, 1)

        self.conv1 = nn.Conv2d(
            inputs, outputs, kernel, stride=stride,
            padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(
            outputs, outputs, kernel, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm2d(outputs)
        self.se = SqueezeExcite(outputs) if use_se else nn.Identity()
        self.drop = drop

        if inputs != outputs or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))

        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (x.shape[0], 1, 1, 1), device=x.device
            ) < keep
            y = y * mask.to(y.dtype) / keep

        return F.silu(self.shortcut(x) + y)


class SpeechNet(nn.Module):
    def __init__(self, classes, mel_bins, variant, input_channels):
        super().__init__()
        self.variant = variant

        if variant == 0:
            widths = (48, 80, 128, 192)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
        elif variant == 1:
            widths = (40, 72, 128, 192)
            depths = (2, 2, 4, 2)
            strides = ((1, 1), (2, 1), (2, 2), (2, 2))
        elif variant == 2:
            widths = (48, 80, 144, 224)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
        else:
            widths = (48, 80, 128, 192)
            depths = (2, 3, 4, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))

        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, widths[0], 5,
                stride=2, padding=2, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        self.freq_bias = nn.Parameter(
            torch.zeros(1, widths[0], (mel_bins + 1) // 2, 1)
        )

        channels = widths[0]
        frequency = (mel_bins + 1) // 2
        block_index = 0
        total_blocks = sum(depths)
        stages = []

        for stage, (width, depth, stride) in enumerate(
            zip(widths, depths, strides)
        ):
            blocks = []
            for i in range(depth):
                current_stride = stride if i == 0 else (1, 1)
                blocks.append(
                    ResidualBlock(
                        channels,
                        width,
                        current_stride,
                        0.075 * block_index / (total_blocks - 1),
                        stage >= 1,
                    )
                )
                frequency = (
                    frequency + current_stride[0] - 1
                ) // current_stride[0]
                channels = width
                block_index += 1
            stages.append(nn.Sequential(*blocks))

        self.stages = nn.Sequential(*stages)
        self.temporal = variant == 1

        if self.temporal:
            self.projection = nn.Sequential(
                nn.Conv2d(
                    channels, 256, (frequency, 1), bias=False
                ),
                nn.BatchNorm2d(256),
                nn.SiLU(),
                ResidualBlock(
                    256, 256, (1, 1), 0.075, True, temporal=True
                ),
                ResidualBlock(
                    256, 256, (1, 1), 0.085, True, temporal=True
                ),
            )
        else:
            self.projection = nn.Sequential(
                nn.Conv2d(channels, 256, 1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(),
            )

        self.attentive = variant in (1, 3)
        if self.attentive:
            self.attention = nn.Sequential(
                nn.Conv2d(256, 64, 1),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )

        self.head = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(0.25),
            nn.Linear(512, classes),
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.5)
            elif isinstance(module, SqueezeExcite):
                nn.init.zeros_(module.expand.weight)
                nn.init.constant_(module.expand.bias, 1.0)

        if self.attentive:
            nn.init.zeros_(self.attention[-1].weight)
            nn.init.zeros_(self.attention[-1].bias)

    def forward(self, x):
        x = self.stem(x)
        x = x + self.freq_bias.to(x.dtype)
        x = self.stages(x)
        x = self.projection(x)

        if self.attentive:
            weights = self.attention(x).float().flatten(2).softmax(-1)
            x = x.float().flatten(2)
            mean = (x * weights).sum(-1)
            second = (x.square() * weights).sum(-1)
        else:
            x = x.float()
            mean = x.mean((2, 3))
            second = x.square().mean((2, 3))

        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class AcousticFeatures:
    def __init__(self, device, variant):
        self.device = device
        self.variant = variant

        if variant == 0:
            self.bins = 80
            self.hop = 160
            self.lengths = (400,)
            self.preemphasis = 0.97
            self.mean_removal = 0.35
            low, high = 40.0, 7800.0
        elif variant == 1:
            self.bins = 96
            self.hop = 160
            self.lengths = (480,)
            self.preemphasis = 0.95
            self.mean_removal = 0.65
            low, high = 25.0, 8000.0
        elif variant == 2:
            self.bins = 80
            self.hop = 128
            self.lengths = (400, 240)
            self.preemphasis = 0.97
            self.mean_removal = 0.2
            low, high = 40.0, 7800.0
        else:
            self.bins = 64
            self.hop = 125
            self.lengths = (448,)
            self.preemphasis = 0.96
            self.mean_removal = 0.5
            low, high = 30.0, 8000.0

        self.channels = len(self.lengths)
        self.frames = 16000 // self.hop
        self.nfft = 512
        self.windows = []

        for length in self.lengths:
            window = torch.hann_window(length, device=device)
            left = (self.nfft - length) // 2
            self.windows.append(
                F.pad(window, (left, self.nfft - length - left))
            )

        self.windows = torch.stack(self.windows)
        mel_min = math.log1p(low / 700.0)
        mel_max = math.log1p(high / 700.0)
        edges = 700.0 * (
            torch.linspace(
                mel_min, mel_max, self.bins + 2, device=device
            ).exp() - 1.0
        )
        frequencies = torch.arange(
            257, device=device, dtype=torch.float32
        ) * 31.25

        slopes = (
            frequencies[None] - edges[:-1, None]
        ) / (edges[1:] - edges[:-1])[:, None]

        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:])
        filters = filters.clamp_min(0.0)
        self.filters = (
            filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        ).t().contiguous()

        self.samples = torch.arange(
            16000, device=device, dtype=torch.float32
        )[None]
        self.centered_samples = self.samples - 7999.5
        self.ir_samples = torch.arange(
            4096, device=device, dtype=torch.float32
        )[None]
        self.freq_positions = torch.arange(
            self.bins, device=device
        )[None, None]
        self.time_positions = torch.arange(
            self.frames, device=device
        )[None, None]
        self.time_grid = torch.linspace(
            -1.0, 1.0, self.frames, device=device
        )[None, None, :]
        self.freq_grid = torch.linspace(
            -1.0, 1.0, self.bins, device=device
        )[None, :, None]

    def resample(self, x, speed, shift):
        positions = self.centered_samples * speed + 7999.5 + shift
        valid = (positions >= 0.0) & (positions <= 15999.0)
        positions = positions.clamp_(0.0, 15999.0)
        indices = positions.long().clamp_max_(15998)
        fraction = positions - indices
        a = x.gather(1, indices)
        b = x.gather(1, indices + 1)
        return (a + fraction * (b - a)) * valid

    def reverberate(self, x, strength):
        count = x.shape[0] // 3
        if count == 0:
            return x

        d = self.device
        tau = torch.empty(count, 1, device=d).uniform_(220.0, 1400.0)
        delay = torch.empty(count, 1, device=d).uniform_(25.0, 160.0)
        ir = torch.randn(count, 4096, device=d)
        ir *= torch.exp(-self.ir_samples / tau)
        ir *= self.ir_samples >= delay
        ir /= ir.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-6)
        ir *= torch.empty(
            count, 1, device=d
        ).uniform_(0.08, 0.44) * strength
        ir[:, 0] = 1.0

        size = 20480
        response = torch.fft.rfft(ir, n=size)
        signal = torch.fft.rfft(x[:count], n=size)
        wet = torch.fft.irfft(signal * response, n=size)[:, :16000]
        return torch.cat((wet, x[count:]), dim=0)

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = self.device
        speed_range = (0.15, 0.13, 0.16, 0.14)[self.variant]

        speed = 1.0 + torch.empty(
            n, 1, device=d
        ).uniform_(-speed_range, speed_range) * strength
        speed = torch.where(
            torch.rand(n, 1, device=d) < 0.16,
            torch.ones_like(speed),
            speed,
        )
        shift = torch.empty(
            n, 1, device=d
        ).uniform_(-1600.0, 1600.0) * strength
        x = self.resample(x, speed, shift)

        if strength >= 0.5:
            x = self.reverberate(x, strength)

        rms = x.square().mean(1, keepdim=True).clamp_min_(1e-9).sqrt_()
        snr = torch.empty(n, 1, device=d).uniform_(15.0, 44.0)
        noise_scale = rms * torch.exp(-snr * (math.log(10.0) / 20.0))
        noise_scale *= (
            torch.rand(n, 1, device=d) < 0.70
        ).float() * strength

        noise = torch.randn_like(x)
        count = n // 3
        if count:
            colored = F.avg_pool1d(
                noise[:count, None, :],
                kernel_size=9,
                stride=1,
                padding=4,
            ).squeeze(1)
            noise[:count] = colored * 3.0

        x = x + noise * noise_scale
        gain = torch.empty(n, 1, device=d).uniform_(-0.6, 0.6).exp_()
        return x * gain

    def log_mel(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1,
        )

        total_padding = self.nfft - self.hop
        left = total_padding // 2
        x = F.pad(x, (left, total_padding - left))
        frames = x.unfold(1, self.nfft, self.hop)
        frames = frames[:, None] * self.windows[None, :, None, :]
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters)
        peak = mel.amax((2, 3), keepdim=True).clamp_min_(1e-8)
        z = (mel + peak * 1e-8 + 1e-12).log_()
        return z.transpose(2, 3)

    def normalize(self, z):
        z = z - z.mean((2, 3), keepdim=True)
        z = z - self.mean_removal * z.mean(3, keepdim=True)
        scale = z.square().mean(
            (2, 3), keepdim=True
        ).clamp_min_(0.04).sqrt_()
        return z / scale

    def mask(self, positions, n, count, size, max_width):
        widths = torch.randint(
            0, max_width + 1, (n, count, 1), device=self.device
        )
        starts = (
            torch.rand(n, count, 1, device=self.device)
            * (size - widths + 1)
        ).floor_()
        return (
            (positions >= starts) & (positions < starts + widths)
        ).any(1)

    def spectral_warp(self, z, strength):
        n = z.shape[0]
        d = self.device
        amount = torch.empty(n, 1, 1, device=d).uniform_(-0.085, 0.085)
        amount *= (
            torch.rand(n, 1, 1, device=d) < 0.55
        ).float() * strength

        t = self.time_grid
        t = t + amount * (1.0 - t.square())

        freq_amount = torch.empty(
            n, 1, 1, device=d
        ).uniform_(-0.040, 0.040)
        freq_amount *= (
            torch.rand(n, 1, 1, device=d) < 0.45
        ).float() * strength

        f = self.freq_grid
        f = f + freq_amount * (1.0 - f.square())
        grid = torch.stack(
            (
                t.expand(n, self.bins, self.frames),
                f.expand(n, self.bins, self.frames),
            ),
            dim=-1,
        )
        return F.grid_sample(
            z,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def augment_features(self, z, strength):
        n = z.shape[0]
        d = self.device

        if self.variant in (1, 2, 3):
            z = self.spectral_warp(z, strength)

        equalizer = torch.randn(n, 1, 6, device=d)
        equalizer = F.interpolate(
            equalizer, size=self.bins, mode="linear", align_corners=True
        ).unsqueeze(-1)
        z = z + equalizer * (0.55 * strength)
        z = self.normalize(z)

        time_fraction = (0.145, 0.13, 0.14, 0.155)[self.variant]
        freq_fraction = (0.125, 0.12, 0.115, 0.14)[self.variant]
        max_time = max(1, int(self.frames * time_fraction * strength))
        max_freq = max(1, int(self.bins * freq_fraction * strength))

        time_mask = self.mask(
            self.time_positions, n, 2, self.frames, max_time
        )
        freq_mask = self.mask(
            self.freq_positions, n, 2, self.bins, max_freq
        )

        mask = time_mask[:, None, :] | freq_mask[:, :, None]
        return z.masked_fill(mask[:, None], 0.0)

    def training_features(self, x, strength):
        x = self.augment_waveform(x, strength)
        z = self.augment_features(self.log_mel(x), strength)
        return z.contiguous(memory_format=torch.channels_last)

    def evaluation_features(self, x):
        z = self.normalize(self.log_mel(x))
        return z.contiguous(memory_format=torch.channels_last)


class TrainingStep:
    def __init__(self, model, optimizer, lr_tensor, device):
        self.model = model
        self.optimizer = optimizer
        self.lr_tensor = lr_tensor
        self.device = device
        self.parameters = list(model.parameters())
        self.graph = None
        self.static_features = None
        self.static_targets = None
        self.static_loss = None

    def _step(self, features, targets):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device,
            dtype=torch.bfloat16,
            enabled=self.device == "cuda",
            cache_enabled=False,
        ):
            logits = self.model(features)

        logp = F.log_softmax(logits.float(), dim=1)
        loss = -(targets * logp).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.parameters, 5.0, foreach=True
        )
        self.optimizer.step()
        return loss.detach()

    def capture(self, features, targets):
        self.static_features = torch.empty_like(features)
        self.static_targets = torch.empty_like(targets)
        self.static_features.copy_(features)
        self.static_targets.copy_(targets)
        self.optimizer.zero_grad(set_to_none=True)

        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self.static_loss = self._step(
                self.static_features, self.static_targets
            )

    def run(self, features, targets, lr):
        if self.device == "cuda":
            self.lr_tensor.fill_(lr)
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = lr

        if self.graph is None:
            return self._step(features, targets)

        self.static_features.copy_(features)
        self.static_targets.copy_(targets)
        self.graph.replay()
        return self.static_loss


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8

    def _make_model(self, frontend, variant):
        return SpeechNet(
            self.classes,
            frontend.bins,
            variant,
            frontend.channels,
        ).to(device=self.device, memory_format=torch.channels_last)

    def _make_optimizer(self, model, peak_lr):
        decay = []
        no_decay = []

        for name, parameter in model.named_parameters():
            if parameter.ndim <= 1 or name.endswith("freq_bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        cuda = self.device == "cuda"
        lr = (
            torch.tensor(peak_lr, device=self.device)
            if cuda else peak_lr
        )

        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=cuda,
            capturable=cuda,
        )
        return optimizer, lr

    def _ema_tensors(self, model):
        return [
            tensor.detach()
            for tensor in itertools.chain(
                model.parameters(), model.buffers()
            )
            if tensor.is_floating_point()
        ]

    @torch.no_grad()
    def _calibrate(self, model, frontend, x, deadline):
        if time.perf_counter() >= deadline - 5.0:
            return

        model.eval()
        layers = [
            m for m in model.modules()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
        ]
        previous = [
            (m.running_mean.clone(), m.running_var.clone(), m.momentum)
            for m in layers
        ]

        for m in layers:
            m.train()

        batch = 256 if self.device == "cuda" else 64
        number = min(48, len(x) // batch)
        permutation = torch.randperm(
            len(x), device=self.device
        )[:number * batch]

        completed = 0
        for i in range(number):
            if i % 8 == 0:
                if self.device == "cuda":
                    torch.cuda.synchronize()
                if time.perf_counter() >= deadline - 4.0:
                    break

            for m in layers:
                m.momentum = 1.0 / (i + 1)

            idx = permutation[i * batch:(i + 1) * batch]
            wave = x.index_select(0, idx).float().mul_(1.0 / 32768.0)
            features = frontend.evaluation_features(wave)

            with torch.autocast(
                device_type=self.device,
                dtype=torch.bfloat16,
                enabled=self.device == "cuda",
            ):
                model(features)
            completed += 1

        blend = 0.75 if completed >= 16 else 0.0
        for m, (mean, variance, momentum) in zip(layers, previous):
            m.running_mean.lerp_(mean, 1.0 - blend)
            m.running_var.lerp_(variance, 1.0 - blend)
            m.momentum = momentum

        model.eval()

    def _train_one(
        self,
        x,
        y,
        variant,
        seed,
        target_epochs,
        deadline,
        initial_estimate,
        first_model,
    ):
        torch.manual_seed(seed)
        d = self.device
        cuda = d == "cuda"
        frontend = AcousticFeatures(d, variant)
        model = self._make_model(frontend, variant)
        ema = self._make_model(frontend, variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        source_tensors = self._ema_tensors(model)
        ema_tensors = self._ema_tensors(ema)
        peak_lr = (0.0028, 0.00245, 0.0026, 0.0027)[variant]
        optimizer, lr_tensor = self._make_optimizer(model, peak_lr)
        trainer = TrainingStep(model, optimizer, lr_tensor, d)

        batch_size = 256 if cuda else 64
        batch_size = min(batch_size, len(x))
        batches = len(x) // batch_size
        total_samples = batches * batch_size

        smoothing = (0.032, 0.025, 0.030, 0.022)[variant]
        label_table = torch.eye(self.classes, device=d)
        label_table.mul_(1.0 - smoothing).add_(smoothing / self.classes)

        planned_epochs = target_epochs
        estimate = initial_estimate
        epoch_times = []
        actual_epochs = 0
        steps = 0
        interrupted = False
        model.train()
        start = time.perf_counter()

        for epoch in range(target_epochs):
            remaining = deadline - time.perf_counter()
            if remaining <= 6.0:
                break

            if epoch >= 2 and estimate is not None:
                affordable = max(
                    0, int((remaining - 5.0) / (estimate * 1.025))
                )
                cap = epoch + affordable

                if first_model:
                    if cap >= 310:
                        cap = min(cap, 155)
                    elif cap >= 185:
                        cap = min(cap, max(100, int(cap * 0.53)))
                    elif cap >= 145:
                        cap = min(cap, max(82, int(cap * 0.55)))

                planned_epochs = min(planned_epochs, cap)

            if epoch >= planned_epochs:
                break

            epoch_start = time.perf_counter()
            permutation = torch.randperm(
                len(x), device=d
            )[:total_samples].reshape(batches, batch_size)

            losses = torch.zeros((), device=d)
            progress = epoch / max(1, planned_epochs - 1)
            warm_epochs = min(5.0, max(1.0, planned_epochs * 0.08))
            strength = 1.0 - 0.58 * min(
                1.0, max(0.0, (progress - 0.80) / 0.20)
            )

            mix_probability = (0.55, 0.43, 0.50, 0.45)[variant]
            mix_probability *= min(
                1.0, max(0.0, (1.0 - progress) / 0.18)
            )

            for j, indices in enumerate(permutation):
                fractional_epoch = epoch + j / batches
                if fractional_epoch < warm_epochs:
                    lr = peak_lr * (
                        0.08 + 0.92 * fractional_epoch / warm_epochs
                    )
                else:
                    phase = (
                        (fractional_epoch - warm_epochs)
                        / max(1.0, planned_epochs - warm_epochs)
                    )
                    phase = min(1.0, max(0.0, phase))
                    lr = peak_lr * (
                        0.009
                        + 0.991 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                wave = x.index_select(0, indices).float().mul_(1.0 / 32768.0)
                labels = y.index_select(0, indices)
                targets = label_table.index_select(0, labels)
                z = frontend.training_features(wave, strength)

                if mix_probability > 0.0:
                    partner = torch.randperm(batch_size, device=d)
                    mix = 0.5 * torch.rand(
                        batch_size, device=d
                    ).pow_(2.5)
                    mix *= (
                        torch.rand(batch_size, device=d) < mix_probability
                    ).float()

                    z = torch.lerp(
                        z,
                        z.index_select(0, partner),
                        mix[:, None, None, None],
                    )
                    targets = torch.lerp(
                        targets,
                        targets.index_select(0, partner),
                        mix[:, None],
                    )

                z = z.contiguous(memory_format=torch.channels_last)

                if cuda and steps == 8:
                    trainer.capture(z, targets)

                loss = trainer.run(z, targets, lr)
                losses.add_(loss)
                steps += 1

                if steps % 2 == 0:
                    with torch.no_grad():
                        rate = max(
                            0.010, min(1.0, 8.0 / (steps + 8.0))
                        )
                        torch._foreach_lerp_(
                            ema_tensors, source_tensors, rate
                        )

                if (j + 1) % 48 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.perf_counter() >= deadline - 5.0:
                        interrupted = True
                        break

            if cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - epoch_start
            actual_epochs = epoch + 1

            if not math.isfinite(float(losses)):
                raise FloatingPointError("Non-finite training loss")

            if interrupted:
                break

            epoch_times.append(elapsed)
            if len(epoch_times) >= 2:
                recent = epoch_times[max(1, len(epoch_times) - 5):]
                estimate = sum(recent) / len(recent)
            elif estimate is None:
                estimate = elapsed

        if steps < 100:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        del trainer, optimizer, model, source_tensors, ema_tensors

        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        if actual_epochs >= 10:
            self._calibrate(ema, frontend, x, deadline)

        if cuda:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        return ema, frontend, actual_epochs, elapsed, estimate

    def fit(self, X_train, y_train, seed):
        start = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda = self.device == "cuda"

        if cuda:
            torch.cuda.set_per_process_memory_fraction(0.87)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.models = []
        self.classes = int(np.max(y_train)) + 1

        x = torch.as_tensor(
            np.asarray(X_train, dtype=np.int16),
            device=self.device,
            dtype=torch.int16,
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        )

        deadline = start + 4120.0
        targets = (155, 140, 140, 135)
        cost_factors = (1.0, 1.42, 1.23, 1.06)
        base_estimate = None

        for variant, target in enumerate(targets):
            remaining = deadline - time.perf_counter()

            if variant == 0:
                initial_estimate = None
            else:
                initial_estimate = base_estimate * cost_factors[variant]
                affordable = int(
                    (remaining - 10.0) / (initial_estimate * 1.045)
                )
                if affordable < 52:
                    break

                target = min(target, affordable)

                if variant < len(targets) - 1:
                    next_estimate = (
                        base_estimate * cost_factors[variant + 1]
                    )
                    balanced = int(
                        (remaining - 20.0)
                        / (1.055 * (initial_estimate + next_estimate))
                    )
                    if balanced >= 75:
                        target = min(target, max(80, balanced))

            trained, frontend, epochs, elapsed, measured = self._train_one(
                x,
                y,
                variant,
                int(seed) + 1009 * variant,
                target,
                deadline,
                initial_estimate,
                variant == 0,
            )

            if not self.models or epochs >= 32:
                weight = min(1.0, max(0.4, epochs / 95.0))
                self.models.append((trained, frontend, weight))

            if measured is None:
                measured = elapsed / max(1, epochs)

            normalized_cost = measured / cost_factors[variant]
            if base_estimate is None:
                base_estimate = normalized_cost
            else:
                base_estimate = (
                    0.6 * base_estimate + 0.4 * normalized_cost
                )

            if time.perf_counter() >= deadline - 10.0:
                break

        del x, y

        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.view_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.955, 1.045, 0.98, 1.02],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_shifts = torch.tensor(
            [0.0, -286.0, 286.0, 0.0, 0.0, 137.0, -137.0],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_weights = torch.tensor(
            [0.36, 0.12, 0.12, 0.105, 0.105, 0.095, 0.095],
            device=self.device,
            dtype=torch.float32,
        )

        with torch.inference_mode():
            warm = torch.zeros(
                self.inference_batch,
                16000,
                dtype=torch.float32,
                device=self.device,
            )
            self._predict_batch(warm)
            if cuda:
                torch.cuda.synchronize()

        return self

    def _predict_batch(self, x):
        n = x.shape[0]
        views = self.view_speeds.numel()
        expanded = x[:, None, :].expand(
            n, views, 16000
        ).reshape(n * views, 16000)

        speed = self.view_speeds.repeat(n).reshape(-1, 1)
        shift = self.view_shifts.repeat(n).reshape(-1, 1)
        wave = self.models[0][1].resample(expanded, speed, shift)

        combined = None
        for model, frontend, weight in self.models:
            features = frontend.evaluation_features(wave)
            logits = model(features).float().reshape(
                n, views, self.classes
            )
            logits = (
                logits * self.view_weights[None, :, None]
            ).sum(1)
            logits = logits * weight
            combined = logits if combined is None else combined + logits

        return combined.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        batch_size = self.inference_batch
        predictions = []

        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            valid = end - start
            wave = torch.as_tensor(
                np.ascontiguousarray(X[start:end], dtype=np.int16),
                device=self.device,
            ).float().mul_(1.0 / 32768.0)

            if valid < batch_size:
                wave = torch.cat(
                    (
                        wave,
                        wave[:1].expand(batch_size - valid, -1),
                    ),
                    dim=0,
                )

            predictions.append(self._predict_batch(wave)[:valid])

        return torch.cat(predictions).cpu().numpy().astype(
            np.int64, copy=False
        )
