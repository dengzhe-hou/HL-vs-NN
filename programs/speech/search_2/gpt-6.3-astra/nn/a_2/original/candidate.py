import math
import time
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
        return x * s.sigmoid()


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride, drop, use_se, kernel=(3, 3)):
        super().__init__()
        padding = (kernel[0] // 2, kernel[1] // 2)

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

        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (y.shape[0], 1, 1, 1), device=y.device
            ) < keep
            y = y * mask.to(y.dtype) * (1.0 / keep)

        return F.silu(self.shortcut(x) + y)


class StatisticsPooling(nn.Module):
    def __init__(self, channels, attentive):
        super().__init__()
        self.attentive = attentive
        if attentive:
            self.attention = nn.Sequential(
                nn.Conv2d(channels, 64, 1),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )

    def forward(self, x):
        if self.attentive:
            w = self.attention(x).float().flatten(2).softmax(-1)
            x = x.float().flatten(2)
            mean = (x * w).sum(-1)
            second = (x.square() * w).sum(-1)
        else:
            x = x.float()
            mean = x.mean((2, 3))
            second = x.square().mean((2, 3))

        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return torch.cat((mean, std), dim=1)


class SpeechNet(nn.Module):
    def __init__(self, classes, mel_bins, input_channels, variant):
        super().__init__()

        if variant == 0:
            widths = (48, 80, 128, 192)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
        elif variant == 1:
            widths = (48, 80, 128, 192)
            depths = (2, 2, 4, 2)
            strides = ((1, 1), (2, 1), (2, 2), (2, 2))
        elif variant == 2:
            widths = (48, 80, 144, 224)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
        elif variant == 3:
            widths = (48, 80, 128, 192)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
        else:
            widths = (48, 96, 144, 224)
            depths = (2, 3, 4, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))

        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, widths[0], 5,
                stride=2, padding=2, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(
                widths[0], widths[0], 3, padding=1, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        self.freq_bias = nn.Parameter(
            torch.zeros(1, widths[0], (mel_bins + 1) // 2, 1)
        )

        channels = widths[0]
        frequency_size = (mel_bins + 1) // 2
        total_blocks = sum(depths)
        block_index = 0
        stages = []

        for stage, (width, depth, stride) in enumerate(
            zip(widths, depths, strides)
        ):
            blocks = []
            for i in range(depth):
                kernel = (3, 3)
                if variant == 3 and stage >= 2 and i > 0:
                    kernel = (3, 5)

                blocks.append(
                    ResidualBlock(
                        channels,
                        width,
                        stride if i == 0 else (1, 1),
                        0.075 * block_index / (total_blocks - 1),
                        stage >= 1,
                        kernel,
                    )
                )
                channels = width
                block_index += 1

            stages.append(nn.Sequential(*blocks))
            frequency_size = (
                frequency_size + stride[0] - 1
            ) // stride[0]

        self.stages = nn.Sequential(*stages)

        if variant in (1, 3):
            self.projection = nn.Sequential(
                nn.Conv2d(
                    channels, 256, (frequency_size, 1), bias=False
                ),
                nn.BatchNorm2d(256),
                nn.SiLU(),
                ResidualBlock(
                    256, 256, (1, 1), 0.05, True, (1, 3)
                ),
            )
        else:
            self.projection = nn.Sequential(
                nn.Conv2d(channels, 256, 1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(),
            )

        self.pool = StatisticsPooling(
            256, attentive=variant in (1, 2, 4)
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(0.22),
            nn.Linear(512, classes),
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.5)
            elif isinstance(module, SqueezeExcite):
                nn.init.zeros_(module.expand.weight)
                nn.init.constant_(module.expand.bias, 1.0)

        if self.pool.attentive:
            nn.init.zeros_(self.pool.attention[-1].weight)
            nn.init.zeros_(self.pool.attention[-1].bias)

    def forward(self, x):
        x = self.stem(x)
        x = x + self.freq_bias.to(x.dtype)
        x = self.stages(x)
        x = self.projection(x)
        return self.head(self.pool(x))


class AcousticFeatures:
    def __init__(self, device, variant):
        self.device = device
        self.variant = variant

        configurations = (
            (80, 400, 160, 0.97, 0.35, 40.0, 7800.0),
            (96, 480, 160, 0.95, 0.60, 25.0, 8000.0),
            (80, 400, 128, 0.97, 0.20, 50.0, 7800.0),
            (80, 320, 128, 0.96, 0.50, 30.0, 8000.0),
            (96, 448, 160, 0.97, 0.30, 35.0, 7900.0),
        )

        (
            self.bins,
            self.window_length,
            self.hop,
            self.preemphasis,
            self.mean_removal,
            low,
            high,
        ) = configurations[variant]

        self.input_channels = 2 if variant in (1, 2, 4) else 1
        self.nfft = 512
        self.frames = 16000 // self.hop

        self.window = torch.hann_window(
            self.window_length, device=device
        )

        mel_min = math.log1p(low / 700.0)
        mel_max = math.log1p(high / 700.0)
        edges = 700.0 * (
            torch.linspace(
                mel_min, mel_max, self.bins + 2, device=device
            ).exp() - 1.0
        )

        frequencies = torch.arange(
            self.nfft // 2 + 1, dtype=torch.float32, device=device
        ) * (16000.0 / self.nfft)

        slopes = (
            frequencies[None] - edges[:-1, None]
        ) / edges.diff()[:, None]

        filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min_(0.0)

        self.filters = (
            filters / filters.sum(1, keepdim=True).clamp_min_(1e-6)
        ).transpose(0, 1).contiguous()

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

        self.time_axis = torch.linspace(
            -1.0, 1.0, self.frames, device=device
        )[None, None, :]
        self.freq_axis = torch.linspace(
            -1.0, 1.0, self.bins, device=device
        )[None, :, None]

        self.frequency_curve = 1.0 - self.freq_axis.square()
        self.time_curve = 1.0 - self.time_axis.square()

    def resample(self, x, speed, shift):
        positions = self.centered_samples * speed + 7999.5 + shift
        left = positions.floor()
        frac = positions - left
        valid = (positions >= 0.0) & (positions <= 15999.0)

        indices = left.long().clamp_(0, 15999)
        a = x.gather(1, indices)
        b = x.gather(1, (indices + 1).clamp_max_(15999))
        return torch.lerp(a, b, frac) * valid

    def reverberate(self, x, strength):
        count = x.shape[0] // 3
        if count == 0:
            return x

        d = self.device
        tau = torch.empty(count, 1, device=d).uniform_(220.0, 1250.0)
        delay = torch.empty(count, 1, device=d).uniform_(24.0, 160.0)

        ir = torch.randn(count, 4096, device=d)
        ir *= torch.exp(-self.ir_samples / tau)
        ir *= self.ir_samples >= delay
        ir /= ir.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-6)

        amplitude = torch.empty(
            count, 1, device=d
        ).uniform_(0.07, 0.40)
        ir *= amplitude * strength
        ir[:, 0] = 1.0

        size = 20480
        response = torch.fft.rfft(ir, n=size)
        signal = torch.fft.rfft(x[:count], n=size)
        wet = torch.fft.irfft(signal * response, n=size)[:, :16000]
        return torch.cat((wet, x[count:]), dim=0)

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = self.device

        speed_range = (0.15, 0.135, 0.145, 0.16, 0.14)[self.variant]
        speed = 1.0 + torch.empty(
            n, 1, device=d
        ).uniform_(-speed_range, speed_range) * strength

        unchanged = torch.rand(n, 1, device=d) < 0.18
        speed = torch.where(unchanged, torch.ones_like(speed), speed)

        shift = torch.empty(
            n, 1, device=d
        ).uniform_(-1500.0, 1500.0) * strength

        shift = torch.where(unchanged, shift.round(), shift)
        x = self.resample(x, speed, shift)

        if strength >= 0.45:
            x = self.reverberate(x, strength)

        rms = x.square().mean(1, keepdim=True).clamp_min_(1e-10).sqrt_()
        snr = torch.empty(n, 1, device=d).uniform_(15.0, 44.0)
        noise_scale = rms * torch.exp(
            -snr * (math.log(10.0) / 20.0)
        )
        noise_scale *= (
            torch.rand(n, 1, device=d) < 0.72
        ).float() * strength

        noise = torch.randn_like(x)
        colored_count = n // 3

        if colored_count:
            colored = F.avg_pool1d(
                noise[:colored_count, None, :],
                kernel_size=9,
                stride=1,
                padding=4,
            ).squeeze(1)
            noise[:colored_count] = colored * 3.0

        x = x + noise * noise_scale

        gain = torch.empty(n, 1, device=d).uniform_(-0.55, 0.55).exp_()
        return x * gain

    def log_mel(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1,
        )

        padding = (self.nfft - self.hop) // 2
        x = F.pad(x, (padding, padding))

        spectrum = torch.stft(
            x,
            n_fft=self.nfft,
            hop_length=self.hop,
            win_length=self.window_length,
            window=self.window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )

        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(
            power.transpose(1, 2), self.filters
        ).transpose(1, 2)

        peak = mel.amax((1, 2), keepdim=True).clamp_min_(1e-8)
        return (mel + peak * 1e-8 + 1e-12).log_()

    def normalize(self, z):
        z = z - z.mean((1, 2), keepdim=True)
        z = z - self.mean_removal * z.mean(2, keepdim=True)
        scale = z.square().mean(
            (1, 2), keepdim=True
        ).clamp_min_(0.04).sqrt_()
        return z / scale

    def make_channels(self, z):
        base = self.normalize(z)

        if self.input_channels == 1:
            return base.unsqueeze(1)

        if self.variant == 1:
            centered = z - z.mean(2, keepdim=True)
            scale = centered.square().mean(
                2, keepdim=True
            ).clamp_min_(0.25).sqrt_()
            extra = centered / scale
        elif self.variant == 2:
            local_mean = F.avg_pool1d(
                z, kernel_size=21, stride=1,
                padding=10, count_include_pad=False
            )
            extra = z - local_mean
            scale = extra.square().mean(
                (1, 2), keepdim=True
            ).clamp_min_(0.06).sqrt_()
            extra = extra / scale
        else:
            padded = F.pad(z, (2, 2), mode="replicate")
            extra = (
                padded[:, :, 3:-1] - padded[:, :, 1:-3]
                + 2.0 * (padded[:, :, 4:] - padded[:, :, :-4])
            )
            scale = extra.square().mean(
                (1, 2), keepdim=True
            ).clamp_min_(0.1).sqrt_()
            extra = extra / scale

        return torch.stack((base, extra), dim=1)

    def warp(self, z, strength):
        n = z.shape[0]
        d = self.device

        freq_amount = torch.empty(
            n, 1, 1, device=d
        ).uniform_(-0.052, 0.052)
        time_amount = torch.empty(
            n, 1, 1, device=d
        ).uniform_(-0.095, 0.095)

        freq_amount *= (
            torch.rand(n, 1, 1, device=d) < 0.55
        ).float() * strength
        time_amount *= (
            torch.rand(n, 1, 1, device=d) < 0.55
        ).float() * strength

        f = self.freq_axis + self.frequency_curve * freq_amount
        t = self.time_axis + self.time_curve * time_amount

        grid = torch.stack(
            (
                t.expand(-1, self.bins, -1),
                f.expand(-1, -1, self.frames),
            ),
            dim=-1,
        )

        return F.grid_sample(
            z.unsqueeze(1),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1)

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

    def augment_features(self, z, strength):
        n = z.shape[0]
        d = self.device

        if self.variant in (1, 2, 3, 4) and strength >= 0.45:
            z = self.warp(z, strength)

        equalizer = torch.randn(n, 1, 7, device=d)
        equalizer = F.interpolate(
            equalizer,
            size=self.bins,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)

        z = z + equalizer * (0.60 * strength)
        z = self.make_channels(z)

        max_time = max(1, int(self.frames * 0.135 * strength))
        max_freq = max(1, int(self.bins * 0.125 * strength))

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
        z = self.make_channels(self.log_mel(x))
        return z.contiguous(memory_format=torch.channels_last)


class TrainingStep:
    def __init__(self, model, optimizer, device):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.cuda = device == "cuda"
        self.parameters = list(model.parameters())
        self.graph = None
        self.static_features = None
        self.static_targets = None
        self.static_loss = None
        self.steps = 0

    def _backward(self, features, targets):
        self.optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=self.device,
            dtype=torch.bfloat16,
            enabled=self.cuda,
            cache_enabled=False,
        ):
            logits = self.model(features)

        loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.parameters, 5.0, foreach=True
        )
        return loss.detach()

    def _capture(self, features, targets):
        self.static_features = torch.empty_like(features)
        self.static_targets = torch.empty_like(targets)
        self.static_features.copy_(features)
        self.static_targets.copy_(targets)

        self.graph = torch.cuda.CUDAGraph()
        self.optimizer.zero_grad(set_to_none=True)

        with torch.cuda.graph(self.graph):
            self.static_loss = self._backward(
                self.static_features, self.static_targets
            )

    def __call__(self, features, targets, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        if self.cuda and self.steps >= 8:
            if self.graph is None:
                self._capture(features, targets)
            else:
                self.static_features.copy_(features)
                self.static_targets.copy_(targets)

            self.graph.replay()
            loss = self.static_loss
        else:
            loss = self._backward(features, targets)

        self.optimizer.step()
        self.steps += 1
        return loss


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8

    def _make_model(self, frontend, variant):
        return SpeechNet(
            self.classes,
            frontend.bins,
            frontend.input_channels,
            variant,
        ).to(
            device=self.device,
            memory_format=torch.channels_last,
        )

    def _make_optimizer(self, model):
        decay = []
        no_decay = []

        for name, parameter in model.named_parameters():
            if parameter.ndim <= 1 or name.endswith("freq_bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.0025,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device == "cuda",
        )

    def _ema_tensors(self, model):
        tensors = list(model.parameters()) + list(model.buffers())
        return [
            tensor.detach()
            for tensor in tensors
            if tensor.is_floating_point()
        ]

    def _train_one(
        self,
        x,
        y,
        variant,
        seed,
        target_epochs,
        deadline,
        initial_estimate,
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
        optimizer = self._make_optimizer(model)
        training_step = TrainingStep(model, optimizer, d)

        batch_size = min(256 if cuda else 64, len(x))
        batches = len(x) // batch_size
        total_samples = batches * batch_size

        peak_lr = (0.0028, 0.00245, 0.0026, 0.0025, 0.0025)[variant]
        mix_prob = (0.52, 0.42, 0.50, 0.45, 0.50)[variant]
        smoothing = (0.024, 0.018, 0.022, 0.020, 0.025)[variant]

        one_hot = torch.eye(self.classes, device=d)
        planned_epochs = target_epochs
        estimated_epoch = initial_estimate
        epoch_times = []
        actual_epochs = 0
        steps = 0
        interrupted = False
        start = time.perf_counter()

        for epoch in range(target_epochs):
            remaining = deadline - time.perf_counter()
            if remaining <= 5.0:
                break

            if epoch >= 2 and estimated_epoch is not None:
                affordable = max(
                    0, int((remaining - 4.0) / (estimated_epoch * 1.035))
                )
                planned_epochs = min(
                    planned_epochs, epoch + affordable
                )

            if epoch >= planned_epochs:
                break

            epoch_start = time.perf_counter()
            model.train()

            permutation = torch.randperm(
                len(x), device=d
            )[:total_samples].reshape(batches, batch_size)

            losses = torch.zeros((), device=d)
            progress = epoch / max(1, planned_epochs - 1)
            finish = min(
                1.0, max(0.0, (progress - 0.80) / 0.20)
            )

            strength = 1.0 - 0.66 * finish
            mix_probability = mix_prob * max(
                0.0, min(1.0, (1.0 - progress) / 0.20)
            )
            label_smoothing = smoothing * (1.0 - 0.65 * finish)
            warm_epochs = min(5.0, max(1.0, planned_epochs * 0.07))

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
                        0.012
                        + 0.988 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                wave = x.index_select(0, indices).float().mul_(
                    1.0 / 32768.0
                )
                labels = y.index_select(0, indices)
                targets = one_hot.index_select(0, labels)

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

                targets.mul_(1.0 - label_smoothing)
                targets.add_(label_smoothing / self.classes)

                loss = training_step(z, targets, lr)
                losses += loss
                steps += 1

                if steps % 2 == 0:
                    with torch.no_grad():
                        ema_rate = max(
                            0.010, min(1.0, 10.0 / (steps + 8.0))
                        )
                        torch._foreach_lerp_(
                            ema_tensors, source_tensors, ema_rate
                        )

                if (j + 1) % 48 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.perf_counter() >= deadline - 4.0:
                        interrupted = True
                        break

            if cuda:
                torch.cuda.synchronize()

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            actual_epochs = epoch + 1

            if not math.isfinite(float(losses)):
                raise FloatingPointError("Non-finite training loss")

            if interrupted:
                break

            if len(epoch_times) >= 2:
                recent = epoch_times[max(1, len(epoch_times) - 6):]
                estimated_epoch = sum(recent) / len(recent)
            elif estimated_epoch is None:
                estimated_epoch = epoch_time

        if steps < 100:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        ema.requires_grad_(False)

        elapsed = time.perf_counter() - start

        del training_step, optimizer, model
        del source_tensors, ema_tensors

        if cuda:
            torch.cuda.empty_cache()

        return ema, frontend, actual_epochs, elapsed, estimated_epoch

    def fit(self, X_train, y_train, seed):
        start = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda = self.device == "cuda"

        if cuda:
            torch.cuda.set_per_process_memory_fraction(0.85)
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

        deadline = start + 4140.0
        targets = (132, 116, 120, 110, 115)
        cost_factors = (1.0, 1.38, 1.26, 1.32, 1.34)
        base_estimates = []

        if cuda:
            train_stream = torch.cuda.Stream()
            train_stream.wait_stream(torch.cuda.current_stream())

        for variant, target in enumerate(targets):
            remaining = deadline - time.perf_counter()

            if remaining <= 12.0:
                break

            if base_estimates:
                base_epoch = sum(base_estimates) / len(base_estimates)
                initial_estimate = base_epoch * cost_factors[variant]
                affordable = int(
                    (remaining - 10.0) / (initial_estimate * 1.06)
                )

                if affordable < 52:
                    break

                target = min(target, affordable)

                if variant + 1 < len(targets):
                    next_estimate = (
                        base_epoch * cost_factors[variant + 1]
                    )
                    remaining_after = remaining - target * initial_estimate

                    if (
                        remaining_after < 65.0 * next_estimate
                        and remaining >= (
                            78.0 * initial_estimate + 70.0 * next_estimate
                        ) * 1.05
                    ):
                        balanced = int(
                            (remaining - 12.0)
                            / ((initial_estimate + next_estimate) * 1.05)
                        )
                        target = min(target, max(75, balanced))
            else:
                initial_estimate = None

            args = (
                x,
                y,
                variant,
                int(seed) + 1009 * variant,
                target,
                deadline,
                initial_estimate,
            )

            if cuda:
                with torch.cuda.stream(train_stream):
                    result = self._train_one(*args)
                torch.cuda.current_stream().wait_stream(train_stream)
            else:
                result = self._train_one(*args)

            trained, frontend, epochs, elapsed, measured = result

            if not self.models or epochs >= 35:
                weight = min(1.0, max(0.40, epochs / 95.0))
                self.models.append((trained, frontend, weight))

            if measured is None:
                measured = elapsed / max(1, epochs)

            base_estimates.append(
                measured / cost_factors[variant]
            )

            if time.perf_counter() >= deadline - 10.0:
                break

        del x, y, args

        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.view_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.958, 1.042, 0.982, 1.018],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_shifts = torch.tensor(
            [0.0, -320.0, 320.0, 0.0, 0.0, 160.0, -160.0],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_weights = torch.tensor(
            [0.34, 0.13, 0.13, 0.11, 0.11, 0.09, 0.09],
            device=self.device,
            dtype=torch.float32,
        )

        self._prepare_views()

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

    def _prepare_views(self):
        samples = torch.arange(
            16000, device=self.device, dtype=torch.float32
        )[None]

        positions = (
            (samples - 7999.5) * self.view_speeds[:, None]
            + 7999.5
            + self.view_shifts[:, None]
        )
        left = positions.floor()
        fraction = positions - left

        valid = (
            (positions >= 0.0) & (positions <= 15999.0)
        ).float()

        self.view_left = left.long().clamp_(0, 15999)
        self.view_right = (self.view_left + 1).clamp_max_(15999)
        self.view_fraction = fraction
        self.view_valid = valid

    def _predict_batch(self, x):
        n = x.shape[0]
        views = self.view_speeds.numel()

        a = x[:, self.view_left]
        b = x[:, self.view_right]
        wave = torch.lerp(a, b, self.view_fraction[None])
        wave = (wave * self.view_valid[None]).reshape(n * views, 16000)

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
