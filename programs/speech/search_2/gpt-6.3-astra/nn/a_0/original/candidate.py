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
        hidden = max(16, (channels // 4 + 7) // 8 * 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * s.sigmoid()


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride, drop, use_se):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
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
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (x.shape[0], 1, 1, 1), device=x.device
            ) < keep
            y = y * mask.to(y.dtype) * (1.0 / keep)
        return F.silu(self.shortcut(x) + y)


class FrequencyBias(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.freq_bias = nn.Parameter(torch.zeros(1, channels, bins, 1))

    def forward(self, x):
        return x + self.freq_bias.to(x.dtype)


class SpeechNet(nn.Module):
    def __init__(self, classes, bins, in_channels, variant):
        super().__init__()
        configuration = [
            (
                (48, 80, 128, 192),
                (2, 3, 3, 2),
                ((1, 1), (2, 2), (2, 1), (2, 2)),
            ),
            (
                (40, 72, 128, 192),
                (2, 2, 4, 2),
                ((1, 1), (2, 1), (2, 2), (2, 2)),
            ),
            (
                (48, 80, 144, 224),
                (2, 3, 3, 2),
                ((1, 1), (2, 2), (2, 2), (2, 1)),
            ),
            (
                (48, 96, 144, 224),
                (2, 3, 4, 2),
                ((1, 1), (2, 2), (2, 1), (2, 2)),
            ),
            (
                (40, 80, 128, 192),
                (2, 3, 4, 2),
                ((1, 1), (2, 2), (2, 2), (2, 1)),
            ),
        ]
        widths, depths, strides = configuration[variant]

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, widths[0], 5, stride=2, padding=2, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        frequency_size = (bins + 1) // 2
        layers = [FrequencyBias(widths[0], frequency_size)]
        channels = widths[0]
        block_index = 0
        total_blocks = sum(depths)

        for stage, (width, depth, stride) in enumerate(
            zip(widths, depths, strides)
        ):
            for i in range(depth):
                block_stride = stride if i == 0 else (1, 1)
                layers.append(
                    ResidualBlock(
                        channels,
                        width,
                        block_stride,
                        0.065 * block_index / (total_blocks - 1),
                        stage >= 1,
                    )
                )
                frequency_size = (
                    frequency_size + block_stride[0] - 1
                ) // block_stride[0]
                channels = width
                block_index += 1

            if stage in (1, 2) and variant in (1, 2, 3, 4):
                layers.append(FrequencyBias(channels, frequency_size))

        self.stages = nn.Sequential(*layers)

        self.projection = nn.Sequential(
            nn.Conv2d(channels, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(),
        )

        self.pool_mode = (0, 1, 0, 2, 1)[variant]
        if self.pool_mode:
            self.attention = nn.Sequential(
                nn.Conv2d(256, 64, 1),
                nn.SiLU(),
                nn.Conv2d(64, 1 if self.pool_mode == 1 else 8, 1),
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
                nn.init.ones_(module.expand.bias)

        if self.pool_mode:
            nn.init.zeros_(self.attention[-1].weight)
            nn.init.zeros_(self.attention[-1].bias)

    def forward(self, x):
        x = self.projection(self.stages(self.stem(x)))

        if self.pool_mode:
            scores = self.attention(x).float().flatten(2)
            weights = scores.softmax(-1)
            weights = weights * 0.85 + 0.15 / weights.shape[-1]
            x = x.float().flatten(2)
            if self.pool_mode == 2:
                x = x.reshape(x.shape[0], 8, 32, x.shape[-1])
                weights = weights.unsqueeze(2)
            mean = (x * weights).sum(-1).flatten(1)
            second = (x.square() * weights).sum(-1).flatten(1)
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

        configurations = [
            (80, 400, 160, 0.97, 0.35, 40.0, 7800.0),
            (96, 480, 160, 0.95, 0.65, 25.0, 8000.0),
            (80, 320, 128, 0.97, 0.22, 40.0, 7900.0),
            (80, 448, 160, 0.96, 0.48, 30.0, 7800.0),
            (72, 384, 128, 0.98, 0.40, 50.0, 8000.0),
        ]
        (
            self.bins,
            window_length,
            self.hop,
            self.preemphasis,
            self.mean_removal,
            low,
            high,
        ) = configurations[variant]

        self.in_channels = 2 if variant in (2, 3, 4) else 1
        self.nfft = 512
        self.frames = 16000 // self.hop
        self.padding = (self.nfft - self.hop) // 2

        window = torch.hann_window(window_length, device=device)
        padding = (self.nfft - window_length) // 2
        self.window = F.pad(window, (padding, padding))

        edges = 700.0 * (
            torch.linspace(
                math.log1p(low / 700.0),
                math.log1p(high / 700.0),
                self.bins + 2,
                device=device,
            ).exp() - 1.0
        )
        frequencies = torch.arange(
            self.nfft // 2 + 1, device=device, dtype=torch.float32
        ) * (16000.0 / self.nfft)
        slopes = (
            frequencies[None, :] - edges[:-1, None]
        ) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = (
            filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        ).t().contiguous()

        self.samples = torch.arange(
            16000, device=device, dtype=torch.float32
        )[None, :]
        self.centered_samples = self.samples - 7999.5
        self.ir_samples = torch.arange(
            4096, dtype=torch.float32, device=device
        )[None, :]
        self.freq_positions = torch.arange(
            self.bins, device=device, dtype=torch.float32
        )[None, None, :]
        self.time_positions = torch.arange(
            self.frames, device=device, dtype=torch.float32
        )[None, None, :]

        self.freq_grid = torch.linspace(
            -1.0, 1.0, self.bins, device=device
        )[None, :, None]
        self.time_grid = torch.linspace(
            -1.0, 1.0, self.frames, device=device
        )[None, None, :]

    def resample(self, x, speed, shift):
        positions = self.centered_samples * speed + 7999.5 + shift
        valid = (positions >= 0.0) & (positions <= 15999.0)
        positions = positions.clamp(0.0, 15999.0)
        indices = positions.long().clamp_max_(15998)
        fraction = positions - indices
        a = x.gather(1, indices)
        b = x.gather(1, indices + 1)
        return torch.lerp(a, b, fraction) * valid

    def reverberate(self, x, strength):
        count = x.shape[0] // 3
        if count == 0:
            return x

        d = self.device
        tau = torch.empty(count, 1, device=d).uniform_(260.0, 1450.0)
        delay = torch.empty(count, 1, device=d).uniform_(25.0, 170.0)
        ir = torch.randn(count, 4096, device=d)
        ir *= torch.exp(-self.ir_samples / tau)
        ir *= self.ir_samples >= delay
        ir *= ir.square().sum(1, keepdim=True).clamp_min_(1e-9).rsqrt_()
        ir *= torch.empty(count, 1, device=d).uniform_(0.07, 0.43) * strength
        ir[:, 0] = 1.0

        size = 20480
        response = torch.fft.rfft(ir, n=size)
        signal = torch.fft.rfft(x[:count], n=size)
        wet = torch.fft.irfft(signal * response, n=size)[:, :16000]
        return torch.cat((wet, x[count:]), dim=0)

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = self.device
        speed_range = (0.15, 0.135, 0.16, 0.145, 0.14)[self.variant]

        speed = torch.empty(n, 1, device=d).uniform_(
            -speed_range, speed_range
        )
        speed *= (torch.rand(n, 1, device=d) < 0.82)
        speed = 1.0 + speed * strength

        shift = torch.empty(n, 1, device=d).uniform_(-1650.0, 1650.0)
        shift = (shift * strength).round()
        x = self.resample(x, speed, shift)
        x = self.reverberate(x, strength)

        rms = x.square().mean(1, keepdim=True).clamp_min_(1e-10).sqrt_()
        snr = torch.empty(n, 1, device=d).uniform_(15.0, 44.0)
        noise_scale = rms * torch.exp(-snr * (math.log(10.0) / 20.0))
        noise_scale *= (torch.rand(n, 1, device=d) < 0.68) * strength

        noise = torch.randn_like(x)
        colored_count = n // 3
        if colored_count:
            colored = F.avg_pool1d(
                noise[-colored_count:, None, :],
                kernel_size=9,
                stride=1,
                padding=4,
            ).squeeze(1)
            noise[-colored_count:] = colored * 3.0

        x = x + noise * noise_scale
        return x

    def log_mel(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1
        )
        x = F.pad(x, (self.padding, self.padding))
        frames = x.unfold(1, self.nfft, self.hop) * self.window
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = (power @ self.filters).transpose(1, 2).contiguous()
        peak = mel.amax((1, 2), keepdim=True).clamp_min_(1e-8)
        return (mel + peak * 1e-8 + 1e-12).log_()

    def normalize(self, z):
        global_mean = z.mean((1, 2), keepdim=True)
        centered = z - global_mean
        band_mean = centered.mean(2, keepdim=True)
        base = centered - self.mean_removal * band_mean
        base = base * base.square().mean(
            (1, 2), keepdim=True
        ).clamp_min_(0.04).rsqrt_()

        if self.in_channels == 1:
            return base[:, None]

        if self.variant == 2:
            residual = centered - band_mean
            scale = residual.square().mean(2, keepdim=True)
            contrast = residual * (scale + 0.65).rsqrt()
        elif self.variant == 3:
            local = F.avg_pool1d(
                z, kernel_size=21, stride=1, padding=10,
                count_include_pad=False
            )
            contrast = z - local
            contrast = contrast * contrast.square().mean(
                (1, 2), keepdim=True
            ).clamp_min_(0.12).rsqrt_()
        else:
            smoothed = F.avg_pool1d(
                z, kernel_size=5, stride=1, padding=2,
                count_include_pad=False
            )
            smoothed = F.pad(smoothed, (2, 2), mode="replicate")
            contrast = smoothed[:, :, 4:] - smoothed[:, :, :-4]
            contrast = contrast * contrast.square().mean(
                (1, 2), keepdim=True
            ).clamp_min_(0.1).rsqrt_()

        return torch.stack((base, contrast), dim=1)

    def warp(self, z, strength):
        n = z.shape[0]
        d = self.device

        time_offset = torch.empty(n, 1, 1, device=d).uniform_(-0.105, 0.105)
        time_offset *= (torch.rand(n, 1, 1, device=d) < 0.48) * strength

        freq_offset = torch.empty(n, 1, 1, device=d).uniform_(-0.048, 0.048)
        freq_offset *= (torch.rand(n, 1, 1, device=d) < 0.50) * strength

        time = self.time_grid + time_offset * (
            1.0 - self.time_grid.square()
        )
        freq = self.freq_grid + freq_offset * (
            1.0 - self.freq_grid.square()
        )

        grid = torch.stack(
            (
                time.expand(n, self.bins, self.frames),
                freq.expand(n, self.bins, self.frames),
            ),
            dim=-1,
        )
        return F.grid_sample(
            z[:, None],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]

    def mask(self, positions, n, count, size, max_width):
        d = self.device
        widths = (
            torch.rand(n, count, 1, device=d) * (max_width + 1.0)
        ).floor_()
        starts = (
            torch.rand(n, count, 1, device=d) * (size - widths + 1.0)
        ).floor_()
        return (
            (positions >= starts) & (positions < starts + widths)
        ).any(1)

    def training_features(self, x, strength):
        n = x.shape[0]
        d = self.device
        x = self.augment_waveform(x, strength)
        z = self.log_mel(x)

        if self.variant in (1, 2, 3, 4):
            z = self.warp(z, strength)

        eq = torch.randn(n, 1, 7, device=d)
        eq = F.interpolate(
            eq, size=self.bins, mode="linear", align_corners=True
        ).transpose(1, 2)
        z = z + eq * (0.58 * strength)

        z = self.normalize(z)

        time_fraction = (0.14, 0.135, 0.125, 0.14, 0.13)[self.variant]
        freq_fraction = (0.12, 0.115, 0.105, 0.12, 0.115)[self.variant]

        time_mask = self.mask(
            self.time_positions,
            n,
            2,
            self.frames,
            self.frames * time_fraction * strength,
        )
        freq_mask = self.mask(
            self.freq_positions,
            n,
            2,
            self.bins,
            self.bins * freq_fraction * strength,
        )

        mask = time_mask[:, None, :] | freq_mask[:, :, None]
        z = z.masked_fill(mask[:, None], 0.0)
        return z.contiguous(memory_format=torch.channels_last)

    def evaluation_features(self, x):
        z = self.normalize(self.log_mel(x))
        return z.contiguous(memory_format=torch.channels_last)


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8

    def _make_model(self, frontend, variant):
        return SpeechNet(
            self.classes,
            frontend.bins,
            frontend.in_channels,
            variant,
        ).to(device=self.device, memory_format=torch.channels_last)

    def _make_optimizer(self, model, learning_rate):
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
            lr=learning_rate,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device == "cuda",
            capturable=self.device == "cuda",
        )

    def _ema_tensors(self, model):
        return [
            tensor.detach()
            for tensor in itertools.chain(model.parameters(), model.buffers())
            if tensor.is_floating_point()
        ]

    def _train_one(self, x, y, variant, seed, target_epochs, deadline):
        torch.manual_seed(seed)
        d = self.device
        cuda = d == "cuda"

        frontend = AcousticFeatures(d, variant)
        model = self._make_model(frontend, variant)
        ema = self._make_model(frontend, variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        source_tensors = self._ema_tensors(model)
        ema_tensors = self._ema_tensors(ema)

        batch_size = min(256 if cuda else 64, len(x))
        batches = len(x) // batch_size
        total_samples = batches * batch_size

        peak_lr = (0.0028, 0.00255, 0.00265, 0.0025, 0.00265)[variant]
        mix_probability = (0.52, 0.45, 0.48, 0.55, 0.42)[variant]
        smoothing = (0.025, 0.018, 0.023, 0.018, 0.025)[variant]

        lr_tensor = torch.tensor(peak_lr * 0.08, device=d)
        optimizer = self._make_optimizer(
            model, lr_tensor if cuda else peak_lr * 0.08
        )
        indices = torch.empty(batch_size, dtype=torch.long, device=d)
        controls = torch.tensor(
            [1.0, mix_probability, smoothing], dtype=torch.float32, device=d
        )
        loss_accumulator = torch.zeros((), device=d)
        parameters = list(model.parameters())

        def train_step():
            wave = x.index_select(0, indices).float().mul_(1.0 / 32768.0)
            labels = y.index_select(0, indices)
            z = frontend.training_features(wave, controls[0])

            mix = torch.rand(batch_size, device=d).pow_(2.5).mul_(0.5)
            mix *= torch.rand(batch_size, device=d) < controls[1]
            z = torch.lerp(
                z, z.roll(1, dims=0), mix[:, None, None, None]
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=d, dtype=torch.bfloat16, enabled=cuda
            ):
                logits = model(z)

            log_probs = F.log_softmax(logits.float(), dim=1)
            primary = log_probs.gather(1, labels[:, None]).squeeze(1)
            secondary = log_probs.gather(
                1, labels.roll(1)[:, None]
            ).squeeze(1)
            selected = torch.lerp(primary, secondary, mix)

            loss = -(
                selected * (1.0 - controls[2])
                + log_probs.mean(1) * controls[2]
            ).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, 5.0, foreach=True
            )
            optimizer.step()
            loss_accumulator.add_(loss.detach())

        graph = None
        capture_after = 6
        epoch_times = []
        planned_epochs = target_epochs
        actual_epochs = 0
        steps = 0
        interrupted = False
        start = time.perf_counter()
        estimated_epoch = None
        warm_epochs = 5

        for epoch in range(target_epochs):
            remaining = deadline - time.perf_counter()
            if remaining <= 4.0:
                break

            if epoch >= 2 and estimated_epoch is not None:
                affordable = int(
                    max(0.0, remaining - 4.0) / (estimated_epoch * 1.035)
                )
                planned_epochs = min(planned_epochs, epoch + affordable)

            if epoch >= planned_epochs:
                break

            epoch_start = time.perf_counter()
            permutation = torch.randperm(len(x), device=d)[:total_samples]
            permutation = permutation.reshape(batches, batch_size)
            loss_accumulator.zero_()

            progress = epoch / max(1, planned_epochs - 1)
            reduction = max(0.0, min(1.0, (progress - 0.80) / 0.20))
            strength = 1.0 - 0.55 * reduction
            mix_rate = mix_probability * min(
                1.0, max(0.0, (1.0 - progress) / 0.20)
            )
            smooth = smoothing * (1.0 - 0.65 * reduction)

            controls[0].fill_(strength)
            controls[1].fill_(mix_rate)
            controls[2].fill_(smooth)

            warm = min(warm_epochs, max(1, planned_epochs // 6))

            for j, batch_indices in enumerate(permutation):
                fractional_epoch = epoch + j / batches
                if fractional_epoch < warm:
                    lr = peak_lr * (
                        0.08 + 0.92 * fractional_epoch / warm
                    )
                else:
                    phase = (fractional_epoch - warm) / max(
                        1, planned_epochs - warm
                    )
                    phase = min(1.0, max(0.0, phase))
                    lr = peak_lr * (
                        0.009
                        + 0.991 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                indices.copy_(batch_indices)
                if cuda:
                    lr_tensor.fill_(lr)
                else:
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                if cuda and steps == capture_after:
                    graph = torch.cuda.CUDAGraph()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.graph(
                        graph, stream=torch.cuda.current_stream()
                    ):
                        train_step()

                if graph is not None:
                    graph.replay()
                else:
                    train_step()

                steps += 1

                if steps % 4 == 0:
                    with torch.no_grad():
                        ema_rate = max(
                            0.012, min(1.0, 16.0 / (steps + 8.0))
                        )
                        torch._foreach_lerp_(
                            ema_tensors, source_tensors, ema_rate
                        )

                if (j + 1) % 48 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.perf_counter() >= deadline - 3.0:
                        interrupted = True
                        break

            if cuda:
                torch.cuda.synchronize()

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            actual_epochs = epoch + (j + 1) / batches

            if not math.isfinite(float(loss_accumulator)):
                raise FloatingPointError("Non-finite training loss")

            if len(epoch_times) >= 2:
                recent = epoch_times[max(1, len(epoch_times) - 5):]
                estimated_epoch = sum(recent) / len(recent)
            else:
                estimated_epoch = epoch_time

            if interrupted:
                break

        if steps < 100:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        ema.requires_grad_(False)
        elapsed = time.perf_counter() - start

        del graph, optimizer, model, source_tensors, ema_tensors
        del parameters

        return ema, frontend, actual_epochs, elapsed, estimated_epoch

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
            dtype=torch.int16,
            device=self.device,
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )

        deadline = start + 4125.0
        targets = (142, 128, 126, 121, 116)
        cost_factors = (1.0, 1.36, 1.26, 1.25, 1.19)
        estimated_base = None

        if cuda:
            training_stream = torch.cuda.Stream()
            training_stream.wait_stream(torch.cuda.current_stream())

        for variant, target in enumerate(targets):
            remaining = deadline - time.perf_counter()

            if variant > 0:
                expected = estimated_base * cost_factors[variant]
                affordable = int((remaining - 12.0) / (expected * 1.06))
                if affordable < 55:
                    break

                target = min(target, affordable)

                if variant + 1 < len(targets):
                    next_cost = estimated_base * cost_factors[variant + 1]
                    two_model_epochs = int(
                        (remaining - 20.0) / ((expected + next_cost) * 1.06)
                    )
                    if 84 <= two_model_epochs < target:
                        target = two_model_epochs

            if cuda:
                with torch.cuda.stream(training_stream):
                    result = self._train_one(
                        x,
                        y,
                        variant,
                        int(seed) + 1009 * variant,
                        target,
                        deadline,
                    )
                torch.cuda.current_stream().wait_stream(training_stream)
                torch.cuda.synchronize()
            else:
                result = self._train_one(
                    x,
                    y,
                    variant,
                    int(seed) + 1009 * variant,
                    target,
                    deadline,
                )

            trained, frontend, epochs, elapsed, measured = result

            if not self.models or epochs >= 35:
                weight = min(1.0, max(0.40, epochs / 100.0))
                self.models.append((trained, frontend, weight))

            if measured is None:
                measured = elapsed / max(1.0, epochs)

            base = measured / cost_factors[variant]
            if estimated_base is None:
                estimated_base = base
            else:
                estimated_base = 0.45 * estimated_base + 0.55 * base

            del trained, frontend, result

            if cuda:
                torch.cuda.empty_cache()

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
            [0.0, -400.0, 400.0, 0.0, 0.0, 200.0, -200.0],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_weights = torch.tensor(
            [0.34, 0.13, 0.13, 0.11, 0.11, 0.09, 0.09],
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

        speeds = self.view_speeds.repeat(n).reshape(-1, 1)
        shifts = self.view_shifts.repeat(n).reshape(-1, 1)
        wave = self.models[0][1].resample(expanded, speeds, shifts)

        combined = None

        for model, frontend, weight in self.models:
            features = frontend.evaluation_features(wave)
            logits = model(features).float().reshape(n, views, self.classes)
            logits = (
                logits * self.view_weights[None, :, None]
            ).sum(1)
            logits = logits - logits.mean(1, keepdim=True)
            scale = logits.square().mean(1, keepdim=True).clamp_min(0.25)
            logits = logits * scale.pow(-0.20) * weight

            if combined is None:
                combined = logits
            else:
                combined = combined + logits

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
