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
    def __init__(self, inputs, outputs, stride, drop, use_se):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(
            outputs, outputs, 3, padding=1, bias=False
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
                (x.shape[0], 1, 1, 1), device=x.device
            ) < keep
            y = y * mask.to(y.dtype) * (1.0 / keep)

        return F.silu(self.shortcut(x) + y)


class StatisticsPooling(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.channels = channels

        if heads:
            self.attention = nn.Sequential(
                nn.Conv2d(channels, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, heads, 1),
            )

    def forward(self, x):
        if self.heads:
            n = x.shape[0]
            attention = self.attention(x).float().flatten(2)
            attention = (3.0 * torch.tanh(attention / 3.0)).softmax(-1)
            attention = attention.unsqueeze(2)
            values = x.float().reshape(
                n, self.heads, self.channels // self.heads, -1
            )
            mean = (values * attention).sum(-1).flatten(1)
            second = (values.square() * attention).sum(-1).flatten(1)
        else:
            values = x.float()
            mean = values.mean((2, 3))
            second = values.square().mean((2, 3))

        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return torch.cat((mean, std), 1)


class SpeechNet(nn.Module):
    def __init__(self, classes, mel_bins, input_channels, variant):
        super().__init__()

        if variant == 0:
            widths = (48, 80, 128, 192)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
            heads = 0
            projection = 256
        elif variant == 1:
            widths = (40, 72, 120, 192)
            depths = (2, 2, 4, 2)
            strides = ((1, 1), (2, 1), (2, 2), (2, 2))
            heads = 4
            projection = 256
        elif variant == 2:
            widths = (48, 80, 144, 224)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
            heads = 1
            projection = 320
        else:
            widths = (40, 80, 128, 208)
            depths = (2, 3, 4, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
            heads = 4
            projection = 256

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

        stages = []
        channels = widths[0]
        index = 0
        total = sum(depths)

        for stage, (width, depth, stride) in enumerate(
            zip(widths, depths, strides)
        ):
            blocks = []
            for i in range(depth):
                blocks.append(
                    ResidualBlock(
                        channels,
                        width,
                        stride if i == 0 else (1, 1),
                        0.065 * index / (total - 1),
                        stage >= 1,
                    )
                )
                channels = width
                index += 1
            stages.append(nn.Sequential(*blocks))

        self.stages = nn.Sequential(*stages)
        self.projection = nn.Sequential(
            nn.Conv2d(channels, projection, 1, bias=False),
            nn.BatchNorm2d(projection),
            nn.SiLU(),
        )
        self.pool = StatisticsPooling(projection, heads)
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * projection),
            nn.Dropout(0.23),
            nn.Linear(2 * projection, classes),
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

        if heads:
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

        if variant == 0:
            self.bins = 80
            self.window_length = 400
            self.hop = 160
            self.preemphasis = 0.97
            self.mean_removal = 0.35
            self.channels = 1
            low, high = 40.0, 7800.0
        elif variant == 1:
            self.bins = 96
            self.window_length = 480
            self.hop = 160
            self.preemphasis = 0.95
            self.mean_removal = 0.60
            self.channels = 2
            low, high = 25.0, 8000.0
        elif variant == 2:
            self.bins = 80
            self.window_length = 400
            self.hop = 128
            self.preemphasis = 0.97
            self.mean_removal = 0.20
            self.channels = 2
            low, high = 50.0, 7800.0
        else:
            self.bins = 88
            self.window_length = 320
            self.hop = 160
            self.preemphasis = 0.90
            self.mean_removal = 0.48
            self.channels = 2
            low, high = 35.0, 8000.0

        self.nfft = 512
        self.frames = 16000 // self.hop

        window = torch.hann_window(self.window_length, device=device)
        left = (self.nfft - self.window_length) // 2
        self.window = F.pad(
            window, (left, self.nfft - self.window_length - left)
        )

        mel_min = math.log1p(low / 700.0)
        mel_max = math.log1p(high / 700.0)
        edges = 700.0 * (
            torch.linspace(
                mel_min, mel_max, self.bins + 2, device=device
            ).exp() - 1.0
        )

        frequencies = torch.arange(
            self.nfft // 2 + 1, device=device, dtype=torch.float32
        ) * (16000.0 / self.nfft)

        slopes = (
            frequencies[None, :] - edges[:-1, None]
        ) / (edges[1:] - edges[:-1])[:, None]

        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:])
        filters = filters.clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.filters = filters.t().contiguous()

        self.samples = torch.arange(
            16000, dtype=torch.float32, device=device
        )[None, :]
        self.centered_samples = self.samples - 7999.5

        self.ir_samples = torch.arange(
            4096, dtype=torch.float32, device=device
        )[None, :]

        self.freq_positions = torch.arange(
            self.bins, device=device
        )[None, None, :]

        self.time_positions = torch.arange(
            self.frames, device=device
        )[None, None, :]

        self.frame_grid = torch.arange(
            self.frames, device=device, dtype=torch.float32
        )[None, :]
        self.frame_center = (self.frames - 1) * 0.5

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
        n = x.shape[0] // 3
        if n == 0:
            return x

        d = self.device
        tau = torch.empty(n, 1, device=d).uniform_(220.0, 1350.0)
        delay = torch.empty(n, 1, device=d).uniform_(24.0, 160.0)
        ir = torch.randn(n, 4096, device=d)
        ir *= torch.exp(-self.ir_samples / tau)
        ir *= self.ir_samples >= delay
        ir /= ir.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-6)
        ir *= torch.empty(n, 1, device=d).uniform_(0.08, 0.45) * strength
        ir[:, 0] = 1.0

        size = 20480
        response = torch.fft.rfft(ir, n=size)
        signal = torch.fft.rfft(x[:n], n=size)
        wet = torch.fft.irfft(signal * response, n=size)[:, :16000]
        return torch.cat((wet, x[n:]), 0)

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = self.device
        speed_range = (0.15, 0.13, 0.145, 0.16)[self.variant]

        speed = 1.0 + torch.empty(n, 1, device=d).uniform_(
            -speed_range, speed_range
        ) * strength
        speed = torch.where(
            torch.rand(n, 1, device=d) < 0.18,
            torch.ones_like(speed),
            speed,
        )

        shift = torch.empty(n, 1, device=d).uniform_(
            -1580.0, 1580.0
        ) * strength
        x = self.resample(x, speed, shift)
        x = self.reverberate(x, strength)

        rms = x.square().mean(1, keepdim=True).clamp_min_(1e-10).sqrt_()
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

        snr = torch.empty(n, 1, device=d).uniform_(15.0, 43.0)
        noise_scale = rms * torch.exp(-snr * (math.log(10.0) / 20.0))
        noise_scale *= (
            torch.rand(n, 1, device=d) < 0.70
        ).float() * strength

        x = x + noise * noise_scale
        gain = torch.empty(n, 1, device=d).uniform_(-0.65, 0.65).exp_()
        return x * gain

    def log_mel(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1,
        )
        padding = (self.nfft - self.hop) // 2
        x = F.pad(x, (padding, padding))
        frames = x.unfold(1, self.nfft, self.hop)
        frames = (frames * self.window).contiguous()
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2).contiguous()
        peak = mel.amax((1, 2), keepdim=True).clamp_min_(1e-8)
        return (mel + peak * 1e-8 + 1e-12).log_()

    def normalize(self, z, removal):
        z = z - z.mean((1, 2), keepdim=True)
        z = z - removal * z.mean(2, keepdim=True)
        scale = z.square().mean((1, 2), keepdim=True).clamp_min_(0.04)
        return z * scale.rsqrt_()

    def encode(self, z):
        main = self.normalize(z, self.mean_removal)

        if self.channels == 1:
            return main.unsqueeze(1).contiguous(
                memory_format=torch.channels_last
            )

        if self.variant == 1:
            centered = z - z.mean(2, keepdim=True)
            energy = centered.square().mean(2, keepdim=True)
            local = centered * (energy + 0.30).rsqrt()
        elif self.variant == 2:
            smooth = F.avg_pool1d(
                z, kernel_size=21, stride=1,
                padding=10, count_include_pad=False
            )
            local = self.normalize(z - 0.82 * smooth, 0.15)
        else:
            base = z.amax(2, keepdim=True)
            power = ((z - base) * 0.5).exp()
            smooth = F.avg_pool1d(
                power, kernel_size=31, stride=1,
                padding=15, count_include_pad=False
            )
            compressed = torch.log1p(
                power * (smooth + 0.002).pow(-0.85)
            )
            local = self.normalize(compressed, 0.3)

        return torch.stack((main, local), dim=1).contiguous(
            memory_format=torch.channels_last
        )

    def time_warp(self, z, strength):
        n, bins, frames = z.shape
        d = self.device
        rate = torch.empty(n, 1, device=d).uniform_(-0.095, 0.095)
        rate *= (torch.rand(n, 1, device=d) < 0.42).float() * strength
        positions = (
            (self.frame_grid - self.frame_center) * (1.0 + rate)
            + self.frame_center
        )
        positions = positions.clamp(0.0, frames - 1.0)
        left = positions.long().clamp_max_(frames - 2)
        frac = (positions - left).unsqueeze(1)
        left = left.unsqueeze(1).expand(n, bins, frames)
        return torch.lerp(
            z.gather(2, left), z.gather(2, left + 1), frac
        )

    def mask(self, positions, n, count, size, max_width, strength):
        d = self.device
        widths = (
            torch.rand(n, count, 1, device=d)
            * (max_width * strength + 1.0)
        ).floor_()
        starts = (
            torch.rand(n, count, 1, device=d) * (size - widths + 1)
        ).floor_()
        return (
            (positions >= starts) & (positions < starts + widths)
        ).any(1)

    def training_features(self, x, strength):
        x = self.augment_waveform(x, strength)
        z = self.log_mel(x)
        n = z.shape[0]
        d = self.device

        if self.variant in (1, 3):
            z = self.time_warp(z, strength)

        equalizer = torch.randn(n, 1, 6, device=d)
        equalizer = F.interpolate(
            equalizer, size=self.bins, mode="linear", align_corners=True
        ).transpose(1, 2)
        z = z + equalizer * (0.58 * strength)
        z = self.encode(z)

        time_mask = self.mask(
            self.time_positions, n, 2,
            self.frames, int(self.frames * 0.14), strength
        )
        freq_mask = self.mask(
            self.freq_positions, n, 2,
            self.bins, int(self.bins * 0.12), strength
        )

        mask = time_mask[:, None, None, :] | freq_mask[:, None, :, None]
        return z.masked_fill(mask, 0.0)

    def evaluation_features(self, x):
        return self.encode(self.log_mel(x))


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8
        self.inference_graph = None

    def _make_model(self, frontend, variant):
        return SpeechNet(
            self.classes, frontend.bins, frontend.channels, variant
        ).to(device=self.device, memory_format=torch.channels_last)

    def _make_optimizer(self, model, lr):
        decay = []
        no_decay = []

        for name, parameter in model.named_parameters():
            if parameter.ndim <= 1 or name.endswith("freq_bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        cuda = self.device == "cuda"

        return torch.optim.AdamW(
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

    @staticmethod
    def _ema_tensors(model):
        return [
            tensor.detach()
            for tensor in itertools.chain(
                model.parameters(), model.buffers()
            )
            if tensor.is_floating_point()
        ]

    @staticmethod
    def _schedule(epoch, batches, planned_epochs, variant):
        progress = epoch / max(1, planned_epochs - 1)
        peak = (0.00285, 0.00255, 0.00265, 0.00265)[variant]
        warm = min(5.0, max(1.0, planned_epochs * 0.075))

        fractional = epoch + np.arange(
            batches, dtype=np.float32
        ) / float(batches)

        phase = np.clip(
            (fractional - warm) / max(1.0, planned_epochs - warm),
            0.0, 1.0
        )

        lr = peak * np.where(
            fractional < warm,
            0.08 + 0.92 * fractional / warm,
            0.009 + 0.991 * 0.5 * (1.0 + np.cos(math.pi * phase)),
        )

        tail = min(1.0, max(0.0, (progress - 0.80) / 0.20))
        strength = 1.0 - 0.61 * tail

        mix = (0.55, 0.45, 0.50, 0.48)[variant]
        mix *= min(1.0, max(0.0, (1.0 - progress) / 0.19))

        smoothing = 0.025 - 0.017 * tail

        settings = np.empty((batches, 4), dtype=np.float32)
        settings[:, 0] = lr
        settings[:, 1] = strength
        settings[:, 2] = mix
        settings[:, 3] = smoothing
        return settings

    def _train_one(
        self, x, y, variant, seed, target_epochs,
        deadline, reserve_models, initial_estimate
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
        model.train()

        source_tensors = self._ema_tensors(model)
        ema_tensors = self._ema_tensors(ema)

        batch_size = 256 if cuda else 64
        batch_size = min(batch_size, len(x))
        batches = max(1, len(x) // batch_size)
        total_samples = batch_size * batches

        settings = torch.tensor(
            [0.00022, 1.0, 0.5, 0.025],
            dtype=torch.float32, device=d
        )
        learning_rate = torch.tensor(
            0.00022, device=d, dtype=torch.float32
        )
        optimizer = self._make_optimizer(
            model, learning_rate if cuda else 0.00022
        )

        static_indices = torch.empty(
            batch_size, device=d, dtype=torch.long
        )
        static_partner = torch.empty_like(static_indices)

        running_loss = torch.zeros((), device=d)
        parameters = list(model.parameters())

        def train_step():
            optimizer.zero_grad(set_to_none=True)

            wave = x.index_select(0, static_indices).float()
            wave.mul_(1.0 / 32768.0)
            labels = y.index_select(0, static_indices)
            z = frontend.training_features(wave, settings[1])

            mix = 0.5 * torch.rand(
                batch_size, device=d
            ).pow_(2.5)
            mix *= (
                torch.rand(batch_size, device=d) < settings[2]
            ).float()

            z = torch.lerp(
                z,
                z.index_select(0, static_partner),
                mix[:, None, None, None],
            ).contiguous(memory_format=torch.channels_last)

            partner_labels = labels.index_select(0, static_partner)

            with torch.autocast(
                device_type=d,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(z)

            log_probs = F.log_softmax(logits.float(), dim=1)
            loss_a = -log_probs.gather(1, labels[:, None]).squeeze(1)
            loss_b = -log_probs.gather(
                1, partner_labels[:, None]
            ).squeeze(1)

            mixed = torch.lerp(loss_a, loss_b, mix)
            loss = torch.lerp(
                mixed, -log_probs.mean(dim=1), settings[3]
            ).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, 5.0, foreach=True
            )

            if cuda:
                learning_rate.copy_(settings[0])

            optimizer.step()
            running_loss.add_(loss.detach())

        epoch_times = []
        planned_epochs = target_epochs
        estimated_epoch = initial_estimate
        actual_epochs = 0
        steps = 0
        graph = None
        interrupted = False
        start = time.perf_counter()
        captured = False

        for epoch in range(target_epochs):
            now = time.perf_counter()
            remaining = deadline - now

            if remaining <= 6.0:
                break

            if epoch >= 2 and estimated_epoch is not None:
                available = int(
                    (remaining - 6.0) / (estimated_epoch * 1.045)
                )

                if epoch == 2:
                    if reserve_models > 0:
                        model_cost = (1.0, 1.28, 1.22, 1.14)
                        current_cost = model_cost[variant]
                        relative = [
                            model_cost[i] / current_cost
                            for i in range(
                                variant + 1,
                                min(4, variant + 1 + reserve_models)
                            )
                        ]

                        desired = target_epochs
                        for count in range(len(relative), 0, -1):
                            capacity = (available + epoch) / (
                                1.0 + sum(relative[:count])
                            )
                            if capacity >= 82.0:
                                desired = min(
                                    target_epochs,
                                    int(capacity * 1.035)
                                )
                                break

                        planned_epochs = min(planned_epochs, desired)

                planned_epochs = min(
                    planned_epochs, epoch + max(0, available)
                )

            if epoch >= planned_epochs:
                break

            epoch_start = time.perf_counter()

            permutation = torch.randperm(len(x), device=d)[:total_samples]
            permutation = permutation.reshape(batches, batch_size)

            partners = torch.rand(
                batches, batch_size, device=d
            ).argsort(dim=1)

            schedule = torch.as_tensor(
                self._schedule(epoch, batches, planned_epochs, variant),
                device=d
            )

            running_loss.zero_()

            for j in range(batches):
                static_indices.copy_(permutation[j])
                static_partner.copy_(partners[j])
                settings.copy_(schedule[j])

                if not cuda:
                    lr = float(settings[0])
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    train_step()

                elif steps < 5:
                    train_step()

                else:
                    if not captured:
                        graph = torch.cuda.CUDAGraph()
                        torch.cuda.synchronize()
                        with torch.cuda.graph(
                            graph, stream=torch.cuda.current_stream()
                        ):
                            train_step()
                        captured = True

                    graph.replay()

                steps += 1

                if steps == 5:
                    with torch.no_grad():
                        torch._foreach_copy_(ema_tensors, source_tensors)
                elif steps > 5 and steps % 2 == 0:
                    with torch.no_grad():
                        rate = max(
                            0.010, min(1.0, 8.0 / (steps + 4.0))
                        )
                        torch._foreach_lerp_(
                            ema_tensors, source_tensors, rate
                        )

                if (j + 1) % 64 == 0:
                    if cuda:
                        torch.cuda.current_stream().synchronize()

                    if time.perf_counter() >= deadline - 5.0:
                        interrupted = True
                        break

            if cuda:
                torch.cuda.current_stream().synchronize()

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            actual_epochs = epoch + 1

            if not math.isfinite(float(running_loss)):
                raise FloatingPointError("Non-finite training loss")

            if interrupted:
                break

            if len(epoch_times) >= 2:
                recent = epoch_times[max(1, len(epoch_times) - 5):]
                estimated_epoch = sum(recent) / len(recent)
            elif estimated_epoch is None:
                estimated_epoch = epoch_time

        elapsed = time.perf_counter() - start

        if steps < 100:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        ema.requires_grad_(False)

        if graph is not None:
            graph.reset()

        del graph, optimizer, model, source_tensors, ema_tensors
        del parameters, train_step

        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        return ema, frontend, actual_epochs, elapsed, estimated_epoch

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
        total_weight = 0.0

        for model, frontend, weight in self.models:
            features = frontend.evaluation_features(wave)
            logits = model(features).float().reshape(
                n, views, self.classes
            )

            centered = logits - logits.mean(dim=-1, keepdim=True)
            scale = centered.square().mean(
                dim=-1, keepdim=True
            ).clamp_min(0.25).sqrt()

            normalized = centered / scale.pow(0.25)
            averaged = (
                normalized * self.view_weights[None, :, None]
            ).sum(dim=1)

            probabilities = (
                (logits / 1.15).softmax(dim=-1)
                * self.view_weights[None, :, None]
            ).sum(dim=1)

            scores = (
                0.80 * averaged
                + 0.20 * probabilities.clamp_min(1e-9).log()
            )

            if combined is None:
                combined = scores * weight
            else:
                combined = combined + scores * weight

            total_weight += weight

        return (combined / total_weight).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        d = self.device

        self.view_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.955, 1.045, 0.98, 1.02],
            device=d, dtype=torch.float32
        )
        self.view_shifts = torch.tensor(
            [0.0, -320.0, 320.0, 0.0, 0.0, 160.0, -160.0],
            device=d, dtype=torch.float32
        )
        self.view_weights = torch.tensor(
            [0.38, 0.12, 0.12, 0.115, 0.115, 0.075, 0.075],
            device=d, dtype=torch.float32
        )

        self.inference_graph = None
        self.inference_input = torch.zeros(
            (self.inference_batch, 16000),
            dtype=torch.int16, device=d
        )

        if d == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

            with torch.cuda.stream(stream):
                for _ in range(3):
                    wave = self.inference_input.float().mul_(1.0 / 32768.0)
                    self._predict_batch(wave)

                stream.synchronize()
                graph = torch.cuda.CUDAGraph()

                with torch.cuda.graph(graph, stream=stream):
                    wave = self.inference_input.float().mul_(1.0 / 32768.0)
                    self.inference_output = self._predict_batch(wave)

                graph.replay()
                stream.synchronize()

            torch.cuda.current_stream().wait_stream(stream)
            self.inference_graph = graph

        else:
            self._predict_batch(
                self.inference_input.float().mul_(1.0 / 32768.0)
            )

    def fit(self, X_train, y_train, seed):
        start = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.models = []
        self.inference_graph = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        cuda = self.device == "cuda"

        if cuda:
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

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

        deadline = start + 4110.0
        estimated_epoch = None
        targets = (150, 140, 135, 125)
        costs = (1.0, 1.28, 1.22, 1.14)

        if cuda:
            training_stream = torch.cuda.Stream()
            training_stream.wait_stream(torch.cuda.current_stream())

        for variant, target in enumerate(targets):
            remaining = deadline - time.perf_counter()

            if variant > 0:
                expected = estimated_epoch * (
                    costs[variant] / costs[variant - 1]
                )
                affordable = int(
                    (remaining - 12.0) / (expected * 1.06)
                )
                if affordable < 62:
                    break

                target = min(target, affordable)
                initial_estimate = expected
            else:
                initial_estimate = None

            arguments = (
                x, y, variant, int(seed) + 1009 * variant,
                target, deadline, 3 - variant, initial_estimate
            )

            if cuda:
                with torch.cuda.stream(training_stream):
                    result = self._train_one(*arguments)
                training_stream.synchronize()
                torch.cuda.current_stream().wait_stream(training_stream)
            else:
                result = self._train_one(*arguments)

            trained, frontend, epochs, elapsed, measured = result

            if not self.models or epochs >= 40:
                weight = min(1.0, max(0.45, epochs / 100.0))
                self.models.append((trained, frontend, weight))

            if measured is not None:
                estimated_epoch = measured
            else:
                estimated_epoch = elapsed / max(1, epochs)

            del result, arguments

            if time.perf_counter() >= deadline - 10.0:
                break

        del x, y

        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self._prepare_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        count = len(X)

        if count == 0:
            return np.empty(0, dtype=np.int64)

        batch_size = self.inference_batch
        predictions = torch.empty(
            count, dtype=torch.long, device=self.device
        )

        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            valid = end - start

            values = torch.as_tensor(
                np.ascontiguousarray(X[start:end], dtype=np.int16),
                device=self.device,
                dtype=torch.int16,
            )

            self.inference_input[:valid].copy_(values)

            if valid < batch_size:
                self.inference_input[valid:].zero_()

            if self.inference_graph is not None:
                self.inference_graph.replay()
                predictions[start:end].copy_(
                    self.inference_output[:valid]
                )
            else:
                wave = self.inference_input.float().mul_(1.0 / 32768.0)
                predictions[start:end].copy_(
                    self._predict_batch(wave)[:valid]
                )

        return predictions.cpu().numpy().astype(np.int64, copy=False)
