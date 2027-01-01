import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFeatures(nn.Module):
    def __init__(self, bands, hop, frames, win_length, preemphasis, cmn, mode):
        super().__init__()
        self.bands = bands
        self.hop = hop
        self.frames = frames
        self.win_length = win_length
        self.preemphasis = preemphasis
        self.cmn = cmn
        self.mode = mode
        self.channels = 1 if mode == 0 else 2
        self.nfft = 512
        self.length = (frames - 1) * hop + win_length

        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer(
            "positions",
            torch.arange(self.length, dtype=torch.float32)
            - (self.length - 1) * 0.5
        )
        self.register_buffer("sample_axis", torch.arange(self.length))
        self.register_buffer("time_axis", torch.arange(frames, dtype=torch.float32))
        self.register_buffer("freq_axis", torch.arange(bands, dtype=torch.float32))
        self.register_buffer(
            "freq_coord",
            torch.linspace(-1.0, 1.0, bands).reshape(1, bands, 1)
        )

        low = math.log1p(25.0 / 700.0)
        high = math.log1p(7900.0 / 700.0)
        edges = 700.0 * (torch.linspace(low, high, bands + 2).exp() - 1.0)
        hz = torch.arange(self.nfft // 2 + 1, dtype=torch.float32) * (
            16000.0 / self.nfft
        )
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters.t().contiguous())

        self.register_buffer(
            "test_speed",
            torch.tensor(
                [1.0, 1.0, 1.0, 0.950, 1.050, 0.982, 1.018],
                dtype=torch.float32
            )[:, None]
        )
        self.register_buffer(
            "test_shift",
            torch.tensor(
                [0.0, -480.0, 480.0, 0.0, 0.0, 210.0, -210.0],
                dtype=torch.float32
            )[:, None]
        )
        self.register_buffer(
            "test_weight",
            torch.tensor(
                [0.34, 0.13, 0.13, 0.105, 0.105, 0.095, 0.095],
                dtype=torch.float32
            )[:, None]
        )

    def resample(self, x, speed, shift):
        positions = self.positions[None, :] * speed + 7999.5 + shift
        floor = positions.floor()
        frac = positions - floor
        left = floor.long()
        a = x.gather(1, left.clamp(0, 15999))
        b = x.gather(1, (left + 1).clamp(0, 15999))
        return torch.lerp(a, b, frac) * (
            (positions >= 0.0) & (positions <= 15999.0)
        )

    def waveform_augmentation(self, x, intensity):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 16, device=d)

        speed_range = 0.24 if self.mode == 2 else 0.30
        speed = torch.exp((r[:, 0:1] - 0.5) * speed_range * intensity)
        speed = torch.where(r[:, 1:2] < 0.20, torch.ones_like(speed), speed)
        shift = (r[:, 2:3] - 0.5) * 3200.0 * intensity
        shift = torch.where(r[:, 1:2] < 0.20, shift.round(), shift)
        x = self.resample(x, speed, shift)

        delay = (r[:, 3:4] * 1150.0 + 80.0).long()
        indices = self.sample_axis[None, :] - delay
        echo = x.gather(1, indices.clamp_min(0)) * (indices >= 0)
        strength = (r[:, 4:5] * 0.51 - 0.20) * (
            r[:, 5:6] < 0.38 * intensity
        )
        x = x + strength * echo

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        white = torch.randn_like(x)
        colored = F.interpolate(
            torch.randn(n, 1, self.length // 8, device=d),
            size=self.length,
            mode="linear",
            align_corners=False
        ).squeeze(1)
        color = r[:, 6:7]
        noise = white * (1.0 - color) + colored * color
        amplitude = torch.exp(-0.11512925465 * (14.0 + 27.0 * r[:, 7:8]))
        amplitude = amplitude * (r[:, 8:9] < 0.70 * intensity)
        x = x + noise * (rms * amplitude)

        gain = torch.exp((r[:, 9:10] - 0.5) * 1.0)
        threshold = rms * (2.2 + 4.8 * r[:, 10:11])
        clipped = torch.maximum(torch.minimum(x, threshold), -threshold)
        x = torch.where(r[:, 11:12] < 0.055 * intensity, clipped, x)
        return x * gain

    def spectrogram(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1
        )
        frames = x.unfold(1, self.win_length, self.hop) * self.window
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2)
        peak = mel.amax(dim=(1, 2), keepdim=True).clamp_min(1e-10)
        logmel = torch.log(mel + peak * 1e-7 + 1e-12)
        centered = logmel - logmel.mean(dim=(1, 2), keepdim=True)
        z = centered - self.cmn * centered.mean(dim=2, keepdim=True)
        z = z * z.square().mean(dim=(1, 2), keepdim=True).clamp_min(0.04).rsqrt()

        if self.mode == 0:
            return z.unsqueeze(1)

        if self.mode == 1:
            contrast = logmel - logmel.mean(dim=2, keepdim=True)
            contrast = contrast * (
                contrast.square().mean(dim=2, keepdim=True) + 0.60
            ).rsqrt()
        elif self.mode == 2:
            smoothed = F.avg_pool1d(
                mel, kernel_size=25, stride=1, padding=12,
                count_include_pad=False
            )
            relative = mel / (smoothed + peak * 1e-5 + 1e-12)
            contrast = torch.log1p(3.0 * relative)
            contrast = contrast - contrast.mean(dim=(1, 2), keepdim=True)
            contrast = contrast * (
                contrast.square().mean(dim=(1, 2), keepdim=True) + 0.04
            ).rsqrt()
        else:
            local = F.avg_pool1d(
                logmel, kernel_size=17, stride=1, padding=8,
                count_include_pad=False
            )
            contrast = logmel - local
            contrast = contrast * (
                contrast.square().mean(dim=(1, 2), keepdim=True) + 0.15
            ).rsqrt()

        return torch.stack((z, contrast), dim=1)

    def masks(self, axis, batch, count, width, intensity):
        length = axis.numel()
        widths = torch.floor(
            torch.rand(batch, count, 1, device=axis.device)
            * (width * intensity + 1.0)
        )
        starts = torch.floor(
            torch.rand(batch, count, 1, device=axis.device)
            * (length - widths + 1)
        )
        pos = axis[None, None, :] - starts
        return ((pos >= 0) & (pos < widths)).any(1)

    def augment_spectrogram(self, z, intensity):
        n = z.shape[0]
        d = z.device
        r = torch.rand(n, 11, 1, device=d)
        center = (self.frames - 1) * 0.5
        scale = 1.0 + (r[:, 0] - 0.5) * 0.21 * intensity
        scale = torch.where(r[:, 1] < 0.17, torch.ones_like(scale), scale)
        t = (self.time_axis[None, :] - center) * scale + center

        bend = (r[:, 2] - 0.5) * (0.065 * self.frames) * intensity
        shape = 1.0 - ((self.time_axis[None, :] - center) / center).abs()
        t = (t + bend * shape).clamp(0, self.frames - 1)
        left = t.floor().long()
        frac = (t - left)[:, None, None, :]
        a = z.gather(
            3, left[:, None, None, :].expand(-1, self.channels, self.bands, -1)
        )
        b = z.gather(
            3,
            (left + 1).clamp_max(self.frames - 1)[:, None, None, :].expand(
                -1, self.channels, self.bands, -1
            )
        )
        z = torch.lerp(a, b, frac)

        slope = (r[:, 3:4] - 0.5) * 0.31 * intensity
        curve = (r[:, 4:5] - 0.5) * 0.24 * intensity
        equalization = slope * self.freq_coord + curve * (
            self.freq_coord.square() - 0.33333333
        )
        z = z + equalization[:, None, :, :]

        if self.mode in (1, 3):
            mean = z.mean(dim=3, keepdim=True)
            std = (
                (z - mean).square().mean(dim=3, keepdim=True) + 0.05
            ).sqrt()
            strength = (
                (r[:, 5:6] < 0.26 * intensity).float()
                * r[:, 6:7] * 0.38
            )[:, :, :, None]
            other_mean = mean.roll(1, 0)
            other_std = std.roll(1, 0)
            z = (z - mean) * (
                torch.lerp(std, other_std, strength) / std
            ) + torch.lerp(mean, other_mean, strength)

        tm = self.masks(
            self.time_axis, n, 2, max(1, self.frames // 9), intensity
        )
        fm = self.masks(
            self.freq_axis, n, 2, max(1, self.bands // 10), intensity
        )
        mask = tm[:, None, None, :] | fm[:, None, :, None]
        return z.masked_fill(mask, 0.0)

    def train_features(self, x, intensity):
        x = self.waveform_augmentation(x, intensity)
        return self.augment_spectrogram(self.spectrogram(x), intensity)

    def test_features(self, x):
        x = x.expand(self.test_speed.shape[0], -1)
        x = self.resample(x, self.test_speed, self.test_shift)
        return self.spectrogram(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.expand(F.silu(self.reduce(s))))


class FrequencyBias(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, bins, 1))

    def forward(self, x):
        return x + self.bias.to(x.dtype)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, se, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation(out_channels) if se else nn.Identity()
        if in_channels != out_channels or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip = nn.Identity()
        self.drop = drop

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            gate = torch.rand(
                y.shape[0], 1, 1, 1, device=y.device
            ) < keep
            y = y * gate.to(y.dtype) / keep
        return F.silu(self.skip(x) + y)


class AttentiveStatistics(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Conv1d(64, 1, 1)
        )

    def forward(self, x):
        temporal = x.mean(dim=2)
        scores = self.attention(temporal).float()
        weight = F.softmax(scores, dim=-1)
        weight = 0.72 * weight + 0.28 / x.shape[-1]
        weight = weight.unsqueeze(2)
        x = x.float()
        mean = (x * weight).sum(dim=-1).mean(dim=-1)
        second = (x.square() * weight).sum(dim=-1).mean(dim=-1)
        deviation = (second - mean.square()).clamp_min(1e-5).sqrt()
        return torch.cat((mean, deviation), dim=1)


class Statistics(nn.Module):
    def forward(self, x):
        x = x.float()
        mean = x.mean((2, 3))
        deviation = (
            x.square().mean((2, 3)) - mean.square()
        ).clamp_min(1e-5).sqrt()
        return torch.cat((mean, deviation), dim=1)


class SpeechNet(nn.Module):
    def __init__(
        self, bands, input_channels, widths, depths, classes, dropout,
        temporal, attentive, drop_path
    ):
        super().__init__()
        w = widths[0]
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, w, 5, stride=(2, 2), padding=2, bias=False
            ),
            nn.BatchNorm2d(w),
            nn.SiLU(),
            FrequencyBias(w, (bands + 1) // 2)
        )
        bins = (bands + 1) // 2
        previous = w
        layers = []
        strides = [(1, 1), (2, 1), (2, 2), (2, 1 if temporal else 2)]
        total = sum(depths)
        index = 0
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = strides[stage] if block == 0 else (1, 1)
                layers.append(
                    ResidualBlock(
                        previous, width, stride,
                        se=stage >= 1,
                        drop=drop_path * index / max(1, total - 1)
                    )
                )
                previous = width
                index += 1
                if stride[0] == 2:
                    bins = (bins + 1) // 2
            if stage in (1, 2):
                layers.append(FrequencyBias(width, bins))

        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(previous, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )
        self.pool = AttentiveStatistics(256) if attentive else Statistics()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(512, classes)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.65)
            elif isinstance(m, SqueezeExcitation):
                nn.init.zeros_(m.expand.weight)
                nn.init.constant_(m.expand.bias, 1.0)
            elif isinstance(m, AttentiveStatistics):
                nn.init.zeros_(m.attention[-1].weight)
                nn.init.zeros_(m.attention[-1].bias)

    def forward(self, x):
        x = self.head(self.body(self.stem(x)))
        return self.classifier(self.dropout(self.pool(x)))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.ensemble_weights = []
        self.graph = None

    def _configuration(self, index):
        configs = [
            (
                (80, 125, 144, 400, 0.90, 0.45, 0),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.20, 0.0030, 118, False, False, 0.070, 0.43
            ),
            (
                (64, 160, 112, 480, 0.97, 0.65, 1),
                (32, 64, 128, 224),
                (2, 3, 3, 2),
                0.20, 0.0028, 120, True, True, 0.075, 0.34
            ),
            (
                (96, 128, 140, 512, 0.70, 0.30, 2),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.22, 0.0029, 112, False, True, 0.070, 0.40
            ),
            (
                (72, 144, 128, 352, 0.95, 0.55, 3),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.20, 0.0029, 112, True, False, 0.065, 0.35
            )
        ]
        return configs[index]

    def _train_one(self, x, y, index, deadline):
        (
            feature_args, widths, depths, dropout, peak_lr, epochs,
            temporal, attentive, drop_path, mix_probability
        ) = self._configuration(index)

        frontend = AudioFeatures(*feature_args).to(self.device)

        def make_model():
            return SpeechNet(
                frontend.bands, frontend.channels, widths, depths,
                self.classes, dropout, temporal, attentive, drop_path
            ).to(device=self.device, memory_format=torch.channels_last)

        model = make_model()
        ema = make_model()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        decay = []
        no_decay = []
        for name, p in model.named_parameters():
            if p.ndim >= 2 and not name.endswith("bias"):
                decay.append(p)
            else:
                no_decay.append(p)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0}
            ],
            lr=peak_lr,
            betas=(0.9, 0.99),
            eps=1e-8,
            fused=self.cuda
        )

        source_params = list(model.parameters())
        target_params = list(ema.parameters())
        source_buffers = [b for b in model.buffers() if b.is_floating_point()]
        target_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        batch = 256 if self.cuda else 64
        n = x.shape[0]
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = epochs * steps_per_epoch
        onehot = F.one_hot(y, num_classes=self.classes).float()
        start = time.monotonic()
        duration = max(1.0, deadline - start)

        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        intensity = torch.ones((), device=self.device)
        mix_rate = torch.full((), mix_probability, device=self.device)
        smoothing = torch.full((), 0.025, device=self.device)
        controls = torch.empty(3, device=self.device)
        control_host = torch.empty(
            3, dtype=torch.float32, pin_memory=self.cuda
        )

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                audio = x.index_select(0, static_idx).float().mul_(1.0 / 32768.0)
                features = frontend.train_features(audio, intensity)
                targets = onehot.index_select(0, static_idx)

                mix = 0.5 * torch.rand(
                    batch, 1, device=self.device
                ).pow(2.5)
                mix = mix * (
                    torch.rand(batch, 1, device=self.device) < mix_rate
                )
                features = torch.lerp(
                    features, features.roll(1, 0), mix[:, :, None, None]
                )
                targets = torch.lerp(targets, targets.roll(1, 0), mix)
                targets = targets * (1.0 - smoothing) + smoothing / self.classes
                features = features.contiguous(memory_format=torch.channels_last)

            with torch.autocast(
                device_type=self.device,
                dtype=torch.bfloat16,
                enabled=self.cuda
            ):
                logits = model(features)
                loss = -(targets * F.log_softmax(
                    logits.float(), dim=1
                )).sum(1).mean()
            loss.backward()
            return loss.detach()

        step = 0
        clock_progress = 0.0
        last_progress = 0.0
        done = False
        train_graph = None
        captured_loss = None
        stream = torch.cuda.Stream() if self.cuda else None
        if self.cuda:
            stream.wait_stream(torch.cuda.current_stream())

        order = torch.randperm(n, device=self.device)
        extra = steps_per_epoch * batch - n
        if extra:
            order = torch.cat((order, order[:extra]))

        def run_training():
            nonlocal step, clock_progress, last_progress, done
            nonlocal train_graph, captured_loss, order
            loss = None
            for epoch in range(epochs):
                if epoch:
                    order = torch.randperm(n, device=self.device)
                    if extra:
                        order = torch.cat((order, order[:extra]))

                for idx in order.split(batch):
                    if step % 24 == 0:
                        if self.cuda:
                            torch.cuda.current_stream().synchronize()
                        now = time.monotonic()
                        clock_progress = (now - start) / duration
                        if now >= deadline:
                            done = True
                            break

                        p = min(1.0, max(step / total_steps, clock_progress))
                        late = max(0.0, min(1.0, (p - 0.80) / 0.18))
                        aug = 1.0 - 0.38 * late
                        mix = mix_probability * max(
                            0.0, min(1.0, (0.90 - p) / 0.13)
                        )
                        smooth = 0.025 - 0.017 * late
                        control_host[0] = aug
                        control_host[1] = mix
                        control_host[2] = smooth
                        controls.copy_(control_host, non_blocking=self.cuda)
                        intensity.copy_(controls[0])
                        mix_rate.copy_(controls[1])
                        smoothing.copy_(controls[2])

                    progress = min(
                        1.0, max(last_progress, step / total_steps, clock_progress)
                    )
                    last_progress = progress
                    warmup = 0.055
                    if progress < warmup:
                        multiplier = 0.05 + 0.95 * progress / warmup
                    else:
                        phase = (progress - warmup) / (1.0 - warmup)
                        multiplier = 0.008 + 0.992 * 0.5 * (
                            1.0 + math.cos(math.pi * phase)
                        )

                    lr = peak_lr * multiplier
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                    static_idx.copy_(idx)
                    if self.cuda and step == 8:
                        train_graph = torch.cuda.CUDAGraph()
                        optimizer.zero_grad(set_to_none=True)
                        with torch.cuda.graph(train_graph, stream=stream):
                            captured_loss = forward_backward()
                        train_graph.replay()
                        loss = captured_loss
                    elif train_graph is not None:
                        train_graph.replay()
                        loss = captured_loss
                    else:
                        loss = forward_backward()

                    optimizer.step()

                    if step % 4 == 0:
                        with torch.no_grad():
                            coefficient = max(0.014, 4.0 / (step + 4.0))
                            torch._foreach_lerp_(
                                target_params, source_params, coefficient
                            )
                            torch._foreach_lerp_(
                                target_buffers, source_buffers, coefficient
                            )
                    step += 1

                if done:
                    break
                if loss is not None and not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite training loss")

            if loss is not None and not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")

        if self.cuda:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run_training()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            run_training()

        if step == 0:
            raise RuntimeError("Training time exhausted before the first update")

        train_graph = None
        captured_loss = None
        optimizer.zero_grad(set_to_none=True)

        ema.eval()
        frontend.eval()
        trained_epochs = step / steps_per_epoch
        weight = min(1.0, max(0.30, trained_epochs / 55.0))
        self.models.append(ema)
        self.frontends.append(frontend)
        self.ensemble_weights.append(weight)
        return time.monotonic() - start

    @torch.no_grad()
    def _infer_one(self, pcm):
        audio = pcm.float().mul(1.0 / 32768.0)
        output = None
        for frontend, model, weight in zip(
            self.frontends, self.models, self.ensemble_weights
        ):
            z = frontend.test_features(audio)
            z = z.contiguous(memory_format=torch.channels_last)
            logits = model(z).float()
            logits = (logits * frontend.test_weight).sum(dim=0)
            logits = logits - logits.mean()
            scale = logits.square().mean().clamp_min(0.25).sqrt()
            logits = logits * (weight / scale.pow(0.35))
            output = logits if output is None else output + logits
        return output.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        self.static_input = torch.zeros(
            (1, 16000), dtype=torch.int16, device=self.device
        )
        if not self.cuda:
            return

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._infer_one(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_label = self._infer_one(self.static_input)
        self.graph = graph
        self.graph.replay()
        torch.cuda.synchronize()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "cpu"
        self.models = []
        self.frontends = []
        self.ensemble_weights = []
        self.graph = None

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.875)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(
            np.asarray(X_train, dtype=np.int16), device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        self.classes = 35

        training_end = start + 4070.0
        first_end = min(training_end, start + 1770.0)
        first_duration = self._train_one(x, y, 0, first_end)

        if self.cuda:
            torch.cuda.empty_cache()

        now = time.monotonic()
        remaining = training_end - now
        if remaining > max(120.0, first_duration * 0.35):
            if remaining >= first_duration * 1.60:
                second_end = min(
                    training_end,
                    now + max(remaining * 0.49, first_duration * 1.08)
                )
            else:
                second_end = training_end
            second_duration = self._train_one(x, y, 1, second_end)

            if self.cuda:
                torch.cuda.empty_cache()

            now = time.monotonic()
            remaining = training_end - now
            reference = min(first_duration, second_duration)
            if remaining > max(180.0, 0.48 * reference):
                if remaining > 1.85 * reference:
                    third_end = now + remaining * 0.53
                else:
                    third_end = training_end
                third_duration = self._train_one(x, y, 2, third_end)

                if self.cuda:
                    torch.cuda.empty_cache()

                now = time.monotonic()
                remaining = training_end - now
                if remaining > max(
                    200.0, 0.58 * min(reference, third_duration)
                ):
                    self._train_one(x, y, 3, training_end)

        del x, y
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False

        self._prepare_inference()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X, dtype=np.int16)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if not X.flags.c_contiguous:
            X = np.ascontiguousarray(X)

        labels = torch.empty(n, device=self.device, dtype=torch.int64)
        for start in range(0, n, 512):
            chunk = torch.as_tensor(X[start:start + 512], device=self.device)
            for j in range(chunk.shape[0]):
                if self.graph is not None:
                    self.static_input.copy_(chunk[j:j + 1])
                    self.graph.replay()
                    labels[start + j].copy_(self.static_label)
                else:
                    labels[start + j] = self._infer_one(chunk[j:j + 1])
        return labels.cpu().numpy()
