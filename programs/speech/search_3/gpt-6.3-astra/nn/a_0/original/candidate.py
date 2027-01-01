import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFeatures(nn.Module):
    def __init__(self, bands, hop, frames, window, emphasis, cmn, contrast):
        super().__init__()
        self.bands = bands
        self.hop = hop
        self.frames = frames
        self.window_size = window
        self.emphasis = emphasis
        self.cmn = cmn
        self.contrast = contrast
        self.length = (frames - 1) * hop + window
        self.nfft = 512

        self.register_buffer("window", torch.hann_window(window))
        self.register_buffer(
            "positions",
            torch.arange(self.length, dtype=torch.float32)
            - 0.5 * (self.length - 1)
        )
        self.register_buffer(
            "samples", torch.arange(self.length, dtype=torch.long)
        )
        self.register_buffer(
            "times", torch.arange(frames, dtype=torch.float32)
        )
        self.register_buffer(
            "frequencies", torch.arange(bands, dtype=torch.float32)
        )

        low = math.log1p(25.0 / 700.0)
        high = math.log1p(7900.0 / 700.0)
        edges = 700.0 * (torch.linspace(low, high, bands + 2).exp() - 1.0)
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters.t().contiguous())

        speeds = [1.0, 1.0, 1.0, 0.947, 1.053, 0.975, 1.025, 1.0]
        shifts = [0.0, -443.0, 443.0, 0.0, 0.0, 227.0, -227.0, 79.0]
        weights = [0.30, 0.12, 0.12, 0.105, 0.105, 0.085, 0.085, 0.08]
        self.register_buffer("test_speed", torch.tensor(speeds)[:, None])
        self.register_buffer("test_shift", torch.tensor(shifts)[:, None])
        self.register_buffer("test_weights", torch.tensor(weights)[:, None])

    def resample(self, x, speed, shift):
        pos = self.positions[None] * speed + (7999.5 + shift)
        floor = pos.floor()
        frac = pos - floor
        left = floor.long()
        a = x.gather(1, left.clamp(0, 15999))
        b = x.gather(1, (left + 1).clamp(0, 15999))
        return torch.lerp(a, b, frac) * ((pos >= 0.0) & (pos <= 15999.0))

    def waveform_augmentation(self, x, backgrounds, strength):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 18, device=d)

        speed = torch.exp((r[:, 0:1] - 0.5) * (0.22 + 0.10 * strength))
        speed = torch.where(r[:, 1:2] < 0.20, 1.0, speed)
        shift = ((r[:, 2:3] - 0.5) * (2050.0 + 1200.0 * strength)).round()
        x = self.resample(x, speed, shift)

        delay = (r[:, 3:4] * 1150.0 + 65.0).long()
        idx = self.samples[None] - delay
        echo = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        gain = (r[:, 4:5] * 0.49 - 0.19) * (r[:, 5:6] < 0.38)
        x = x + gain * echo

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
        snr = 16.0 + 26.0 * r[:, 7:8] + 5.0 * (1.0 - strength)
        scale = torch.exp(-0.11512925465 * snr)
        scale = scale * (r[:, 8:9] < 0.58)
        x = x + noise * (rms * scale)

        offset = (r[:, 9:10] * 3998.0).long()
        index = (self.samples[None] + offset).remainder(3998)
        index = torch.minimum(index, 3998 - index)
        background = backgrounds.gather(1, index)
        bg_snr = 17.0 + 20.0 * r[:, 10:11] + 4.0 * (1.0 - strength)
        bg_scale = torch.exp(-0.11512925465 * bg_snr)
        bg_scale = bg_scale * (r[:, 11:12] < 0.36)
        x = x + background * (rms * bg_scale)

        drive = (0.3 + 1.8 * r[:, 12:13]) / (rms * 5.0 + 1e-5)
        distorted = torch.tanh(x * drive) / drive
        distortion = (r[:, 13:14] < 0.13) * r[:, 14:15] * 0.65
        return torch.lerp(x, distorted, distortion)

    def spectrogram(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.emphasis * x[:, :-1]), dim=1
        )
        frames = x.unfold(1, self.window_size, self.hop) * self.window
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = (power @ self.filters).transpose(1, 2)
        peak = mel.amax((1, 2), keepdim=True).clamp_min(1e-10)
        z = torch.log(mel + peak * 1e-7 + 1e-12)
        z = z - z.mean((1, 2), keepdim=True)
        z = z - self.cmn * z.mean(2, keepdim=True)
        z = z * z.square().mean((1, 2), keepdim=True).clamp_min(0.04).rsqrt()

        if self.contrast:
            local = F.avg_pool1d(
                z, kernel_size=21, stride=1, padding=10, count_include_pad=False
            )
            detail = z - local
            detail = detail * detail.square().mean(
                (1, 2), keepdim=True
            ).clamp_min(0.09).rsqrt()
            return torch.stack((z, detail), dim=1)
        return z.unsqueeze(1)

    def masks(self, axis, n, count, width, strength):
        length = axis.numel()
        r = torch.rand(n, count, 2, device=axis.device)
        widths = torch.floor(r[:, :, :1] * (width * (0.65 + 0.35 * strength) + 1))
        starts = torch.floor(r[:, :, 1:] * (length - widths + 1))
        p = axis[None, None] - starts
        return ((p >= 0) & (p < widths)).any(1)

    def augment_spectrogram(self, z, strength):
        n, c, f, t = z.shape
        d = z.device
        r = torch.rand(n, 8, 1, device=d)

        center = 0.5 * (t - 1)
        scale = 1.0 + (r[:, 0] - 0.5) * (0.15 + 0.08 * strength)
        axis = self.times[None] - center
        bend = (r[:, 1] - 0.5) * 0.085 * t
        positions = axis * scale + center + bend * (1.0 - (axis / center).square())
        positions = positions.clamp(0, t - 1)
        left = positions.floor().long()
        frac = (positions - left)[:, None, None]
        a = z.gather(3, left[:, None, None].expand(-1, c, f, -1))
        b = z.gather(
            3, (left + 1).clamp_max(t - 1)[:, None, None].expand(-1, c, f, -1)
        )
        z = torch.lerp(a, b, frac)

        slope = (r[:, 2] - 0.5) * 0.52
        freq = self.frequencies[None] / (f - 1) - 0.5
        tilt = (slope * freq)[:, None, :, None]
        equalizer = F.interpolate(
            torch.randn(n, 1, 7, device=d),
            size=f,
            mode="linear",
            align_corners=True
        )
        equalizer = equalizer[:, :, :, None] * (0.055 + 0.055 * strength)
        if self.contrast:
            main = z[:, :1] + tilt + equalizer
            z = torch.cat((main, z[:, 1:]), dim=1)
        else:
            z = z + tilt + equalizer

        tm = self.masks(self.times, n, 2, max(1, t // 9), strength)
        fm = self.masks(self.frequencies, n, 2, max(1, f // 10), strength)
        mask = tm[:, None, None, :] | fm[:, None, :, None]
        return z.masked_fill(mask, 0.0)

    def train_features(self, x, backgrounds, strength):
        x = self.waveform_augmentation(x, backgrounds, strength)
        return self.augment_spectrogram(self.spectrogram(x), strength)

    def test_features(self, x):
        x = x.expand(self.test_speed.shape[0], -1)
        x = self.resample(x, self.test_speed, self.test_shift)
        return self.spectrogram(x)


class FrequencyBias(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, bins, 1))

    def forward(self, x):
        return x + self.bias.to(x.dtype)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        pooled = x.mean((2, 3), keepdim=True)
        gate = self.expand(F.silu(self.reduce(pooled)))
        return x * gate.sigmoid()


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride, se, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = SqueezeExcitation(outgoing) if se else nn.Identity()
        self.drop = drop

        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            gate = torch.rand(y.shape[0], 1, 1, 1, device=y.device) < keep
            y = y * gate.to(y.dtype) / keep
        return F.silu(self.skip(x) + y)


class StatisticsPool(nn.Module):
    def __init__(self, channels, attentive):
        super().__init__()
        self.attentive = attentive
        if attentive:
            self.attention = nn.Sequential(
                nn.Conv2d(channels, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1)
            )

    def forward(self, x):
        if self.attentive:
            score = self.attention(x).float().flatten(2)
            weight = 0.65 * score.softmax(-1) + 0.35 / score.shape[-1]
            h = x.float().flatten(2)
            mean = (h * weight).sum(-1)
            second = (h.square() * weight).sum(-1)
        else:
            h = x.float()
            mean = h.mean((2, 3))
            second = h.square().mean((2, 3))
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return torch.cat((mean, std), dim=1)


class SpeechNet(nn.Module):
    def __init__(
        self, bands, inputs, widths, depths, classes, dropout, attentive, time_stride
    ):
        super().__init__()
        width = widths[0]
        bins = (bands + 1) // 2
        self.stem = nn.Sequential(
            nn.Conv2d(inputs, width, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            FrequencyBias(width, bins)
        )

        previous = width
        layers = []
        strides = [(1, 1), (2, 1), (2, 2), (2, time_stride)]
        total = sum(depths)
        index = 0

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = strides[stage] if block == 0 else (1, 1)
                layers.append(
                    ResidualBlock(
                        previous,
                        width,
                        stride,
                        stage >= 1,
                        0.075 * index / max(1, total - 1)
                    )
                )
                previous = width
                if stride[0] == 2:
                    bins = (bins + 1) // 2
                index += 1
            if stage in (1, 2):
                layers.append(FrequencyBias(width, bins))

        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(previous, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )
        self.pool = StatisticsPool(256, attentive)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(512, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.65)
            elif isinstance(m, SqueezeExcitation):
                nn.init.zeros_(m.expand.weight)
                nn.init.constant_(m.expand.bias, 1.0)

        if attentive:
            nn.init.zeros_(self.pool.attention[-1].weight)
            nn.init.zeros_(self.pool.attention[-1].bias)

    def forward(self, x):
        x = self.head(self.body(self.stem(x)))
        return self.classifier(self.dropout(self.pool(x)))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.model_weights = []
        self.graph = None

    def _configuration(self, index):
        configs = [
            (
                (80, 125, 144, 400, 0.90, 0.45, False),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.20, False, 2, 0.0030, 126, 0.43
            ),
            (
                (64, 160, 112, 480, 0.97, 0.70, True),
                (32, 64, 128, 224),
                (2, 3, 3, 2),
                0.20, True, 2, 0.0028, 132, 0.34
            ),
            (
                (96, 128, 140, 512, 0.65, 0.30, False),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.22, True, 2, 0.0028, 124, 0.42
            ),
            (
                (72, 100, 176, 320, 0.96, 0.55, False),
                (32, 64, 112, 192),
                (2, 2, 3, 2),
                0.20, False, 2, 0.0029, 124, 0.38
            ),
            (
                (80, 150, 120, 448, 0.82, 0.60, True),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.20, True, 1, 0.0027, 122, 0.36
            )
        ]
        return configs[index]

    @torch.no_grad()
    def _extract_backgrounds(self, x):
        result = torch.empty(
            len(x), 2000, device=self.device, dtype=torch.float16
        )
        for start in range(0, len(x), 1024):
            audio = x[start:start + 1024].float().mul_(1.0 / 32768.0)
            n = audio.shape[0]
            chunks = audio.unfold(1, 2000, 1000)
            energies = chunks.square().mean(-1)
            whole = audio.square().mean(-1, keepdim=True)
            valid = (energies > 2e-9) & (energies < whole * 0.02)
            chosen = energies.masked_fill(~valid, 1e5).argmin(-1)
            rows = torch.arange(n, device=self.device)
            bg = chunks[rows, chosen]
            bg = bg - bg.mean(1, keepdim=True)
            bg = bg * bg.square().mean(1, keepdim=True).clamp_min(1e-9).rsqrt()
            bg = bg.clamp(-6.0, 6.0) * valid.any(-1, keepdim=True)
            result[start:start + n].copy_(bg)
        return result

    def _train_one(self, x, y, backgrounds, index, deadline):
        started = time.monotonic()
        config = self._configuration(index)
        (
            feature_args, widths, depths, dropout, attentive, time_stride,
            peak_lr, epochs, mix_probability
        ) = config
        frontend = AudioFeatures(*feature_args).to(self.device)
        inputs = 2 if feature_args[-1] else 1
        model_args = (
            feature_args[0], inputs, widths, depths, self.classes,
            dropout, attentive, time_stride
        )
        model = SpeechNet(*model_args).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = SpeechNet(*model_args).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        decay = []
        no_decay = []
        for name, parameter in model.named_parameters():
            if parameter.ndim >= 2 and not name.endswith("bias"):
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        lr_tensor = torch.tensor(peak_lr * 0.05, device=self.device)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0}
            ],
            lr=lr_tensor if self.cuda else peak_lr * 0.05,
            betas=(0.9, 0.99),
            eps=1e-8,
            fused=self.cuda,
            capturable=self.cuda
        )

        source = list(model.parameters())
        target = list(ema.parameters())
        source.extend(b for b in model.buffers() if b.is_floating_point())
        target.extend(b for b in ema.buffers() if b.is_floating_point())

        batch = 256 if self.cuda else 64
        n = len(x)
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = steps_per_epoch * epochs
        onehot = F.one_hot(y, num_classes=self.classes).float()
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        static_idx.copy_(torch.arange(batch, device=self.device).remainder(n))
        mix_control = torch.tensor(mix_probability, device=self.device)
        smoothing = torch.tensor(0.022, device=self.device)
        strength = torch.ones((), device=self.device)

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                audio = x.index_select(0, static_idx).float().mul_(1.0 / 32768.0)
                bg = backgrounds.index_select(0, static_idx.roll(37)).float()
                features = frontend.train_features(audio, bg, strength)
                labels = onehot.index_select(0, static_idx)
                random = torch.rand(batch, 2, device=self.device)
                mix = 0.5 * random[:, :1].pow(2.6)
                mix = mix * (random[:, 1:] < mix_control)
                features = torch.lerp(
                    features, features.roll(1, 0), mix[:, :, None, None]
                )
                labels = torch.lerp(labels, labels.roll(1, 0), mix)
                labels = labels * (1.0 - smoothing) + smoothing / self.classes
                features = features.contiguous(memory_format=torch.channels_last)

            with torch.autocast(
                device_type=self.device,
                dtype=torch.bfloat16,
                enabled=self.cuda,
                cache_enabled=False
            ):
                logits = model(features)
            loss = -(labels * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()
            optimizer.step()
            return loss.detach()

        graph = None
        step = 0
        loss = None
        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    static_idx.copy_(torch.randint(n, (batch,), device=self.device))
                    loss = train_step()
                    step += 1
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            with torch.no_grad():
                torch._foreach_copy_(target, source)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured_loss = train_step()
            torch.cuda.synchronize()

        schedule_start = time.monotonic()
        duration = max(1.0, deadline - schedule_start)
        clock_progress = 0.0
        progress = 0.0
        previous_time = schedule_start
        seconds_per_step = 0.0
        last_clock_step = step
        control_interval = 16
        stopped = False

        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            extra = steps_per_epoch * batch - n
            if extra:
                repeat = (extra + n - 1) // n
                order = torch.cat((order, order.repeat(repeat)[:extra]))

            for idx in order.split(batch):
                if step >= total_steps:
                    stopped = True
                    break

                if step % control_interval == 0 or step == 5:
                    if self.cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline - 1.0:
                        stopped = True
                        break

                    elapsed_steps = step - last_clock_step
                    if elapsed_steps > 0:
                        observed = (now - previous_time) / elapsed_steps
                        if seconds_per_step == 0.0:
                            seconds_per_step = observed
                        else:
                            seconds_per_step = (
                                0.90 * seconds_per_step + 0.10 * observed
                            )
                    previous_time = now
                    last_clock_step = step
                    clock_progress = (now - schedule_start) / duration

                    progress = min(
                        1.0, max(progress, step / total_steps, clock_progress)
                    )
                    warmup = 0.05
                    if progress < warmup:
                        multiplier = 0.05 + 0.95 * progress / warmup
                    else:
                        phase = (progress - warmup) / (1.0 - warmup)
                        multiplier = 0.006 + 0.994 * (
                            0.5 + 0.5 * math.cos(math.pi * phase)
                        )

                    lr = peak_lr * multiplier

                    if self.cuda:
                        lr_tensor.fill_(lr)
                    else:
                        for group in optimizer.param_groups:
                            group["lr"] = lr

                    fade = min(1.0, max(0.0, (progress - 0.76) / 0.16))
                    mix_control.fill_(mix_probability * (1.0 - fade))
                    smoothing.fill_(0.022 - 0.017 * fade)
                    strength.fill_(1.0 - 0.70 * fade)

                static_idx.copy_(idx)
                if graph is not None:
                    graph.replay()
                    loss = captured_loss
                else:
                    loss = train_step()

                step += 1
                if step % 8 == 0:
                    coefficient = max(0.022, 8.0 / (step + 8.0))
                    with torch.no_grad():
                        torch._foreach_lerp_(target, source, coefficient)

            if stopped:
                break
            if loss is not None and not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")

        if self.cuda:
            torch.cuda.synchronize()

        if step == 0 or loss is None:
            raise RuntimeError("Training time exhausted before the first update")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss")

        if step < 8:
            with torch.no_grad():
                torch._foreach_copy_(target, source)

        del graph
        ema.eval()
        frontend.eval()
        self.models.append(ema)
        self.frontends.append(frontend)
        completed_epochs = step / steps_per_epoch
        self.model_weights.append(min(1.0, max(0.3, completed_epochs / 75.0)))
        elapsed = time.monotonic() - started
        return elapsed, completed_epochs

    @torch.no_grad()
    def _infer_one(self, pcm):
        audio = pcm.float().mul(1.0 / 32768.0)
        output = None
        for frontend, model, weight in zip(
            self.frontends, self.models, self.model_weights
        ):
            z = frontend.test_features(audio)
            z = z.contiguous(memory_format=torch.channels_last)
            logits = model(z).float()
            logits = (logits * frontend.test_weights).sum(0)
            logits = logits * weight
            output = logits if output is None else output + logits
        return output.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        self.static_input = torch.zeros(
            (1, 16000), device=self.device, dtype=torch.int16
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
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "cpu"
        self.models = []
        self.frontends = []
        self.model_weights = []
        self.graph = None

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.int16), device=self.device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64), device=self.device
        )
        self.classes = int(y.max().item()) + 1
        backgrounds = self._extract_backgrounds(x)
        if self.cuda:
            torch.cuda.synchronize()

        training_end = started + 4090.0
        first_end = min(training_end, started + 1840.0)
        elapsed, trained_epochs = self._train_one(
            x, y, backgrounds, 0, first_end
        )

        epoch_costs = [elapsed / max(1.0, trained_epochs)]
        relative_costs = [1.0, 0.94, 1.13, 1.08, 1.19]

        for index in range(1, 5):
            now = time.monotonic()
            remaining = training_end - now
            base_cost = float(np.median(epoch_costs))
            expected_cost = base_cost * relative_costs[index]
            min_epochs = 57.0 if index == 1 else 68.0

            if remaining < max(100.0, min_epochs * expected_cost):
                break

            available = 5 - index
            planned = 1
            for count in range(2, available + 1):
                costs = sum(relative_costs[index:index + count])
                required = base_cost * costs * 96.0
                if remaining >= required:
                    planned = count
                else:
                    break

            if planned == 1:
                deadline = training_end
            else:
                costs = sum(relative_costs[index:index + planned])
                fraction = relative_costs[index] / costs
                deadline = min(training_end, now + remaining * fraction)

            elapsed, trained_epochs = self._train_one(
                x, y, backgrounds, index, deadline
            )
            epoch_costs.append(
                elapsed / max(1.0, trained_epochs) / relative_costs[index]
            )

        del x, y, backgrounds
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self._prepare_inference()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.int16)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        labels = torch.empty(n, dtype=torch.int64, device=self.device)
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
