import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFeatures(nn.Module):
    def __init__(self, bands, hop, frames, window, preemphasis, cmn, mode):
        super().__init__()
        self.bands = bands
        self.hop = hop
        self.frames = frames
        self.window_size = window
        self.preemphasis = preemphasis
        self.cmn = cmn
        self.mode = mode
        self.channels = 2 if mode in (2, 3) else 1
        self.length = (frames - 1) * hop + window

        self.register_buffer("window", torch.hann_window(window))
        short = window // 2
        self.register_buffer(
            "short_window",
            F.pad(torch.hann_window(short), ((window - short) // 2,
                                             window - short - (window - short) // 2))
        )
        self.register_buffer(
            "positions",
            torch.arange(self.length, dtype=torch.float32) - (self.length - 1) / 2
        )
        self.register_buffer("samples", torch.arange(self.length))
        self.register_buffer("time_axis", torch.arange(frames, dtype=torch.float32))
        self.register_buffer("freq_axis", torch.arange(bands, dtype=torch.float32))

        low = math.log1p(25.0 / 700.0)
        high = math.log1p(7950.0 / 700.0)
        edges = 700.0 * (torch.linspace(low, high, bands + 2).exp() - 1.0)
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters.t().contiguous())

        self.register_buffer(
            "test_speed",
            torch.tensor([1.0, 1.0, 1.0, 0.950, 1.050, 0.975, 1.025])[:, None]
        )
        self.register_buffer(
            "test_shift",
            torch.tensor([0.0, -573.0, 573.0, 0.0, 0.0, 301.0, -301.0])[:, None]
        )
        self.register_buffer(
            "test_weight",
            torch.tensor([0.32, 0.14, 0.14, 0.115, 0.115, 0.085, 0.085])[:, None]
        )

    def resample(self, x, speed, shift):
        p = self.positions[None] * speed + 7999.5 + shift
        left = p.floor()
        frac = p - left
        left = left.long()
        a = x.gather(1, left.clamp(0, 15999))
        b = x.gather(1, (left + 1).clamp(0, 15999))
        return torch.lerp(a, b, frac) * ((p >= 0) & (p <= 15999))

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 16, device=d)
        speed_range = 0.28 if self.mode != 1 else 0.32
        speed = ((r[:, 0:1] - 0.5) * speed_range * (0.65 + 0.35 * strength)).exp()
        speed = torch.where(r[:, 1:2] < 0.18, 1.0, speed)
        shift = (r[:, 2:3] - 0.5) * (1950.0 + 1350.0 * strength)
        x = self.resample(x, speed, shift)

        delay = (r[:, 3:4] * 1060 + 75).long()
        idx = self.samples[None] - delay
        echo = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        gain = (r[:, 4:5] * 0.46 - 0.17) * (r[:, 5:6] < 0.38 * strength)
        x = x + gain * echo

        delay2 = delay + (r[:, 6:7] * 1470 + 120).long()
        idx = self.samples[None] - delay2
        echo = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        x = x + echo * gain * (r[:, 7:8] * 1.15 - 0.50)

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        white = torch.randn_like(x)
        colored = F.interpolate(
            torch.randn(n, 1, self.length // 8, device=d),
            size=self.length,
            mode="linear",
            align_corners=False
        ).squeeze(1)
        color = r[:, 8:9]
        noise = white * (1.0 - color) + colored * color
        snr = 14.0 + 27.0 * r[:, 9:10] + 7.0 * (1.0 - strength)
        amplitude = (-0.11512925465 * snr).exp()
        amplitude = amplitude * (r[:, 10:11] < 0.47 + 0.28 * strength)
        x = x + noise * (amplitude * rms)

        threshold = rms * (3.5 + 5.0 * r[:, 11:12])
        clipped = torch.maximum(torch.minimum(x, threshold), -threshold)
        return torch.where(r[:, 12:13] < 0.075 * strength, clipped, x)

    def log_mel(self, frames, window):
        spectrum = torch.fft.rfft(frames * window, n=512, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = (power @ self.filters).transpose(1, 2)
        peak = mel.amax((1, 2), keepdim=True).clamp_min(1e-10)
        return torch.log(mel + peak * 1e-7 + 1e-12)

    def normalize(self, z, cmn):
        z = z - z.mean((1, 2), keepdim=True)
        z = z - cmn * z.mean(2, keepdim=True)
        return z * z.square().mean((1, 2), keepdim=True).clamp_min(0.04).rsqrt()

    def spectrogram(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1
        )
        frames = x.unfold(1, self.window_size, self.hop)
        raw = self.log_mel(frames, self.window)
        z = self.normalize(raw, self.cmn)

        if self.mode == 2:
            short = self.normalize(self.log_mel(frames, self.short_window), 0.58)
            return torch.stack((z, short), 1)

        if self.mode == 3:
            centered = raw - raw.mean(2, keepdim=True)
            local = centered * centered.square().mean(2, keepdim=True).clamp_min(0.4).rsqrt()
            return torch.stack((z, local), 1)

        if self.mode == 1:
            centered = raw - raw.mean(2, keepdim=True)
            local = centered * centered.square().mean(2, keepdim=True).clamp_min(0.5).rsqrt()
            z = 0.72 * z + 0.28 * local

        return z.unsqueeze(1)

    def masks(self, axis, n, count, max_width, strength):
        length = axis.numel()
        widths = torch.floor(
            torch.rand(n, count, 1, device=axis.device)
            * (max_width + 1) * (0.38 + 0.62 * strength)
        )
        starts = torch.floor(
            torch.rand(n, count, 1, device=axis.device) * (length - widths + 1)
        )
        p = axis[None, None] - starts
        return ((p >= 0) & (p < widths)).any(1)

    def augment_spectrogram(self, z, strength):
        n, c, f, t = z.shape
        r = torch.rand(n, 9, 1, device=z.device)
        scale = 1.0 + (r[:, 0] - 0.5) * 0.22 * (0.55 + 0.45 * strength)
        center = (t - 1) * 0.5
        pos = (self.time_axis[None] - center) * scale + center
        bend = (r[:, 1] - 0.5) * 5.0 * strength
        pos = pos + bend * (1.0 - ((self.time_axis[None] - center) / center).square())
        pos = pos.clamp(0, t - 1)
        left = pos.floor().long()
        frac = (pos - left)[:, None, None, :]
        a = z.gather(3, left[:, None, None, :].expand(n, c, f, t))
        b = z.gather(
            3, (left + 1).clamp_max(t - 1)[:, None, None, :].expand(n, c, f, t)
        )
        z = torch.lerp(a, b, frac)

        freq = self.freq_axis[None] / (f - 1)
        if self.mode in (1, 2, 3):
            warp = (r[:, 2] - 0.5) * 0.085 * strength
            p = self.freq_axis[None] + warp * (f - 1) * (4.0 * freq * (1.0 - freq))
            p = p.clamp(0, f - 1)
            left = p.floor().long()
            frac = (p - left)[:, None, :, None]
            a = z.gather(2, left[:, None, :, None].expand(n, c, f, t))
            b = z.gather(
                2, (left + 1).clamp_max(f - 1)[:, None, :, None].expand(n, c, f, t)
            )
            z = torch.lerp(a, b, frac)

        slope = (r[:, 3] - 0.5) * 0.60
        curve = (r[:, 4] - 0.5) * 0.36
        eq = slope * (freq - 0.5) + curve * ((freq - 0.5).square() * 4.0 - 0.3333)
        z = z + eq[:, None, :, None] * (0.5 + 0.5 * strength)

        tm = self.masks(self.time_axis, n, 2, max(1, t // 9), strength)
        fm = self.masks(self.freq_axis, n, 2, max(1, f // 10), strength)
        mask = tm[:, None, None, :] | fm[:, None, :, None]
        return z.masked_fill(mask, 0.0)

    def train_features(self, x, strength):
        x = self.augment_waveform(x, strength)
        return self.augment_spectrogram(self.spectrogram(x), strength)

    def test_features(self, x):
        x = self.resample(x.expand(7, -1), self.test_speed, self.test_shift)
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
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride, se, drop, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(
            outgoing, outgoing, 3, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = SqueezeExcitation(outgoing) if se else nn.Identity()
        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing)
            )
        else:
            self.skip = nn.Identity()
        self.drop = drop

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            gate = torch.rand(y.size(0), 1, 1, 1, device=y.device) < keep
            y = y * gate.to(y.dtype) / keep
        return F.silu(self.skip(x) + y)


class TemporalBlock(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.dim = channels // heads
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(channels * 2, channels)
        )
        self.dropout = nn.Dropout(0.08)

    def forward(self, x):
        n, t, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(n, t, 3, self.heads, self.dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(n, t, c)
        x = x + self.dropout(self.proj(y))
        return x + self.dropout(self.ff(self.norm2(x)))


class TemporalHead(nn.Module):
    def __init__(self, incoming, bins, channels, attention):
        super().__init__()
        self.collapse = nn.Sequential(
            nn.Conv2d(incoming, channels, (bins, 1), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 5), padding=(0, 2),
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.context = TemporalBlock(channels, 4) if attention else nn.Identity()
        self.norm = nn.LayerNorm(channels)
        self.score = nn.Sequential(
            nn.Linear(channels, 64),
            nn.Tanh(),
            nn.Linear(64, channels)
        )

    def forward(self, x):
        x = self.collapse(x)
        x = F.silu(x + self.local(x))
        x = x.squeeze(2).transpose(1, 2)
        x = self.norm(self.context(x))
        weights = self.score(x).float().softmax(1)
        x = x.float()
        mean = (weights * x).sum(1)
        var = (weights * x.square()).sum(1) - mean.square()
        return torch.cat((mean, var.clamp_min(1e-5).sqrt()), 1)


class SpeechNet(nn.Module):
    def __init__(self, bands, input_channels, widths, depths, classes,
                 dropout, mode):
        super().__init__()
        self.mode = mode
        self.use_temporal = mode in (1, 3)
        w = widths[0]
        bins = (bands + 1) // 2
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, w, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(),
            FrequencyBias(w, bins)
        )

        strides = [(1, 1), (2, 1), (2, 2), (2, 2)]
        if self.use_temporal:
            strides[-1] = (2, 1)

        layers = []
        incoming = w
        total = sum(depths)
        index = 0
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = strides[stage] if block == 0 else (1, 1)
                dilation = 2 if (
                    self.use_temporal and stage == 3 and block % 2 == 1
                ) else 1
                layers.append(
                    ResidualBlock(
                        incoming, width, stride, stage >= 1,
                        0.075 * index / max(1, total - 1), dilation
                    )
                )
                if stride[0] == 2:
                    bins = (bins + 1) // 2
                incoming = width
                index += 1
            if stage in (1, 2):
                layers.append(FrequencyBias(width, bins))
        self.body = nn.Sequential(*layers)

        if self.use_temporal:
            self.temporal = TemporalHead(incoming, bins, 256, mode == 3)
            self.global_proj = nn.Sequential(
                nn.Conv2d(incoming, 128, 1, bias=False),
                nn.BatchNorm2d(128),
                nn.SiLU()
            )
            self.pool_norm = nn.BatchNorm1d(640)
            output_size = 640
        else:
            self.head = nn.Sequential(
                nn.Conv2d(incoming, 256, 1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU()
            )
            output_size = 512
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(output_size, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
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

        if self.use_temporal:
            nn.init.zeros_(self.temporal.score[-1].weight)
            nn.init.zeros_(self.temporal.score[-1].bias)
            nn.init.constant_(self.temporal.local[-1].weight, 0.5)

    def forward(self, x):
        x = self.body(self.stem(x))
        if self.use_temporal:
            local = self.temporal(x)
            global_features = self.global_proj(x).float().mean((2, 3))
            pooled = self.pool_norm(torch.cat((local, global_features), 1))
        else:
            x = self.head(x).float()
            mean = x.mean((2, 3))
            variance = x.square().mean((2, 3)) - mean.square()
            pooled = torch.cat((mean, variance.clamp_min(1e-5).sqrt()), 1)
        return self.classifier(self.dropout(pooled))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.model_weights = []
        self.graph = None

    def _configuration(self, index):
        configs = [
            ((80, 125, 144, 400, 0.90, 0.45, 0),
             (32, 64, 128, 192), (2, 2, 3, 2), 0.20, 0.0030, 132, 0.42),
            ((64, 160, 112, 480, 0.97, 0.70, 1),
             (32, 64, 128, 192), (2, 3, 3, 2), 0.24, 0.0026, 130, 0.32),
            ((80, 128, 140, 512, 0.74, 0.32, 2),
             (32, 64, 128, 224), (2, 2, 3, 2), 0.21, 0.0028, 124, 0.39),
            ((72, 144, 124, 400, 0.95, 0.50, 3),
             (32, 64, 128, 192), (2, 2, 3, 2), 0.25, 0.0024, 120, 0.30)
        ]
        return configs[index]

    def _train_one(self, x, y, index, deadline):
        started = time.monotonic()
        args, widths, depths, dropout, peak_lr, epochs, mix_prob = self._configuration(index)
        frontend = AudioFeatures(*args).to(self.device)
        mode = args[-1]

        def build_model():
            return SpeechNet(
                args[0], frontend.channels, widths, depths, self.classes,
                dropout, mode
            ).to(device=self.device, memory_format=torch.channels_last)

        model = build_model()
        ema = build_model()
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

        batch = 256 if self.cuda else 64
        n = x.shape[0]
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = epochs * steps_per_epoch
        onehot = F.one_hot(y, num_classes=self.classes).float()

        lr_tensor = torch.tensor(peak_lr * 0.05, device=self.device)
        strength = torch.ones((), device=self.device)
        mix_scale = torch.ones((), device=self.device)
        smoothing = torch.tensor(0.022, device=self.device)
        static_idx = torch.arange(batch, device=self.device) % n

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

        source_params = list(model.parameters())
        target_params = list(ema.parameters())
        source_buffers = [b for b in model.buffers() if b.is_floating_point()]
        target_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                audio = x.index_select(0, static_idx).float().mul_(1.0 / 32768.0)
                features = frontend.train_features(audio, strength)
                targets = onehot.index_select(0, static_idx)
                mix = 0.5 * torch.rand(batch, 1, device=self.device).pow(2.5)
                mix = mix * (torch.rand(batch, 1, device=self.device) < mix_prob)
                mix = mix * mix_scale
                features = torch.lerp(features, features.flip(0), mix[:, :, None, None])
                targets = torch.lerp(targets, targets.flip(0), mix)
                targets = targets * (1.0 - smoothing) + smoothing / self.classes
                features = features.contiguous(memory_format=torch.channels_last)

            with torch.autocast(
                device_type=self.device, dtype=torch.bfloat16, enabled=self.cuda
            ):
                logits = model(features)
                loss = -(targets * F.log_softmax(logits.float(), 1)).sum(1).mean()
            loss.backward()
            optimizer.step()
            return loss.detach()

        graph = None
        stream = None
        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

        step = 0
        progress = 0.0
        done = False
        duration = max(1.0, deadline - started)
        clock_progress = 0.0

        def update_ema(coefficient):
            with torch.no_grad():
                torch._foreach_lerp_(target_params, source_params, coefficient)
                torch._foreach_lerp_(target_buffers, source_buffers, coefficient)

        if self.cuda:
            with torch.cuda.stream(stream):
                for _ in range(5):
                    static_idx.copy_(torch.randint(n, (batch,), device=self.device))
                    loss = train_step()
                    update_ema(1.0 / (step + 1.0))
                    step += 1
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph, stream=stream):
                graph_loss = train_step()
            torch.cuda.synchronize()

        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            extra = steps_per_epoch * batch - n
            if extra:
                order = torch.cat((order, order.repeat((extra + n - 1) // n)[:extra]))

            for idx in order.split(batch):
                if step % 32 == 0 or step <= 5:
                    if self.cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        done = True
                        break
                    clock_progress = (now - started) / duration

                progress = min(1.0, max(progress, step / total_steps, clock_progress))
                warmup = 0.05
                if progress < warmup:
                    multiplier = 0.05 + 0.95 * progress / warmup
                else:
                    phase = (progress - warmup) / (1.0 - warmup)
                    multiplier = 0.006 + 0.994 * 0.5 * (1.0 + math.cos(math.pi * phase))

                lr = peak_lr * multiplier
                if self.cuda:
                    lr_tensor.fill_(lr)
                else:
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                if step % 16 == 0 or step <= 5:
                    tail = min(1.0, max(0.0, (progress - 0.74) / 0.22))
                    strength.fill_(1.0 - 0.58 * tail)
                    mix_scale.fill_(max(0.0, 1.0 - max(0.0, progress - 0.73) / 0.16))
                    smoothing.fill_(0.022 - 0.016 * tail)

                static_idx.copy_(idx)
                if graph is not None:
                    graph.replay()
                    loss = graph_loss
                else:
                    loss = train_step()

                if step % 4 == 0:
                    coefficient = max(0.012, 4.0 / (step + 4.0))
                    update_ema(coefficient)
                step += 1

            if done:
                break
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")

        if self.cuda:
            torch.cuda.synchronize()
        if step == 0:
            raise RuntimeError("Training time exhausted before the first update")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss")

        if graph is not None:
            del graph
            del graph_loss

        ema.eval()
        frontend.eval()
        self.models.append(ema)
        self.frontends.append(frontend)
        effective_epochs = step / steps_per_epoch
        weight = min(1.0, math.sqrt(effective_epochs / 65.0))
        self.model_weights.append(weight)
        return time.monotonic() - started, effective_epochs

    @torch.no_grad()
    def _infer_one(self, pcm):
        audio = pcm.float() * (1.0 / 32768.0)
        output = None
        for frontend, model, weight in zip(
            self.frontends, self.models, self.model_weights
        ):
            features = frontend.test_features(audio)
            features = features.contiguous(memory_format=torch.channels_last)
            logits = model(features).float()
            logits = (logits * frontend.test_weight).sum(0)
            logits = logits - logits.mean()
            normalized = logits * logits.square().mean().clamp_min(0.25).rsqrt()
            score = weight * (0.70 * logits + 0.30 * 2.2 * normalized)
            output = score if output is None else output + score
        return output.argmax(0)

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
            for _ in range(4):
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
        self.model_weights = []
        self.graph = None

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.875)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(np.asarray(X_train, dtype=np.int16), device=self.device)
        y = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=self.device)
        self.classes = int(y.max().item()) + 1

        training_end = start + 4090.0
        first_end = min(training_end, start + 1510.0)
        first_duration, first_epochs = self._train_one(x, y, 0, first_end)

        now = time.monotonic()
        remaining = training_end - now
        estimated_epoch = first_duration / max(1.0, first_epochs)

        if remaining > max(120.0, 32.0 * estimated_epoch):
            if remaining >= 245.0 * estimated_epoch:
                share = 0.36
            elif remaining >= 135.0 * estimated_epoch:
                share = 0.50
            else:
                share = 1.0
            second_end = min(training_end, now + remaining * share)
            second_duration, second_epochs = self._train_one(x, y, 1, second_end)
            estimated_epoch = (
                0.55 * estimated_epoch
                + 0.45 * second_duration / max(1.0, second_epochs)
            )

            now = time.monotonic()
            remaining = training_end - now
            if remaining > max(145.0, 38.0 * estimated_epoch):
                share = 0.53 if remaining >= 155.0 * estimated_epoch else 1.0
                third_end = min(training_end, now + remaining * share)
                third_duration, third_epochs = self._train_one(x, y, 2, third_end)
                estimated_epoch = (
                    0.60 * estimated_epoch
                    + 0.40 * third_duration / max(1.0, third_epochs)
                )

                remaining = training_end - time.monotonic()
                if remaining > max(165.0, 43.0 * estimated_epoch):
                    self._train_one(x, y, 3, training_end)

        del x, y
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self._prepare_inference()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X, dtype=np.int16)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if not X.flags.c_contiguous:
            X = np.ascontiguousarray(X)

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
