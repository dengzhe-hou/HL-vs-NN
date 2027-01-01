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
        self.window_length = window
        self.preemphasis = preemphasis
        self.cmn = cmn
        self.mode = mode
        self.length = (frames - 1) * hop + window
        self.nfft = 512

        self.register_buffer("window", torch.hann_window(window))
        self.register_buffer(
            "positions",
            torch.arange(self.length, dtype=torch.float32) - (self.length - 1) * 0.5
        )
        self.register_buffer("samples", torch.arange(self.length))
        self.register_buffer("times", torch.arange(frames, dtype=torch.float32))
        self.register_buffer("frequencies", torch.arange(bands, dtype=torch.float32))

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
            torch.tensor([1.0, 1.0, 1.0, 0.948, 1.052, 0.976, 1.024])[:, None]
        )
        self.register_buffer(
            "test_shift",
            torch.tensor([0.0, -537.0, 537.0, 0.0, 0.0, 293.0, -293.0])[:, None]
        )
        self.register_buffer(
            "test_weights",
            torch.tensor([0.32, 0.14, 0.14, 0.10, 0.10, 0.10, 0.10])[:, None]
        )

    def resample(self, x, speed, shift):
        pos = self.positions[None] * speed + 7999.5 + shift
        left = pos.floor()
        frac = pos - left
        left = left.long()
        a = x.gather(1, left.clamp(0, 15999))
        b = x.gather(1, (left + 1).clamp(0, 15999))
        return torch.lerp(a, b, frac) * ((pos >= 0.0) & (pos <= 15999.0))

    def waveform_augmentation(self, x, strength):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 15, device=d)

        speed_range = 0.27 if self.mode == 1 else 0.31
        speed = torch.exp((r[:, :1] - 0.5) * speed_range * strength)
        speed = torch.where(r[:, 1:2] < 0.20, torch.ones_like(speed), speed)
        shift = (r[:, 2:3] - 0.5) * 3100.0
        x = self.resample(x, speed, shift)

        delay = (r[:, 3:4] * 1100.0 + 75.0).long()
        indices = self.samples[None] - delay
        echo = x.gather(1, indices.clamp_min(0)) * (indices >= 0)
        echo_gain = (r[:, 4:5] * 0.50 - 0.20) * (r[:, 5:6] < 0.40)
        x = x + strength * echo_gain * echo

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        noise = torch.randn_like(x)
        colored = F.interpolate(
            torch.randn(n, 1, self.length // 10, device=d),
            size=self.length,
            mode="linear",
            align_corners=False
        ).squeeze(1)
        color = r[:, 6:7]
        noise = noise * (1.0 - color) + colored * color
        amplitude = torch.exp(-0.11512925465 * (15.0 + 27.0 * r[:, 7:8]))
        amplitude = amplitude * (r[:, 8:9] < 0.73) * strength
        x = x + noise * (rms * amplitude)

        gain = torch.exp((r[:, 9:10] - 0.5) * 2.0)
        clipping = (r[:, 10:11] < 0.09).float() * strength
        normalized = x / (rms * (2.8 + 4.0 * r[:, 11:12]))
        clipped = normalized.clamp(-1.0, 1.0) * (rms * (2.8 + 4.0 * r[:, 11:12]))
        return torch.lerp(x, clipped, clipping) * gain

    def logmel(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1
        )
        frames = x.unfold(1, self.window_length, self.hop) * self.window
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2).contiguous()
        peak = mel.amax(dim=(1, 2), keepdim=True).clamp_min(1e-10)
        return torch.log(mel + peak * 1e-7 + 1e-12)

    def normalize(self, z):
        z = z - z.mean(dim=(1, 2), keepdim=True)
        band_mean = z.mean(dim=2, keepdim=True)
        main = z - self.cmn * band_mean
        main = main * main.square().mean(
            dim=(1, 2), keepdim=True
        ).clamp_min(0.04).rsqrt()

        if self.mode == 0:
            local = z - band_mean
            local = local * local.square().mean(
                dim=2, keepdim=True
            ).clamp_min(0.64).rsqrt()
        elif self.mode == 1:
            local = z - F.avg_pool1d(z, 19, stride=1, padding=9, count_include_pad=False)
            local = local * local.square().mean(
                dim=(1, 2), keepdim=True
            ).clamp_min(0.16).rsqrt()
        elif self.mode == 2:
            local = z - F.avg_pool2d(
                z.unsqueeze(1), (9, 1), stride=1, padding=(4, 0),
                count_include_pad=False
            ).squeeze(1)
            local = local * local.square().mean(
                dim=(1, 2), keepdim=True
            ).clamp_min(0.16).rsqrt()
        else:
            padded = F.pad(main, (2, 2), mode="replicate")
            local = (
                padded[:, :, 3:-1] - padded[:, :, 1:-3]
                + 2.0 * (padded[:, :, 4:] - padded[:, :, :-4])
            )
            local = local * local.square().mean(
                dim=(1, 2), keepdim=True
            ).clamp_min(0.10).rsqrt()

        return torch.stack((main, local), dim=1)

    def mask(self, axis, n, count, max_width, strength):
        lengths = axis.numel()
        widths = torch.floor(
            torch.rand(n, count, 1, device=axis.device)
            * (max_width + 1) * strength
        )
        offsets = torch.floor(
            torch.rand(n, count, 1, device=axis.device) * (lengths - widths + 1)
        )
        positions = axis[None, None] - offsets
        return ((positions >= 0) & (positions < widths)).any(dim=1)

    def spectral_augmentation(self, z, strength):
        n = z.shape[0]
        d = z.device
        r = torch.rand(n, 6, 1, device=d)

        scale = 1.0 + (r[:, 0] - 0.5) * 0.20 * strength
        scale = torch.where(r[:, 1] < 0.25, torch.ones_like(scale), scale)
        center = (self.frames - 1) * 0.5
        positions = (self.times[None] - center) * scale + center
        positions = positions.clamp(0.0, self.frames - 1)
        left = positions.floor().long()
        frac = (positions - left)[:, None]
        a = z.gather(2, left[:, None].expand(-1, self.bands, -1))
        b = z.gather(
            2, (left + 1).clamp_max(self.frames - 1)[:, None].expand(-1, self.bands, -1)
        )
        z = torch.lerp(a, b, frac)

        eq = F.interpolate(
            torch.randn(n, 1, 7, device=d),
            size=self.bands,
            mode="linear",
            align_corners=True
        ).squeeze(1)
        freq = self.frequencies[None] / (self.bands - 1) - 0.5
        tilt = (r[:, 2] - 0.5) * 3.0 * freq
        eq_gain = 0.50 * (r[:, 3] < 0.65)
        z = z + ((tilt + eq_gain * eq) * strength)[:, :, None]

        return z

    def train_features(self, x, strength):
        x = self.waveform_augmentation(x, strength)
        z = self.spectral_augmentation(self.logmel(x), strength)
        z = self.normalize(z)
        n = z.shape[0]

        tm = self.mask(self.times, n, 2, self.frames // 9, strength)
        fm = self.mask(self.frequencies, n, 2, self.bands // 10, strength)
        mask = tm[:, None, :] | fm[:, :, None]
        return z.masked_fill(mask[:, None], 0.0)

    def test_features(self, x):
        x = self.resample(
            x.expand(self.test_speed.shape[0], -1),
            self.test_speed,
            self.test_shift
        )
        return self.normalize(self.logmel(x))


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
    def __init__(self, a, b, stride, se, drop, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            a, b, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(
            b, b, 3, padding=(1, dilation), dilation=(1, dilation), bias=False
        )
        self.bn2 = nn.BatchNorm2d(b)
        self.se = SqueezeExcitation(b) if se else nn.Identity()
        if a != b or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(a, b, 1, stride=stride, bias=False),
                nn.BatchNorm2d(b)
            )
        else:
            self.skip = nn.Identity()
        self.drop = drop

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop:
            keep = 1.0 - self.drop
            gate = torch.rand(y.shape[0], 1, 1, 1, device=y.device) < keep
            y = y * gate.to(y.dtype) / keep
        return F.silu(self.skip(x) + y)


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, (1, 5),
            dilation=(1, dilation), padding=(0, 2 * dilation), bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcitation(channels)
        self.drop = drop

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop:
            keep = 1.0 - self.drop
            gate = torch.rand(y.shape[0], 1, 1, 1, device=y.device) < keep
            y = y * gate.to(y.dtype) / keep
        return F.silu(x + y)


class SpeechNet(nn.Module):
    def __init__(self, bands, widths, depths, classes, dropout, mode):
        super().__init__()
        self.mode = mode
        self.temporal = mode in (1, 3)
        w = widths[0]
        bins = (bands + 1) // 2
        self.stem = nn.Sequential(
            nn.Conv2d(2, w, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(),
            FrequencyBias(w, bins)
        )

        previous = w
        layers = []
        strides = [(1, 1), (2, 1), (2, 2), (2, 1) if self.temporal else (2, 2)]
        total = sum(depths)
        index = 0

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = strides[stage] if block == 0 else (1, 1)
                dilation = 2 if mode == 2 and stage == 3 and block == 1 else 1
                layers.append(
                    ResidualBlock(
                        previous, width, stride, stage >= 1,
                        0.075 * index / max(1, total - 1), dilation
                    )
                )
                previous = width
                index += 1
                if stride[0] == 2:
                    bins = (bins + 1) // 2
            if stage in (1, 2):
                layers.append(FrequencyBias(width, bins))

        self.body = nn.Sequential(*layers)

        if self.temporal:
            self.head = nn.Sequential(
                nn.Conv2d(previous, 256, (bins, 1), bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(),
                TemporalBlock(256, 1, 0.055),
                TemporalBlock(256, 2, 0.075)
            )
        else:
            self.head = nn.Sequential(
                nn.Conv2d(previous, 256, 1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU()
            )

        self.attentive = mode in (1, 2)
        if self.attentive:
            self.attention = nn.Sequential(
                nn.Conv2d(256, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1)
            )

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
            if isinstance(m, (ResidualBlock, TemporalBlock)):
                nn.init.constant_(m.bn2.weight, 0.65)
            elif isinstance(m, SqueezeExcitation):
                nn.init.zeros_(m.expand.weight)
                nn.init.constant_(m.expand.bias, 1.0)

        if self.attentive:
            nn.init.zeros_(self.attention[-1].weight)
            nn.init.zeros_(self.attention[-1].bias)

    def forward(self, x):
        x = self.head(self.body(self.stem(x)))
        if self.attentive:
            scores = self.attention(x).float().flatten(2)
            weights = torch.softmax(scores, dim=-1)
            weights = 0.68 * weights + 0.32 / weights.shape[-1]
            x = x.float().flatten(2)
            mean = (x * weights).sum(dim=2)
            second = (x.square() * weights).sum(dim=2)
        else:
            x = x.float()
            mean = x.mean((2, 3))
            second = x.square().mean((2, 3))
        deviation = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.classifier(self.dropout(torch.cat((mean, deviation), dim=1)))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.model_weights = []
        self.graph = None

    def _configuration(self, index):
        configs = [
            (
                (80, 128, 144, 400, 0.90, 0.45, 0),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.20, 0.0030, 122, 0.40
            ),
            (
                (64, 160, 112, 480, 0.97, 0.68, 1),
                (32, 64, 128, 192),
                (2, 3, 3, 2),
                0.20, 0.0027, 122, 0.32
            ),
            (
                (96, 128, 140, 512, 0.68, 0.32, 2),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.22, 0.0028, 114, 0.42
            ),
            (
                (80, 144, 128, 320, 0.95, 0.55, 3),
                (32, 64, 112, 192),
                (2, 2, 3, 2),
                0.21, 0.0027, 110, 0.34
            )
        ]
        return configs[index]

    def _train_one(self, x, y, index, deadline):
        args, widths, depths, dropout, peak_lr, epochs, mix_probability = (
            self._configuration(index)
        )
        frontend = AudioFeatures(*args).to(self.device)
        model = SpeechNet(
            args[0], widths, depths, self.classes, dropout, args[-1]
        ).to(device=self.device, memory_format=torch.channels_last)
        ema = SpeechNet(
            args[0], widths, depths, self.classes, dropout, args[-1]
        ).to(device=self.device, memory_format=torch.channels_last)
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

        source_params = list(model.parameters())
        target_params = list(ema.parameters())
        source_buffers = [b for b in model.buffers() if b.is_floating_point()]
        target_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        batch = 256 if self.cuda else min(64, x.shape[0])
        n = x.shape[0]
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = epochs * steps_per_epoch
        onehot = F.one_hot(y, num_classes=self.classes).float()
        static_idx = torch.arange(batch, device=self.device) % n
        strength = torch.ones((), device=self.device)
        mix_scale = torch.ones((), device=self.device)
        smoothing = torch.full((), 0.022, device=self.device)
        loss_accum = torch.zeros((), device=self.device)
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        step = 0
        clock_progress = 0.0
        last_progress = 0.0
        train_graph = None

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                audio = x.index_select(0, static_idx).float().mul_(1.0 / 32768.0)
                features = frontend.train_features(audio, strength)
                targets = onehot.index_select(0, static_idx)

                r = torch.rand(batch, 2, device=self.device)
                mix = 0.5 * r[:, :1].pow(2.5)
                mix = mix * (r[:, 1:2] < mix_probability) * mix_scale
                features = torch.lerp(
                    features, features.flip(0), mix[:, :, None, None]
                )
                targets = torch.lerp(targets, targets.flip(0), mix)
                targets = targets * (1.0 - smoothing) + smoothing / self.classes
                features = features.contiguous(memory_format=torch.channels_last)

            with torch.autocast(
                device_type=self.device,
                dtype=torch.bfloat16,
                enabled=self.cuda,
                cache_enabled=False
            ):
                logits = model(features)
                loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(1).mean()

            loss.backward()
            optimizer.step()
            loss_accum.add_(loss.detach())

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    static_idx.copy_(torch.randperm(n, device=self.device)[:batch])
                    train_step()
                    step += 1
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            with torch.no_grad():
                torch._foreach_copy_(target_params, source_params)
                torch._foreach_copy_(target_buffers, source_buffers)
            train_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(train_graph, stream=stream):
                train_step()

        done = False
        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            extra = steps_per_epoch * batch - n
            if extra:
                if extra <= n:
                    order = torch.cat((order, order[:extra]))
                else:
                    order = order.repeat((steps_per_epoch * batch + n - 1) // n)
                    order = order[:steps_per_epoch * batch]

            for idx in order.split(batch):
                if step % 24 == 0 or step == 5:
                    if self.cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    clock_progress = (now - start) / duration
                    if now >= deadline:
                        done = True
                        break

                progress = min(
                    1.0, max(last_progress, step / total_steps, clock_progress)
                )
                last_progress = progress
                warmup = 0.052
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

                fade = max(0.0, min(1.0, (progress - 0.79) / 0.18))
                strength.fill_(1.0 - 0.40 * fade)
                mix_scale.fill_(max(0.0, min(1.0, (0.91 - progress) / 0.12)))
                smoothing.fill_(0.022 - 0.016 * fade)
                static_idx.copy_(idx)

                if train_graph is not None:
                    train_graph.replay()
                else:
                    train_step()

                step += 1
                if step % 4 == 0:
                    coefficient = max(0.012, 4.0 / (step + 4.0))
                    with torch.no_grad():
                        torch._foreach_lerp_(target_params, source_params, coefficient)
                        torch._foreach_lerp_(target_buffers, source_buffers, coefficient)

            if not torch.isfinite(loss_accum).item():
                raise FloatingPointError("Nonfinite training loss")
            loss_accum.zero_()
            if done:
                break

        if self.cuda:
            torch.cuda.synchronize()
        if not step:
            raise RuntimeError("Training time exhausted before the first update")

        del train_graph
        ema.eval()
        frontend.eval()
        self.models.append(ema)
        self.frontends.append(frontend)
        effective_epochs = step / steps_per_epoch
        self.model_weights.append(min(1.0, (effective_epochs / 65.0) ** 0.5))
        return time.monotonic() - start, effective_epochs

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
            logits = (logits * frontend.test_weights).sum(dim=0)
            logits = logits * weight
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
        self.model_weights = []
        self.graph = None

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.875)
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

        training_end = start + 4100.0
        first_end = min(training_end, start + 1550.0)
        first_duration, first_epochs = self._train_one(x, y, 0, first_end)

        if self.cuda:
            torch.cuda.empty_cache()

        now = time.monotonic()
        remaining = training_end - now
        estimated_full = first_duration * 122.0 / max(first_epochs, 1.0)

        if remaining > 150.0:
            if remaining >= 2.65 * estimated_full:
                fraction = 0.35
            elif remaining >= 1.15 * estimated_full:
                fraction = 0.49
            elif first_epochs >= 55.0:
                fraction = 0.54
            else:
                fraction = 1.0
            second_end = now + remaining * fraction
            second_duration, second_epochs = self._train_one(x, y, 1, second_end)

            if self.cuda:
                torch.cuda.empty_cache()

            now = time.monotonic()
            remaining = training_end - now
            second_full = second_duration * 122.0 / max(second_epochs, 1.0)
            typical = 0.5 * (estimated_full + second_full)

            if remaining > max(135.0, 0.25 * typical):
                if remaining > 1.65 * typical:
                    third_end = now + remaining * 0.53
                else:
                    third_end = training_end
                self._train_one(x, y, 2, third_end)

                if self.cuda:
                    torch.cuda.empty_cache()

                remaining = training_end - time.monotonic()
                if remaining > max(150.0, 0.40 * typical):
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
