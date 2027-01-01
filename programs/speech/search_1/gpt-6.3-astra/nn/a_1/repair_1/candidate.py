import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LogMel:
    def __init__(self, device, bins, hop, window, preemphasis, contrast):
        self.device = device
        self.bins = bins
        self.hop = hop
        self.window = window
        self.preemphasis = preemphasis
        self.contrast = contrast
        self.win = torch.hann_window(window, device=device)
        edges = torch.linspace(
            math.log1p(25.0 / 700.0),
            math.log1p(7900.0 / 700.0),
            bins + 2,
            device=device,
        ).expm1() * 700.0
        hz = torch.arange(257, device=device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = (
            filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        ).contiguous()
        self.samples = torch.arange(16000, device=device, dtype=torch.float32)[None]
        self.sample_indices = torch.arange(16000, device=device)[None]
        self.frames = 16000 // hop + 1
        self.time_axis = torch.arange(self.frames, device=device)[None, None]
        self.freq_axis = torch.arange(bins, device=device)[None, None]
        self.time_grid = torch.linspace(-1, 1, self.frames, device=device)[None, None, :]
        self.freq_grid = torch.linspace(-1, 1, bins, device=device)[None, :, None]
        self.noise = None

    @torch.no_grad()
    def prepare_noise(self, x):
        chunks = []
        for batch in x.split(1024):
            z = batch.float().reshape(-1, 8, 2000) / 32768.0
            z = z - z.mean(-1, keepdim=True)
            energy = z.square().mean(-1)
            valid = energy > 1e-10
            idx = energy.masked_fill(~valid, 1e4).argmin(1)
            rows = torch.arange(len(z), device=self.device)
            q = z[rows, idx]
            e = energy[rows, idx]
            relative = e / energy.mean(1).clamp_min(1e-10)
            keep = (e > 1e-10) & (relative < 0.035)
            q = q[keep]
            q = q * q.square().mean(1, keepdim=True).clamp_min(1e-10).rsqrt()
            chunks.append(q.half())
        self.noise = torch.cat(chunks, 0).contiguous()

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    def resample(self, x, speed, shift):
        pos = (self.samples - 7999.5) * speed + 7999.5 - shift
        pos = pos.expand_as(x)
        left = pos.floor()
        frac = pos - left
        idx = left.long()
        valid = (pos >= 0) & (pos <= 15999)
        idx.clamp_(0, 15999)
        a = x.gather(1, idx)
        b = x.gather(1, (idx + 1).clamp_max_(15999))
        return torch.lerp(a, b, frac) * valid

    def augment_audio(self, x, strength):
        n = len(x)
        speed = 1.0 + (self.rand(n, 1) - 0.5) * (0.25 * strength)
        speed = torch.where(self.rand(n, 1) < 0.78, speed, 1.0)
        shift = ((self.rand(n, 1) - 0.5) * (3000.0 * strength)).round()
        x = self.resample(x, speed, shift)

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()
        delay = torch.randint(120, 2200, (n, 1), device=self.device)
        pos = self.sample_indices - delay
        echo = x.gather(1, pos.clamp_min(0)) * (pos >= 0)
        gain = (0.06 + 0.28 * self.rand(n, 1)) * (
            self.rand(n, 1) < 0.25 * strength
        )
        gain = gain * torch.where(self.rand(n, 1) < 0.3, -1.0, 1.0)
        x = x + gain * echo

        if self.noise is not None and len(self.noise):
            ids = torch.randint(len(self.noise), (n, 8), device=self.device)
            noise = self.noise[ids].float().reshape(n, 16000)
            snr = 13.0 + 25.0 * self.rand(n, 1)
            amplitude = rms * torch.exp(-0.11512925465 * snr)
            amplitude = amplitude * (self.rand(n, 1) < 0.45 * strength)
            x = x + noise * amplitude

        snr = 19.0 + 27.0 * self.rand(n, 1)
        amplitude = rms * torch.exp(-0.11512925465 * snr)
        amplitude = amplitude * (self.rand(n, 1) < 0.27 * strength)
        x = x + torch.randn_like(x) * amplitude
        return x

    def spectrogram(self, x):
        if self.preemphasis:
            x = torch.cat(
                (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), 1
            )
        z = torch.stft(
            x,
            n_fft=512,
            hop_length=self.hop,
            win_length=self.window,
            window=self.win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = z.real.square() + z.imag.square()
        mel = torch.matmul(self.filters, power)
        peak = mel.amax((1, 2), keepdim=True)
        return torch.log(mel + peak * 1e-8 + 1e-12)

    def warp(self, z, strength):
        n = len(z)
        scale = 1.0 + (self.rand(n, 1, 1) - 0.5) * (0.20 * strength)
        scale = torch.where(self.rand(n, 1, 1) < 0.36, scale, 1.0)
        bend = (self.rand(n, 1, 1) - 0.5) * (0.115 * strength)
        bend = bend * (self.rand(n, 1, 1) < 0.32)
        t = self.time_grid * scale
        f = self.freq_grid + bend * (1.0 - self.freq_grid.square())
        grid = torch.stack(
            (t.expand(n, self.bins, -1), f.expand(n, -1, self.frames)), -1
        )
        return F.grid_sample(
            z[:, None],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]

    def mask(self, axis, length, count, width, n):
        size = torch.randint(0, width + 1, (n, count, 1), device=self.device)
        start = (self.rand(n, count, 1) * (length + 1 - size)).floor()
        return ((axis >= start) & (axis < start + size)).any(1)

    def features(self, x, training=False, strength=1.0, speed=1.0, shift=0.0):
        n = len(x)
        x = x.float() / 32768.0
        if training:
            x = self.augment_audio(x, strength)
        elif speed != 1.0 or shift != 0.0:
            x = self.resample(x, speed, shift)

        z = self.spectrogram(x)

        if training:
            z = self.warp(z, strength)
            eq = torch.randn(n, 1, 7, device=self.device)
            eq = F.interpolate(eq, size=self.bins, mode="linear", align_corners=True)
            eq = eq.transpose(1, 2)
            eq = eq * (self.rand(n, 1, 1) < 0.65) * (0.82 * strength)
            z = z + eq

        z = z - z.mean((1, 2), keepdim=True)
        z = z * z.square().mean((1, 2), keepdim=True).clamp_min(1e-5).rsqrt()
        band_mean = z.mean(2, keepdim=True)
        main = z - 0.35 * band_mean

        if self.contrast == 1:
            detail = z - band_mean
            detail = detail * (
                detail.square().mean(2, keepdim=True) + 0.12
            ).rsqrt()
            features = torch.stack((main, detail), 1)
        elif self.contrast == 2:
            local = F.avg_pool1d(z, 25, stride=1, padding=12, count_include_pad=False)
            detail = z - local
            detail = detail * (
                detail.square().mean((1, 2), keepdim=True) + 0.035
            ).rsqrt()
            features = torch.stack((main, detail), 1)
        else:
            features = main.unsqueeze(1)

        if training:
            tw = max(2, int(self.frames * 0.125 * strength))
            fw = max(2, int(self.bins * 0.115 * strength))
            tm = self.mask(self.time_axis, self.frames, 2, tw, n)
            fm = self.mask(self.freq_axis, self.bins, 2, fw, n)
            mask = tm[:, None, :] | fm[:, :, None]
            features = features.masked_fill(mask[:, None], 0.0)

        return features.contiguous(memory_format=torch.channels_last)


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class FrequencyBias(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, bins, 1))

    def forward(self, x):
        return x + self.bias.to(dtype=x.dtype)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se=True, temporal=False):
        super().__init__()
        kernel = (3, 5) if temporal else (3, 3)
        padding = (1, 2) if temporal else (1, 1)
        self.conv1 = nn.Conv2d(
            cin, cout, kernel, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcite(cout) if se else nn.Identity()
        self.drop = drop
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            gate = torch.empty(
                (h.shape[0], 1, 1, 1), dtype=h.dtype, device=h.device
            ).bernoulli_(keep)
            h = h * gate / keep
        return F.silu(self.skip(x) + h)


class StatisticsPool(nn.Module):
    def __init__(self, channels, attentive):
        super().__init__()
        self.attentive = attentive
        if attentive:
            self.attention = nn.Sequential(
                nn.Conv2d(channels, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )

    def forward(self, x):
        if self.attentive:
            a = self.attention(x).float().flatten(2)
            a = F.softmax(a, dim=-1)
            a = 0.65 * a + 0.35 / a.shape[-1]
            h = x.float().flatten(2)
            mean = (h * a).sum(2)
            second = (h.square() * a).sum(2)
        else:
            h = x.float()
            mean = h.mean((2, 3))
            second = h.square().mean((2, 3))
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return torch.cat((mean, std), 1)


class SpeechResNet(nn.Module):
    def __init__(
        self,
        classes,
        bins,
        input_channels,
        widths,
        depths,
        stem_stride,
        dropout,
        drop_path,
        variant,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, widths[0], 5, stride=stem_stride, padding=2, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )
        bins = (bins + stem_stride[0] - 1) // stem_stride[0]
        blocks = []
        cin = widths[0]
        total = sum(depths)
        index = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            if stage < 3 and variant != 0:
                blocks.append(FrequencyBias(cin, bins))
            for i in range(depth):
                if stage > 0 and i == 0:
                    stride = (2, 2)
                    if stage == 3 and variant in (1, 3):
                        stride = (2, 1)
                    bins = (bins + 1) // 2
                else:
                    stride = (1, 1)
                blocks.append(
                    ResidualBlock(
                        cin,
                        cout,
                        stride,
                        drop_path * index / max(1, total - 1),
                        se=stage > 0,
                        temporal=variant == 2 and stage >= 2 and i == 0,
                    )
                )
                cin = cout
                index += 1

        self.body = nn.Sequential(*blocks)
        proj_channels = 320 if variant != 3 else 384
        self.proj = nn.Sequential(
            nn.Conv2d(cin, proj_channels, 1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.SiLU(),
        )
        self.pool = StatisticsPool(proj_channels, variant in (1, 3))
        self.head = nn.Sequential(
            nn.BatchNorm1d(proj_channels * 2),
            nn.Dropout(dropout),
            nn.Linear(proj_channels * 2, classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.75)
        if self.pool.attentive:
            nn.init.zeros_(self.pool.attention[-1].weight)
            nn.init.zeros_(self.pool.attention[-1].bias)

    def forward(self, x):
        h = self.proj(self.body(self.stem(x)))
        return self.head(self.pool(h))


class WeightAverage:
    def __init__(self, model):
        self.source = [
            t.detach() for t in model.state_dict().values() if t.is_floating_point()
        ]
        self.values = [t.clone() for t in self.source]
        self.steps = 0

    @torch.no_grad()
    def update(self):
        self.steps += 1
        decay = min(0.988, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.values, self.source, 1.0 - decay)

    @torch.no_grad()
    def apply(self):
        torch._foreach_copy_(self.source, self.values)


class TrainingStep:
    def __init__(self, model, optimizer, device):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.params = list(model.parameters())
        self.graph = None
        self.static_features = None
        self.static_targets = None
        self.static_loss = None
        self.calls = 0

    def backward(self, features, targets):
        with torch.autocast(
            device_type=self.device,
            dtype=torch.bfloat16,
            enabled=self.device == "cuda",
        ):
            logits = self.model(features)
            loss = -(F.log_softmax(logits.float(), 1) * targets).sum(1).mean()
        loss.backward()
        return loss.detach()

    def __call__(self, features, targets):
        if self.device == "cuda" and self.calls >= 10:
            if self.graph is None:
                self.static_features = features.clone()
                self.static_targets = targets.clone()
                self.optimizer.zero_grad(set_to_none=True)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.static_loss = self.backward(
                        self.static_features, self.static_targets
                    )
            else:
                self.static_features.copy_(features)
                self.static_targets.copy_(targets)
            self.graph.replay()
            loss = self.static_loss
        else:
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.backward(features, targets)

        torch.nn.utils.clip_grad_norm_(self.params, 5.0, foreach=True)
        self.optimizer.step()
        self.calls += 1
        return loss


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 16

    def _configuration(self, number):
        configs = [
            (
                (80, 160, 400, 0.97, 1),
                (32, 64, 128, 256),
                (2, 3, 4, 2),
                (2, 1),
                0.22,
                0.075,
                1,
            ),
            (
                (96, 128, 480, 0.0, 0),
                (48, 80, 144, 256),
                (2, 3, 4, 2),
                (2, 2),
                0.24,
                0.085,
                0,
            ),
            (
                (72, 128, 400, 0.95, 2),
                (40, 80, 160, 256),
                (2, 3, 5, 2),
                (2, 2),
                0.22,
                0.085,
                2,
            ),
            (
                (96, 160, 512, 0.88, 1),
                (40, 80, 144, 256),
                (2, 3, 4, 2),
                (2, 2),
                0.23,
                0.08,
                3,
            ),
        ]
        return configs[number]

    def _make_optimizer(self, model, lr):
        decay = []
        no_decay = []
        for name, p in model.named_parameters():
            if p.ndim >= 2 and not name.endswith("bias"):
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.028},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=self.device == "cuda",
        )

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _train_model(self, x, y, classes, noise, number, deadline, max_epochs):
        config = self._configuration(number)
        front_args, widths, depths, stride, dropout, drop_path, variant = config
        front = LogMel(self.device, *front_args)
        front.noise = noise
        model = SpeechResNet(
            classes,
            front.bins,
            2 if front.contrast else 1,
            widths,
            depths,
            stride,
            dropout,
            drop_path,
            variant,
        )
        model = model.to(device=self.device, memory_format=torch.channels_last)
        model.train()

        batch = 256
        steps_per_epoch = (len(x) + batch - 1) // batch
        total_steps = max_epochs * steps_per_epoch
        max_lr = (0.0031, 0.0032, 0.0030, 0.0031)[number]
        optimizer = self._make_optimizer(model, max_lr)
        trainer = TrainingStep(model, optimizer, self.device)
        ema = WeightAverage(model)

        counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
        weights = (counts.mean() / counts).pow(0.20)
        weights = weights / (weights * counts).sum() * counts.sum()
        target_table = torch.eye(classes, device=self.device)
        smoothing = (0.017, 0.022, 0.015, 0.018)[number]
        target_table = target_table * (1.0 - smoothing) + smoothing / classes
        target_table = target_table * weights[:, None]

        rng = np.random.default_rng(self.seed + 1931 * (number + 1))
        self._sync()
        start = time.monotonic()
        budget = deadline - start
        if budget <= 3.0:
            return None, 0.0

        step = 0
        progress = 0.0
        last_time = start
        seconds_per_step = None
        interval = 32
        finished = False
        loss = None

        for epoch in range(max_epochs):
            permutation = torch.randperm(len(x), device=self.device)
            extra = steps_per_epoch * batch - len(x)
            if extra:
                permutation = torch.cat(
                    (
                        permutation,
                        torch.randint(len(x), (extra,), device=self.device),
                    )
                )

            mix_values = rng.beta(0.35, 0.35, size=steps_per_epoch)
            mix_values = np.minimum(mix_values, 1.0 - mix_values)
            mix_flags = rng.random(steps_per_epoch)

            for j, idx in enumerate(permutation.split(batch)):
                if step % interval == 0:
                    self._sync()
                    now = time.monotonic()
                    if step:
                        observed = (now - last_time) / interval
                        if seconds_per_step is None:
                            seconds_per_step = observed
                        else:
                            seconds_per_step = 0.85 * seconds_per_step + 0.15 * observed
                    last_time = now
                    if now >= deadline - 2.5:
                        finished = True
                        break
                    progress = max(progress, (now - start) / budget)

                progress = min(1.0, max(progress, step / total_steps))
                warmup = min(0.075, 5.0 / max_epochs)
                if seconds_per_step is not None:
                    warmup = min(
                        0.10,
                        max(warmup, 3.0 * steps_per_epoch * seconds_per_step / budget),
                    )

                if progress < warmup:
                    lr = max_lr * (0.07 + 0.93 * progress / warmup)
                else:
                    phase = (progress - warmup) / (1.0 - warmup)
                    lr = max_lr * (
                        0.009 + 0.991 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 - 0.48 * max(0.0, (progress - 0.80) / 0.20)
                mix_probability = (0.45, 0.48, 0.42, 0.45)[number]
                mix_probability *= min(1.0, max(0.0, (0.90 - progress) / 0.19))
                mix = float(mix_values[j]) if mix_flags[j] < mix_probability else 0.0

                with torch.no_grad():
                    features = front.features(x[idx], training=True, strength=strength)
                    targets = target_table[y[idx]]
                    if mix > 0.015:
                        features = torch.lerp(features, features.flip(0), mix)
                        targets = torch.lerp(targets, targets.flip(0), mix)

                loss = trainer(features, targets)
                step += 1

                if step % 4 == 0:
                    ema.update()

                if seconds_per_step is not None:
                    progress += max(1.0 / total_steps, seconds_per_step / budget)
                else:
                    progress = max(progress, step / total_steps)

                if progress >= 1.0:
                    finished = True
                    break

            if loss is not None and not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite training loss")
            if finished:
                break

        if step == 0:
            return None, 0.0

        self._sync()
        if ema.steps:
            ema.apply()
        optimizer.zero_grad(set_to_none=True)
        del trainer, optimizer, ema

        model.eval()
        model.requires_grad_(False)
        front.noise = None
        self._sync()
        return (front, model), step / steps_per_epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = []

        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.set_per_process_memory_fraction(0.84)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(
            np.asarray(X_train), dtype=torch.int16, device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train), dtype=torch.long, device=self.device
        )
        classes = int(y.max().item()) + 1

        base_front = LogMel(self.device, 80, 160, 400, 0.97, 0)
        base_front.prepare_noise(x)
        noise = base_front.noise
        del base_front

        self._sync()
        final_deadline = start + 4110.0
        first_start = time.monotonic()
        first_deadline = first_start + 0.48 * (final_deadline - first_start)

        result, first_epochs = self._train_model(
            x, y, classes, noise, 0, first_deadline, 150
        )
        if result is not None:
            self.models.append((result[0], result[1], 1.0))

        now = time.monotonic()
        epoch_time = (now - first_start) / max(first_epochs, 1.0)
        remaining = final_deadline - now
        estimated_epochs = remaining / max(epoch_time, 1e-3)

        if estimated_epochs >= 335:
            planned = 3
        elif estimated_epochs >= 185:
            planned = 2
        else:
            planned = 1

        for number in range(1, 4):
            now = time.monotonic()
            remaining = final_deadline - now
            if remaining < max(35.0, epoch_time * 24.0):
                break
            if number > planned:
                if remaining < epoch_time * 55.0:
                    break
                planned = number

            slots = planned - number + 1
            if slots == 1:
                deadline = final_deadline
            else:
                deadline = now + remaining / slots

            torch.manual_seed(self.seed + 1009 * number)
            model_start = time.monotonic()
            result, epochs = self._train_model(
                x, y, classes, noise, number, deadline, 150
            )
            if result is None:
                break

            weight = min(1.0, epochs / max(1.0, first_epochs * 0.68))
            self.models.append((result[0], result[1], weight))
            observed = (time.monotonic() - model_start) / max(epochs, 1.0)
            epoch_time = 0.5 * epoch_time + 0.5 * observed

            if number < 3:
                remaining = final_deadline - time.monotonic()
                slots_left = planned - number
                if remaining > (slots_left + 1) * epoch_time * 105.0:
                    planned = min(3, planned + 1)

        del x, y, noise
        if not self.models:
            raise RuntimeError("Training did not complete a minibatch")

        for _, model, _ in self.models:
            model.eval()
            model.requires_grad_(False)

        if self.device == "cuda":
            torch.cuda.empty_cache()
            dummy = torch.zeros(
                self.inference_batch, 16000, dtype=torch.int16, device=self.device
            )
            with torch.inference_mode():
                self._infer(dummy)
            self._sync()

        return self

    @torch.inference_mode()
    def _infer(self, x):
        scores = None
        n = len(x)
        for front, model, weight in self.models:
            original = front.features(x)
            views = [
                original,
                front.features(x, speed=0.965, shift=-160.0),
                front.features(x, speed=1.035, shift=160.0),
                front.features(x, shift=-480.0),
                front.features(x, shift=480.0),
            ]
            features = torch.cat(views, 0).contiguous(
                memory_format=torch.channels_last
            )
            logits = model(features).float().reshape(5, n, -1)
            logits = logits - logits.mean(2, keepdim=True)
            scale = logits.square().mean(2, keepdim=True).clamp_min(1e-6).sqrt()
            logits = logits / scale.pow(0.65)
            combined = (
                0.44 * logits[0]
                + 0.13 * (logits[1] + logits[2])
                + 0.15 * (logits[3] + logits[4])
            )
            if scores is None:
                scores = combined * weight
            else:
                scores.add_(combined, alpha=weight)

        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        batch = self.inference_batch
        predictions = []
        for i in range(0, n, batch):
            part = np.ascontiguousarray(X[i:i + batch])
            x = torch.as_tensor(part, dtype=torch.int16, device=self.device)
            size = len(x)
            if size < batch:
                x = F.pad(x, (0, 0, 0, batch - size))
            predictions.append(self._infer(x)[:size])

        return torch.cat(predictions).cpu().numpy()
