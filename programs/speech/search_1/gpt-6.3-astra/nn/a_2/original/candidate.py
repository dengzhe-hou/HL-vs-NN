import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFrontend:
    def __init__(self, device, bins, hop, window, preemphasis, mode):
        self.device = device
        self.bins = bins
        self.hop = hop
        self.window = window
        self.preemphasis = preemphasis
        self.mode = mode
        self.frames = 16000 // hop + 1
        self.win = torch.hann_window(window, device=device)
        edges = torch.linspace(
            math.log1p(25.0 / 700.0),
            math.log1p(7950.0 / 700.0),
            bins + 2,
            device=device,
        ).expm1() * 700.0
        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        bank = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = (
            bank / bank.sum(1, keepdim=True).clamp_min(1e-8)
        ).contiguous()
        self.samples = torch.arange(
            16000, dtype=torch.float32, device=device
        )[None]
        self.sample_indices = self.samples.long()
        self.time_axis = torch.arange(self.frames, device=device)[None, None]
        self.freq_axis = torch.arange(bins, device=device)[None, None]
        self.noise = None

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    @torch.no_grad()
    def prepare_noise(self, x):
        chunks = []
        for batch in x.split(1024):
            z = batch.float().reshape(-1, 8, 2000) / 32768.0
            energy = z.square().mean(-1)
            valid = energy > 1e-10
            idx = energy.masked_fill(~valid, 1e4).argmin(1)
            rows = torch.arange(len(z), device=self.device)
            q = z[rows, idx]
            e = energy[rows, idx]
            relative = e / energy.mean(1).clamp_min(1e-10)
            keep = (e > 1e-10) & (relative < 0.028)
            q = q[keep]
            q = q - q.mean(1, keepdim=True)
            q = q * q.square().mean(1, keepdim=True).clamp_min(1e-10).rsqrt()
            chunks.append(q.half())
        self.noise = torch.cat(chunks, 0).contiguous()
        return self.noise

    def resample(self, x, speed, shift):
        pos = (self.samples - 7999.5) * speed + 7999.5 - shift
        left = pos.floor()
        frac = pos - left
        idx = left.long()
        valid = (idx >= 0) & (idx < 16000)
        idx.clamp_(0, 15999)
        a = x.gather(1, idx)
        b = x.gather(1, (idx + 1).clamp_max_(15999))
        return torch.lerp(a, b, frac) * valid

    def augment_audio(self, x, strength):
        n = len(x)
        speed_range = 0.255 if self.mode != 2 else 0.285
        speed = torch.exp(
            (self.rand(n, 1) - 0.5) * (speed_range * strength)
        )
        speed = torch.where(self.rand(n, 1) < 0.78, speed, 1.0)
        shift = ((self.rand(n, 1) - 0.5) * (3000.0 * strength)).round()
        x = self.resample(x, speed, shift)

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()

        delay = torch.randint(120, 2400, (n, 1), device=self.device)
        pos = self.sample_indices - delay
        echo = x.gather(1, pos.clamp_min(0)) * (pos >= 0)
        gain = (0.06 + 0.30 * self.rand(n, 1)) * (
            self.rand(n, 1) < 0.24 * strength
        )
        gain = gain * torch.where(self.rand(n, 1) < 0.25, -1.0, 1.0)
        x = x + gain * echo

        if self.noise is not None and len(self.noise):
            ids = torch.randint(len(self.noise), (n, 4), device=self.device)
            q = self.noise[ids].float()
            noise = torch.cat((q, q.flip(-1)), -1).reshape(n, 16000)
            snr = 12.0 + 25.0 * self.rand(n, 1)
            amplitude = rms * torch.exp(-0.11512925465 * snr)
            amplitude = amplitude * (self.rand(n, 1) < 0.43 * strength)
            x = x + noise * amplitude

        snr = 18.0 + 28.0 * self.rand(n, 1)
        amplitude = rms * torch.exp(-0.11512925465 * snr)
        amplitude = amplitude * (self.rand(n, 1) < 0.30 * strength)
        x = x + torch.randn_like(x) * amplitude

        if self.mode == 2:
            clip = rms * (2.8 + 4.5 * self.rand(n, 1))
            clipped = torch.maximum(torch.minimum(x, clip), -clip)
            x = torch.where(self.rand(n, 1) < 0.12 * strength, clipped, x)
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
        floor = peak * 1e-8 + 1e-12
        return torch.log(mel + floor)

    def mask(self, axis, length, count, width, n):
        size = torch.randint(
            0, width + 1, (n, count, 1), device=self.device
        )
        start = (self.rand(n, count, 1) * (length + 1 - size)).floor()
        return ((axis >= start) & (axis < start + size)).any(1)

    def time_warp(self, z, strength):
        n = len(z)
        t = self.time_axis.float() / (self.frames - 1)
        pivot = 0.30 + 0.40 * self.rand(n, 1, 1)
        displacement = (self.rand(n, 1, 1) - 0.5) * (0.15 * strength)
        displacement = displacement * (self.rand(n, 1, 1) < 0.50)
        anchor = pivot + displacement
        pos = torch.where(
            t < pivot,
            t * anchor / pivot,
            anchor + (t - pivot) * (1.0 - anchor) / (1.0 - pivot),
        )
        pos = (pos * (self.frames - 1)).clamp_(0, self.frames - 1)
        left = pos.floor()
        frac = pos - left
        idx = left.long().expand(-1, self.bins, -1)
        a = z.gather(2, idx)
        b = z.gather(2, (idx + 1).clamp_max_(self.frames - 1))
        return torch.lerp(a, b, frac)

    def features(self, x, training=False, strength=1.0, speeds=None, shifts=None):
        n = len(x)
        x = x.float() / 32768.0
        if training:
            x = self.augment_audio(x, strength)
        elif speeds is not None:
            x = self.resample(x, speeds, shifts)

        z = self.spectrogram(x)

        if training:
            if self.mode != 0:
                z = self.time_warp(z, strength)
            eq = torch.randn(n, 1, 7, device=self.device)
            eq = F.interpolate(
                eq, size=self.bins, mode="linear", align_corners=True
            ).transpose(1, 2)
            eq = eq * (self.rand(n, 1, 1) < 0.65) * (0.85 * strength)
            z = z + eq

        z = z - z.mean((1, 2), keepdim=True)
        z = z * z.square().mean((1, 2), keepdim=True).clamp_min(1e-5).rsqrt()
        band_mean = z.mean(2, keepdim=True)

        if self.mode == 0:
            z = (z - 0.35 * band_mean).unsqueeze(1)
        elif self.mode == 1:
            centered = z - band_mean
            scale = centered.square().mean(2, keepdim=True)
            contrast = centered * (scale + 0.12).rsqrt()
            z = torch.stack((z - 0.20 * band_mean, contrast), 1)
        else:
            centered = z - band_mean
            local = F.avg_pool1d(
                z, kernel_size=15, stride=1, padding=7, count_include_pad=False
            )
            detail = (z - local) * 1.65
            z = torch.stack((z - 0.48 * band_mean, detail + 0.25 * centered), 1)

        if training:
            tw = max(2, int(self.frames * 0.125 * strength))
            fw = max(2, int(self.bins * 0.115 * strength))
            tm = self.mask(self.time_axis, self.frames, 2, tw, n)
            fm = self.mask(self.freq_axis, self.bins, 2, fw, n)
            mask = tm[:, None, :] | fm[:, :, None]
            z = z.masked_fill(mask[:, None], 0.0)

        return z.contiguous(memory_format=torch.channels_last)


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


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se=True, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(
            cout,
            cout,
            3,
            padding=(1, dilation),
            dilation=(1, dilation),
            bias=False,
        )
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
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            gate = torch.empty(
                (h.shape[0], 1, 1, 1), dtype=h.dtype, device=h.device
            ).bernoulli_(keep)
            h = h * gate / keep
        return F.silu(self.skip(x) + h)


class SpeechResNet(nn.Module):
    def __init__(
        self,
        classes,
        bins,
        mode,
        widths,
        depths,
        stem_stride,
        dropout,
        drop_path,
    ):
        super().__init__()
        self.mode = mode
        channels = 1 if mode == 0 else 2
        self.stem = nn.Sequential(
            nn.Conv2d(
                channels, widths[0], 5, stride=stem_stride, padding=2, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        if mode != 0:
            height = (bins + stem_stride[0] - 1) // stem_stride[0]
            self.freq_bias = nn.Parameter(torch.zeros(1, widths[0], height, 1))
            nn.init.normal_(self.freq_bias, std=0.015)
        else:
            self.freq_bias = None

        stages = []
        cin = widths[0]
        total = sum(depths)
        index = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            blocks = []
            for i in range(depth):
                if stage > 0 and i == 0:
                    stride = (2, 1) if stage == 3 and mode != 0 else (2, 2)
                else:
                    stride = (1, 1)
                dilation = 2 if mode == 2 and stage == 3 and i == 1 else 1
                blocks.append(
                    ResidualBlock(
                        cin,
                        cout,
                        stride,
                        drop_path * index / max(1, total - 1),
                        se=stage > 0,
                        dilation=dilation,
                    )
                )
                cin = cout
                index += 1
            stages.append(nn.Sequential(*blocks))
        self.body = nn.Sequential(*stages)

        projected = 320 if mode == 0 else 384
        self.proj = nn.Sequential(
            nn.Conv2d(cin, projected, 1, bias=False),
            nn.BatchNorm2d(projected),
            nn.SiLU(),
        )
        if mode == 2:
            self.attention = nn.Sequential(
                nn.Conv2d(projected, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )
        else:
            self.attention = None

        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * projected),
            nn.Dropout(dropout),
            nn.Linear(2 * projected, classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.75)
        if self.attention is not None:
            nn.init.zeros_(self.attention[-1].weight)
            nn.init.zeros_(self.attention[-1].bias)

    def forward(self, x):
        h = self.stem(x)
        if self.freq_bias is not None:
            h = h + self.freq_bias.to(h.dtype)
        h = self.proj(self.body(h))

        if self.attention is not None:
            weights = self.attention(h).float().flatten(2).softmax(2)
            weights = 0.60 * weights + 0.40 / weights.shape[2]
            h = h.float().flatten(2)
            mean = (h * weights).sum(2)
            second = (h.square() * weights).sum(2)
        else:
            h = h.float()
            mean = h.mean((2, 3))
            second = h.square().mean((2, 3))
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), 1))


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
        decay = min(0.989, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.values, self.source, 1.0 - decay)

    @torch.no_grad()
    def apply(self):
        torch._foreach_copy_(self.source, self.values)


class TrainingStep:
    def __init__(self, model, learning_rate, device):
        self.model = model
        self.device = device
        self.cuda = device == "cuda"
        self.params = list(model.parameters())
        decay = []
        no_decay = []
        for p in self.params:
            if p.ndim >= 2 and p is not model.freq_bias:
                decay.append(p)
            else:
                no_decay.append(p)
        if self.cuda:
            self.lr = torch.tensor(learning_rate, device=device, dtype=torch.float32)
        else:
            self.lr = learning_rate
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.025},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=self.cuda,
            capturable=self.cuda,
        )
        self.graph = None
        self.static_x = None
        self.static_target = None
        self.static_loss = None
        self.steps = 0

    def _step(self, x, target):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device,
            dtype=torch.bfloat16,
            enabled=self.cuda,
            cache_enabled=False,
        ):
            logits = self.model(x)
        loss = -(target * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 5.0, foreach=True)
        self.optimizer.step()
        return loss.detach()

    def __call__(self, x, target, lr):
        if self.cuda:
            self.lr.fill_(lr)
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
        if not self.cuda or self.steps < 10:
            self.steps += 1
            return self._step(x, target)

        if self.graph is None:
            self.static_x = torch.empty_like(x)
            self.static_target = torch.empty_like(target)
            self.static_x.copy_(x)
            self.static_target.copy_(target)
            self.optimizer.zero_grad(set_to_none=True)
            self.graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.current_stream()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_loss = self._step(self.static_x, self.static_target)
        else:
            self.static_x.copy_(x)
            self.static_target.copy_(target)
        self.graph.replay()
        self.steps += 1
        return self.static_loss


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8
        self.seed = 0

    def _configuration(self, number):
        configs = [
            (
                (80, 160, 400, 0.97, 0),
                (32, 64, 128, 256),
                (2, 3, 4, 2),
                (2, 1),
                0.22,
                0.075,
                0.0032,
            ),
            (
                (96, 128, 480, 0.0, 1),
                (48, 80, 144, 240),
                (2, 3, 4, 2),
                (2, 2),
                0.24,
                0.085,
                0.0030,
            ),
            (
                (64, 100, 320, 0.95, 2),
                (40, 80, 160, 256),
                (2, 3, 4, 2),
                (2, 2),
                0.23,
                0.080,
                0.0030,
            ),
            (
                (80, 128, 400, 0.97, 1),
                (48, 96, 160, 256),
                (2, 3, 5, 2),
                (2, 2),
                0.25,
                0.095,
                0.0029,
            ),
        ]
        return configs[number]

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _train_model(self, x, y, classes, noise, number, deadline, max_epochs):
        config = self._configuration(number)
        front_args, widths, depths, stride, dropout, drop_path, max_lr = config
        front = AudioFrontend(self.device, *front_args)
        front.noise = noise
        model = SpeechResNet(
            classes,
            front.bins,
            front.mode,
            widths,
            depths,
            stride,
            dropout,
            drop_path,
        ).to(device=self.device, memory_format=torch.channels_last)
        model.train()

        batch = 256 if self.device == "cuda" else min(128, len(x))
        steps_per_epoch = (len(x) + batch - 1) // batch
        train_step = TrainingStep(model, max_lr * 0.08, self.device)
        ema = WeightAverage(model)
        counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
        exponent = (0.22, 0.14, 0.25, 0.10)[number]
        weights = (counts.mean() / counts).pow(exponent)
        weights = weights / ((weights * counts).sum() / counts.sum())
        smoothing = (0.022, 0.018, 0.025, 0.015)[number]
        targets = torch.eye(classes, device=self.device)
        targets = targets * (1.0 - smoothing) + smoothing / classes
        targets = targets * weights[:, None]

        self._sync()
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        step = 0
        epoch = 0
        finished = False
        last_time = start
        seconds_per_step = None
        clock_progress = 0.0
        total_steps = max_epochs * steps_per_epoch
        rng = np.random.default_rng(self.seed + 1931 * (number + 1))
        beta = (0.35, 0.30, 0.40, 0.28)[number]
        base_mix = (0.46, 0.42, 0.48, 0.40)[number]

        while epoch < max_epochs and not finished:
            permutation = torch.randperm(len(x), device=self.device)
            padding = steps_per_epoch * batch - len(x)
            if padding:
                extra = torch.randint(len(x), (padding,), device=self.device)
                permutation = torch.cat((permutation, extra))
            mix_values = rng.beta(beta, beta, size=steps_per_epoch)
            mix_values = np.minimum(mix_values, 1.0 - mix_values)
            mix_flags = rng.random(steps_per_epoch)

            for j, idx in enumerate(permutation.split(batch)):
                if step % 32 == 0:
                    self._sync()
                    now = time.monotonic()
                    if step:
                        observed = (now - last_time) / 32.0
                        if seconds_per_step is None:
                            seconds_per_step = observed
                        else:
                            seconds_per_step = (
                                0.82 * seconds_per_step + 0.18 * observed
                            )
                    last_time = now
                    if now >= deadline - 2.0:
                        finished = True
                        break
                    clock_progress = (now - start) / budget

                estimated = clock_progress
                if seconds_per_step is not None:
                    estimated += (step % 32) * seconds_per_step / budget
                progress = min(1.0, max(step / total_steps, estimated))

                warmup_steps = 5 * steps_per_epoch
                if seconds_per_step is not None:
                    expected_steps = min(
                        total_steps, budget / max(seconds_per_step, 1e-6)
                    )
                    warmup_steps = min(
                        warmup_steps, max(32.0, 0.085 * expected_steps)
                    )
                if step < warmup_steps:
                    lr = max_lr * (0.07 + 0.93 * step / warmup_steps)
                else:
                    warmup_progress = min(
                        0.12,
                        max(
                            warmup_steps / total_steps,
                            warmup_steps * (seconds_per_step or 0.0) / budget,
                        ),
                    )
                    phase = max(
                        0.0,
                        (progress - warmup_progress) / (1.0 - warmup_progress),
                    )
                    lr = max_lr * (
                        0.010 + 0.990 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                decay = min(1.0, max(0.0, (progress - 0.78) / 0.22))
                strength = 1.0 - 0.52 * decay
                mix_probability = base_mix * min(
                    1.0, max(0.0, (0.90 - progress) / 0.20)
                )
                mix = (
                    float(mix_values[j])
                    if mix_flags[j] < mix_probability
                    else 0.0
                )

                with torch.no_grad():
                    a = front.features(x[idx], training=True, strength=strength)
                    target = targets[y[idx]]
                    if mix > 0.012:
                        a = torch.lerp(a, a.flip(0), mix)
                        target = torch.lerp(target, target.flip(0), mix)

                loss = train_step(a, target, lr)
                step += 1
                if step % 4 == 0:
                    ema.update()
                if progress >= 1.0:
                    finished = True
                    break

            epoch += 1
            if step and not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite training loss")

        if not step:
            return None, 0.0
        self._sync()
        if ema.steps:
            ema.apply()
        model.eval()
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        front.noise = None
        self._sync()
        del train_step, ema
        return (front, model), step / steps_per_epoch

    def _train_on_stream(self, *args):
        if self.device != "cuda":
            return self._train_model(*args)
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            result = self._train_model(*args)
        current.wait_stream(stream)
        return result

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
            torch.cuda.set_per_process_memory_fraction(0.85)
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
        base_front = AudioFrontend(self.device, 80, 160, 400, 0.97, 0)
        noise = base_front.prepare_noise(x)
        del base_front
        self._sync()

        final_deadline = start + 4100.0
        first_start = time.monotonic()
        first_deadline = first_start + 0.445 * (final_deadline - first_start)
        result, first_epochs = self._train_on_stream(
            x, y, classes, noise, 0, first_deadline, 155
        )
        if result is not None:
            self.models.append((result[0], result[1], 1.0))

        now = time.monotonic()
        first_duration = now - first_start
        epoch_time = first_duration / max(first_epochs, 1.0)
        remaining = final_deadline - now

        if remaining > 30.0:
            if remaining > epoch_time * 150.0:
                second_fraction = 0.515
            elif remaining > epoch_time * 112.0:
                second_fraction = 0.57
            else:
                second_fraction = 1.0
            second_deadline = now + remaining * second_fraction
            torch.manual_seed(self.seed + 1009)
            result, second_epochs = self._train_on_stream(
                x, y, classes, noise, 1, second_deadline, 155
            )
            if result is not None:
                weight = min(1.0, second_epochs / max(1.0, 0.65 * first_epochs))
                self.models.append((result[0], result[1], weight))
            second_duration = time.monotonic() - now
            second_epoch_time = second_duration / max(second_epochs, 1.0)
        else:
            second_epoch_time = epoch_time
            second_epochs = 0.0

        now = time.monotonic()
        remaining = final_deadline - now
        expected_epoch = 0.5 * (epoch_time + second_epoch_time)

        if remaining > max(75.0, 32.0 * expected_epoch):
            reserve_fourth = remaining > 200.0 * expected_epoch
            third_deadline = (
                now + 0.50 * remaining if reserve_fourth else final_deadline
            )
            torch.manual_seed(self.seed + 2017)
            result, third_epochs = self._train_on_stream(
                x, y, classes, noise, 2, third_deadline, 155
            )
            if result is not None:
                reference = max(1.0, 0.67 * max(first_epochs, second_epochs))
                weight = min(1.0, third_epochs / reference)
                self.models.append((result[0], result[1], weight))

        remaining = final_deadline - time.monotonic()
        if remaining > max(90.0, 45.0 * expected_epoch):
            torch.manual_seed(self.seed + 3019)
            result, fourth_epochs = self._train_on_stream(
                x, y, classes, noise, 3, final_deadline, 155
            )
            if result is not None:
                reference = max(1.0, 0.70 * max(first_epochs, second_epochs))
                weight = min(0.95, fourth_epochs / reference)
                self.models.append((result[0], result[1], weight))

        del x, y, noise
        if not self.models:
            raise RuntimeError("Training did not complete a minibatch")

        for _, model, _ in self.models:
            model.eval()
            model.requires_grad_(False)

        self.view_speeds = torch.tensor(
            [1.0, 0.967, 1.033, 0.985, 1.015],
            dtype=torch.float32,
            device=self.device,
        )
        self.view_shifts = torch.tensor(
            [0.0, 0.0, 0.0, -240.0, 240.0],
            dtype=torch.float32,
            device=self.device,
        )
        self.view_weights = torch.tensor(
            [0.44, 0.14, 0.14, 0.14, 0.14],
            dtype=torch.float32,
            device=self.device,
        )
        self.views = len(self.view_weights)
        self.speeds = self.view_speeds.repeat(self.inference_batch).view(-1, 1)
        self.shifts = self.view_shifts.repeat(self.inference_batch).view(-1, 1)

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
        batch = len(x)
        expanded = x[:, None, :].expand(-1, self.views, -1).reshape(-1, 16000)
        scores = None
        for front, model, weight in self.models:
            features = front.features(
                expanded, speeds=self.speeds, shifts=self.shifts
            )
            logits = model(features).float().reshape(batch, self.views, -1)
            logits = logits - logits.mean(2, keepdim=True)
            logits = (logits * self.view_weights[None, :, None]).sum(1)
            scale = logits.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()
            logits = logits / scale.clamp_min(0.45).sqrt()
            if scores is None:
                scores = logits * weight
            else:
                scores.add_(logits, alpha=weight)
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
