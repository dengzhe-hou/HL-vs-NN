import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LogMel:
    def __init__(self, device, bins, hop, window, preemphasis):
        self.device = device
        self.bins = bins
        self.hop = hop
        self.window = window
        self.preemphasis = preemphasis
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
        self.filters = (filters / filters.sum(1, keepdim=True).clamp_min(1e-8)).contiguous()
        self.samples = torch.arange(16000, device=device, dtype=torch.float32)[None]
        self.frames = 16000 // hop + 1
        self.time_axis = torch.arange(self.frames, device=device)[None, None]
        self.freq_axis = torch.arange(bins, device=device)[None, None]
        self.noise = None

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
            keep = (e > 1e-10) & (relative < 0.035)
            q = q[keep]
            q = q - q.mean(1, keepdim=True)
            q = q * q.square().mean(1, keepdim=True).clamp_min(1e-10).rsqrt()
            chunks.append(q.half())
        self.noise = torch.cat(chunks, 0).contiguous()

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    def resample(self, x, speed, shift):
        pos = (self.samples - 7999.5) * speed + 7999.5 - shift
        left = pos.floor()
        frac = pos - left
        idx = left.long()
        valid = (idx >= 0) & (idx < 15999)
        idx.clamp_(0, 15998)
        a = x.gather(1, idx)
        b = x.gather(1, idx + 1)
        return torch.lerp(a, b, frac) * valid

    def augment_audio(self, x, strength):
        n = len(x)
        speed = 1.0 + (self.rand(n, 1) - 0.5) * (0.24 * strength)
        speed = torch.where(self.rand(n, 1) < 0.75, speed, 1.0)
        shift = ((self.rand(n, 1) - 0.5) * (3000.0 * strength)).round()
        x = self.resample(x, speed, shift)

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()

        delay = torch.randint(160, 2400, (n, 1), device=self.device)
        pos = self.samples.long() - delay
        echo = x.gather(1, pos.clamp_min(0)) * (pos >= 0)
        gain = (0.07 + 0.29 * self.rand(n, 1)) * (self.rand(n, 1) < 0.24 * strength)
        gain = gain * torch.where(self.rand(n, 1) < 0.25, -1.0, 1.0)
        x = x + gain * echo

        if self.noise is not None and len(self.noise) > 0:
            ids = torch.randint(len(self.noise), (n, 8), device=self.device)
            noise = self.noise[ids].float().reshape(n, 16000)
            snr = 13.0 + 24.0 * self.rand(n, 1)
            amplitude = rms * torch.exp(-0.11512925465 * snr)
            amplitude = amplitude * (self.rand(n, 1) < 0.43 * strength)
            x = x + noise * amplitude

        snr = 19.0 + 26.0 * self.rand(n, 1)
        amplitude = rms * torch.exp(-0.11512925465 * snr)
        amplitude = amplitude * (self.rand(n, 1) < 0.30 * strength)
        x = x + torch.randn_like(x) * amplitude
        return x

    def spectrogram(self, x):
        if self.preemphasis:
            x = torch.cat((x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), 1)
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
        size = torch.randint(0, width + 1, (n, count, 1), device=self.device)
        start = (self.rand(n, count, 1) * (length + 1 - size)).floor()
        return ((axis >= start) & (axis < start + size)).any(1)

    def features(self, x, training=False, strength=1.0, speed=1.0):
        n = len(x)
        x = x.float() / 32768.0
        if training:
            x = self.augment_audio(x, strength)
        elif speed != 1.0:
            x = self.resample(x, speed, 0.0)

        z = self.spectrogram(x)

        if training:
            eq = torch.randn(n, 1, 6, device=self.device)
            eq = F.interpolate(eq, size=self.bins, mode="linear", align_corners=True)
            eq = eq.transpose(1, 2)
            eq = eq * (self.rand(n, 1, 1) < 0.65) * (0.85 * strength)
            z = z + eq

        mean = z.mean((1, 2), keepdim=True)
        z = z - mean
        z = z * z.square().mean((1, 2), keepdim=True).clamp_min(1e-5).rsqrt()
        z = z - 0.35 * z.mean(2, keepdim=True)

        if training:
            tw = max(2, int(self.frames * 0.135 * strength))
            fw = max(2, int(self.bins * 0.115 * strength))
            tm = self.mask(self.time_axis, self.frames, 2, tw, n)
            fm = self.mask(self.freq_axis, self.bins, 2, fw, n)
            mask = tm[:, None, :] | fm[:, :, None]
            z = z.masked_fill(mask, 0.0)

        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)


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
    def __init__(self, cin, cout, stride, drop, se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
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


class SpeechResNet(nn.Module):
    def __init__(self, classes, widths, depths, stem_stride, dropout, drop_path):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, widths[0], 5, stride=stem_stride, padding=2, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )
        blocks = []
        cin = widths[0]
        total = sum(depths)
        index = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for i in range(depth):
                stride = (2, 2) if stage > 0 and i == 0 else (1, 1)
                blocks.append(
                    ResidualBlock(
                        cin,
                        cout,
                        stride,
                        drop_path * index / max(1, total - 1),
                        se=stage > 0,
                    )
                )
                cin = cout
                index += 1
        self.body = nn.Sequential(*blocks)
        self.proj = nn.Sequential(
            nn.Conv2d(cin, 320, 1, bias=False),
            nn.BatchNorm2d(320),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(640),
            nn.Dropout(dropout),
            nn.Linear(640, classes),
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

    def forward(self, x):
        h = self.proj(self.body(self.stem(x)))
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
        decay = min(0.987, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.values, self.source, 1.0 - decay)

    @torch.no_grad()
    def apply(self):
        torch._foreach_copy_(self.source, self.values)


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 16

    def _configuration(self, number):
        configs = [
            (
                (80, 160, 400, 0.97),
                (32, 64, 128, 256),
                (2, 3, 4, 2),
                (2, 1),
                0.22,
                0.075,
            ),
            (
                (96, 128, 480, 0.0),
                (48, 80, 144, 240),
                (2, 3, 4, 2),
                (2, 2),
                0.24,
                0.085,
            ),
            (
                (64, 128, 400, 0.95),
                (40, 80, 160, 256),
                (2, 3, 5, 2),
                (2, 2),
                0.22,
                0.08,
            ),
        ]
        return configs[number]

    def _make_optimizer(self, model, lr):
        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.025},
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
        front_args, widths, depths, stride, dropout, drop_path = config
        front = LogMel(self.device, *front_args)
        front.noise = noise
        model = SpeechResNet(classes, widths, depths, stride, dropout, drop_path)
        model = model.to(device=self.device, memory_format=torch.channels_last)
        model.train()

        batch = 256
        steps_per_epoch = (len(x) + batch - 1) // batch
        max_lr = 0.0032
        opt = self._make_optimizer(model, max_lr)
        ema = WeightAverage(model)
        counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
        weights = (counts.mean() / counts).pow(0.22)
        weights = weights / weights.mean()

        self._sync()
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        progress = 0.0
        step = 0
        epoch = 0
        finished = False
        last_time = start
        seconds_per_step = None
        mix_generator = np.random.default_rng(self.seed + 1931 * (number + 1))

        while epoch < max_epochs and not finished:
            permutation = torch.randperm(len(x), device=self.device)
            mix_values = mix_generator.beta(0.35, 0.35, size=steps_per_epoch)
            mix_values = np.minimum(mix_values, 1.0 - mix_values)
            mix_flags = mix_generator.random(steps_per_epoch)
            for j, idx in enumerate(permutation.split(batch)):
                if len(idx) < 2:
                    continue

                if step % 32 == 0:
                    self._sync()
                    now = time.monotonic()
                    if step:
                        observed = (now - last_time) / 32.0
                        if seconds_per_step is None:
                            seconds_per_step = observed
                        else:
                            seconds_per_step = 0.8 * seconds_per_step + 0.2 * observed
                    last_time = now
                    if now >= deadline - 2.0:
                        finished = True
                        break
                    clock_progress = (now - start) / budget
                    progress = max(progress, clock_progress)

                epoch_progress = step / (max_epochs * steps_per_epoch)
                progress = min(1.0, max(progress, epoch_progress))
                warmup = min(0.075, 5.0 / max_epochs)
                if seconds_per_step is not None:
                    warmup = min(
                        0.10,
                        max(warmup, 3.0 * steps_per_epoch * seconds_per_step / budget),
                    )
                if progress < warmup:
                    lr = max_lr * (0.08 + 0.92 * progress / warmup)
                else:
                    phase = (progress - warmup) / (1.0 - warmup)
                    lr = max_lr * (0.012 + 0.988 * 0.5 * (1.0 + math.cos(math.pi * phase)))
                for group in opt.param_groups:
                    group["lr"] = lr

                strength = 1.0 - 0.45 * max(0.0, (progress - 0.82) / 0.18)
                mix_probability = 0.48 * min(1.0, max(0.0, (0.91 - progress) / 0.17))
                mix = float(mix_values[j]) if mix_flags[j] < mix_probability else 0.0

                with torch.no_grad():
                    a = front.features(x[idx], training=True, strength=strength)
                    target = y[idx]
                    if mix > 0.015:
                        a = torch.lerp(a, a.flip(0), mix)
                        other = target.flip(0)
                    else:
                        mix = 0.0

                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device,
                    dtype=torch.bfloat16,
                    enabled=self.device == "cuda",
                ):
                    logits = model(a)
                    loss = F.cross_entropy(
                        logits, target, weight=weights, label_smoothing=0.025
                    )
                    if mix:
                        loss = loss * (1.0 - mix) + mix * F.cross_entropy(
                            logits, other, weight=weights, label_smoothing=0.025
                        )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
                opt.step()
                step += 1
                if step % 4 == 0:
                    ema.update()
                if seconds_per_step is not None:
                    progress += max(
                        1.0 / (max_epochs * steps_per_epoch),
                        seconds_per_step / budget,
                    )
                else:
                    progress = max(progress, step / (max_epochs * steps_per_epoch))
                if progress >= 1.0:
                    finished = True
                    break

            epoch += 1
            if step and not torch.isfinite(loss.detach()).item():
                raise FloatingPointError("Non-finite training loss")

        if step == 0:
            return None, 0.0
        if ema.steps:
            ema.apply()
        model.eval()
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
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(np.asarray(X_train), dtype=torch.int16, device=self.device)
        y = torch.as_tensor(np.asarray(y_train), dtype=torch.long, device=self.device)
        classes = int(y.max().item()) + 1

        base_front = LogMel(self.device, 80, 160, 400, 0.97)
        base_front.prepare_noise(x)
        noise = base_front.noise
        del base_front

        self._sync()
        final_deadline = start + 4110.0
        first_start = time.monotonic()
        first_deadline = first_start + 0.51 * (final_deadline - first_start)
        result, first_epochs = self._train_model(
            x, y, classes, noise, 0, first_deadline, 155
        )
        if result is not None:
            self.models.append((result[0], result[1], 1.0))

        now = time.monotonic()
        first_duration = now - first_start
        remaining = final_deadline - now
        epoch_time = first_duration / max(first_epochs, 1.0)
        reserve_third = remaining > epoch_time * 205.0
        if reserve_third:
            second_deadline = now + remaining * 0.54
        else:
            second_deadline = final_deadline

        if remaining > 30.0:
            torch.manual_seed(self.seed + 1009)
            result, second_epochs = self._train_model(
                x, y, classes, noise, 1, second_deadline, 155
            )
            if result is not None:
                weight = min(1.0, second_epochs / max(1.0, first_epochs * 0.65))
                self.models.append((result[0], result[1], weight))

        remaining = final_deadline - time.monotonic()
        if remaining > max(90.0, epoch_time * 35.0):
            torch.manual_seed(self.seed + 2017)
            result, third_epochs = self._train_model(
                x, y, classes, noise, 2, final_deadline, 155
            )
            if result is not None:
                weight = min(1.0, third_epochs / max(1.0, first_epochs * 0.75))
                self.models.append((result[0], result[1], weight))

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
        for front, model, weight in self.models:
            features = front.features(x)
            logits = model(features).float()
            logits = logits - logits.mean(1, keepdim=True)
            logits = logits / logits.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()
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
