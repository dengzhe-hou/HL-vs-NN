import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFrontend:
    def __init__(self, device, bins, hop, window, preemphasis, cmn):
        self.device = device
        self.bins = bins
        self.hop = hop
        self.window = window
        self.preemphasis = preemphasis
        self.cmn = cmn
        self.frames = 16000 // hop + 1
        self.noise = None

        window_tensor = torch.hann_window(window, device=device)
        left = (512 - window) // 2
        self.win = F.pad(window_tensor, (left, 512 - window - left))
        edges = torch.linspace(
            math.log1p(25.0 / 700.0),
            math.log1p(7900.0 / 700.0),
            bins + 2,
            device=device,
        ).expm1() * 700.0
        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.filters = filters.t().contiguous()
        self.samples = torch.arange(
            16000, dtype=torch.float32, device=device
        )[None, :]
        self.sample_indices = torch.arange(16000, device=device)[None, :]
        self.time_axis = torch.arange(
            self.frames, dtype=torch.float32, device=device
        )[None, None, :]
        self.freq_axis = torch.arange(
            bins, dtype=torch.float32, device=device
        )[None, None, :]

    def rand(self, *shape):
        return torch.rand(shape, device=self.device)

    @torch.no_grad()
    def prepare_noise(self, x):
        parts = []
        for batch in x.split(1024):
            z = batch.float().reshape(-1, 8, 2000) * (1.0 / 32768.0)
            z = z - z.mean(2, keepdim=True)
            energy = z.square().mean(2)
            valid = energy > 1e-10
            idx = energy.masked_fill(~valid, 1e5).argmin(1)
            rows = torch.arange(len(z), device=self.device)
            q = z[rows, idx]
            e = energy[rows, idx]
            relative = e / energy.mean(1).clamp_min(1e-10)
            peak_ratio = q.abs().amax(1) * e.clamp_min(1e-10).rsqrt()
            keep = (e > 1e-10) & (relative < 0.032) & (peak_ratio < 11.0)
            q = q[keep]
            q = q * q.square().mean(1, keepdim=True).clamp_min(1e-10).rsqrt()
            parts.append(q.half())
        self.noise = torch.cat(parts, dim=0).contiguous()
        return self.noise

    def resample(self, x, speed, shift):
        position = (self.samples - 7999.5) * speed + 7999.5 - shift
        base = position.floor()
        fraction = position - base
        valid = (position >= 0.0) & (position <= 15999.0)
        index = base.long().clamp_(0, 15999)
        a = x.gather(1, index)
        b = x.gather(1, (index + 1).clamp_max_(15999))
        return torch.lerp(a, b, fraction) * valid

    def augment_audio(self, x, strength):
        n = x.shape[0]
        speed = 1.0 + (self.rand(n, 1) - 0.5) * (0.245 * strength)
        speed = torch.where(self.rand(n, 1) < 0.78, speed, 1.0)
        shift = ((self.rand(n, 1) - 0.5) * (2800.0 * strength)).round()
        x = self.resample(x, speed, shift)
        rms = x.square().mean(1, keepdim=True).clamp_min(1e-9).sqrt()

        delay = torch.randint(100, 2100, (n, 1), device=self.device)
        pos = self.sample_indices - delay
        echo = x.gather(1, pos.clamp_min(0)) * (pos >= 0)
        gain = (0.055 + 0.275 * self.rand(n, 1))
        gain = gain * (self.rand(n, 1) < 0.26 * strength)
        gain = gain * torch.where(self.rand(n, 1) < 0.3, -1.0, 1.0)
        x = x + gain * echo

        if self.noise is not None and self.noise.shape[0]:
            ids = torch.randint(
                self.noise.shape[0], (n, 8), device=self.device
            )
            same = self.rand(n, 1) < 0.42
            ids = torch.where(same, ids[:, :1], ids)
            noise = self.noise[ids].float().reshape(n, 16000)
            snr = 13.0 + 25.0 * self.rand(n, 1)
            amplitude = rms * torch.exp(-0.11512925465 * snr)
            amplitude = amplitude * (self.rand(n, 1) < 0.44 * strength)
            x = x + noise * amplitude

        snr = 20.0 + 27.0 * self.rand(n, 1)
        amplitude = rms * torch.exp(-0.11512925465 * snr)
        amplitude = amplitude * (self.rand(n, 1) < 0.27 * strength)
        x = x + torch.randn_like(x) * amplitude
        return x

    def spectrogram(self, x):
        if self.preemphasis:
            x = torch.cat(
                (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1
            )
        x = F.pad(x.unsqueeze(1), (256, 256), mode="reflect").squeeze(1)
        frames = x.unfold(1, 512, self.hop) * self.win
        spectrum = torch.fft.rfft(frames, n=512, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2)
        peak = mel.amax((1, 2), keepdim=True)
        return torch.log(mel + peak * 1e-8 + 1e-12)

    def warp_time(self, z, strength):
        n = z.shape[0]
        center = (self.frames - 1) * 0.5
        rate = (self.rand(n, 1, 1) - 0.5) * (0.25 * strength)
        rate = rate * (self.rand(n, 1, 1) < 0.47)
        position = (self.time_axis - center) * (1.0 + rate) + center
        position = position.clamp(0.0, float(self.frames - 1))
        left = position.floor()
        fraction = position - left
        index = left.long().expand(-1, self.bins, -1)
        a = z.gather(2, index)
        b = z.gather(2, (index + 1).clamp_max_(self.frames - 1))
        return torch.lerp(a, b, fraction)

    def mask(self, axis, length, count, width, n, strength):
        size = (self.rand(n, count, 1) * (width * strength + 1.0)).floor()
        start = (self.rand(n, count, 1) * (length + 1.0 - size)).floor()
        return ((axis >= start) & (axis < start + size)).any(dim=1)

    def normalize(self, z):
        z = z - z.mean((1, 2), keepdim=True)
        z = z * z.square().mean((1, 2), keepdim=True).clamp_min(1e-5).rsqrt()
        z = z - self.cmn * z.mean(2, keepdim=True)
        return z

    def features(self, x, training=False, strength=1.0, speed=None, shift=None):
        n = x.shape[0]
        x = x.float() * (1.0 / 32768.0)
        if training:
            x = self.augment_audio(x, strength)
        elif speed is not None:
            x = self.resample(x, speed, shift)

        z = self.spectrogram(x)

        if training:
            z = self.warp_time(z, strength)
            eq = torch.randn((n, 1, 7), device=self.device)
            eq = F.interpolate(
                eq, size=self.bins, mode="linear", align_corners=True
            ).transpose(1, 2)
            eq = eq * (self.rand(n, 1, 1) < 0.65) * (0.85 * strength)
            z = z + eq

        z = self.normalize(z)

        if training:
            tm = self.mask(
                self.time_axis, self.frames, 2,
                self.frames * 0.145, n, strength
            )
            fm = self.mask(
                self.freq_axis, self.bins, 2,
                self.bins * 0.115, n, strength
            )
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
    def __init__(self, cin, cout, stride, drop, se=True, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=(1, dilation),
            dilation=(1, dilation), bias=False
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
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            gate = torch.empty(
                (h.shape[0], 1, 1, 1), device=h.device, dtype=h.dtype
            ).bernoulli_(keep)
            h = h * gate * (1.0 / keep)
        return F.silu(self.skip(x) + h)


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, (1, 5), padding=(0, 2 * dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels, channels, (1, 3), padding=(0, 1), bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SqueezeExcite(channels)
        self.drop = drop

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            gate = torch.empty(
                (h.shape[0], 1, 1, 1), device=h.device, dtype=h.dtype
            ).bernoulli_(keep)
            h = h * gate * (1.0 / keep)
        return F.silu(x + h)


class StatisticsHead(nn.Module):
    def __init__(self, channels, classes, dropout, attention):
        super().__init__()
        self.attention = attention
        if attention:
            self.att = nn.Sequential(
                nn.Conv2d(channels, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )
        self.head = nn.Sequential(
            nn.BatchNorm1d(channels * 2),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, classes),
        )

    def forward(self, x):
        if self.attention:
            scores = self.att(x).float().flatten(2)
            weights = F.softmax(scores, dim=-1)
            weights = 0.75 * weights + 0.25 / weights.shape[-1]
            h = x.float().flatten(2)
            mean = (h * weights).sum(2)
            second = (h.square() * weights).sum(2)
        else:
            h = x.float()
            mean = h.mean((2, 3))
            second = h.square().mean((2, 3))
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class SpeechResNet(nn.Module):
    def __init__(
        self, classes, bins, widths, depths, stem_stride,
        dropout, drop_path, temporal=False, attention=False
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                1, widths[0], 5, stride=stem_stride, padding=2, bias=False
            ),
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
        frequency = (bins + stem_stride[0] - 1) // stem_stride[0]

        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            if temporal and stage == len(widths) - 1:
                blocks.extend([
                    nn.Conv2d(cin, cout, (frequency, 1), bias=False),
                    nn.BatchNorm2d(cout),
                    nn.SiLU(),
                ])
                for i in range(depth):
                    blocks.append(
                        TemporalBlock(
                            cout, 1 if i % 2 == 0 else 2,
                            drop_path * index / max(1, total - 1)
                        )
                    )
                    index += 1
                cin = cout
                continue

            for i in range(depth):
                stride = (1, 1)
                if stage > 0 and i == 0:
                    stride = (2, 2)
                    frequency = (frequency + 1) // 2
                blocks.append(
                    ResidualBlock(
                        cin, cout, stride,
                        drop_path * index / max(1, total - 1),
                        se=stage > 0,
                    )
                )
                cin = cout
                index += 1

        self.body = nn.Sequential(*blocks)
        projection = 320 if not temporal else 384
        self.proj = nn.Sequential(
            nn.Conv2d(cin, projection, 1, bias=False),
            nn.BatchNorm2d(projection),
            nn.SiLU(),
        )
        self.head = StatisticsHead(projection, classes, dropout, attention)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, (ResidualBlock, TemporalBlock)):
                nn.init.constant_(module.bn2.weight, 0.75)

    def forward(self, x):
        return self.head(self.proj(self.body(self.stem(x))))


class WeightAverage:
    def __init__(self, model):
        self.source = [
            tensor.detach()
            for tensor in model.state_dict().values()
            if tensor.is_floating_point()
        ]
        self.values = [tensor.clone() for tensor in self.source]
        self.steps = 0

    @torch.no_grad()
    def update(self):
        self.steps += 1
        decay = min(0.988, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.values, self.source, 1.0 - decay)

    @torch.no_grad()
    def apply(self):
        torch._foreach_copy_(self.source, self.values)


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8
        self.seed = 0

    def _configuration(self, number):
        configs = [
            (
                (80, 160, 400, 0.97, 0.35),
                (32, 64, 128, 256),
                (2, 3, 4, 2),
                (2, 1),
                0.22,
                0.075,
                False,
                False,
                0.0032,
                0.20,
            ),
            (
                (96, 128, 480, 0.0, 0.42),
                (48, 80, 144, 240),
                (2, 3, 4, 2),
                (2, 2),
                0.24,
                0.085,
                False,
                True,
                0.0030,
                0.14,
            ),
            (
                (80, 128, 400, 0.95, 0.50),
                (40, 80, 160, 256),
                (2, 3, 4, 3),
                (2, 2),
                0.24,
                0.080,
                True,
                False,
                0.0030,
                0.24,
            ),
            (
                (64, 128, 320, 0.96, 0.25),
                (40, 80, 160, 256),
                (2, 3, 5, 2),
                (2, 2),
                0.22,
                0.080,
                False,
                False,
                0.0031,
                0.18,
            ),
        ]
        return configs[number]

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _make_optimizer(self, model, lr):
        decay = []
        no_decay = []
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                decay.append(parameter)
            else:
                no_decay.append(parameter)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.026},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=self.device == "cuda",
            capturable=self.device == "cuda",
        )

    def _train_model(self, x, y, classes, noise, number, deadline, max_epochs):
        (
            front_args, widths, depths, stride, dropout, drop_path,
            temporal, attention, max_lr, weight_power
        ) = self._configuration(number)

        front = AudioFrontend(self.device, *front_args)
        front.noise = noise
        model = SpeechResNet(
            classes, front.bins, widths, depths, stride,
            dropout, drop_path, temporal, attention
        ).to(device=self.device, memory_format=torch.channels_last)
        model.train()

        n = x.shape[0]
        batch = min(256, n)
        if batch < 2:
            raise ValueError("At least two training examples are required")

        steps_per_epoch = (n + batch - 1) // batch
        total_steps = max_epochs * steps_per_epoch
        cuda = self.device == "cuda"
        lr_tensor = torch.tensor(
            max_lr * 0.08, device=self.device, dtype=torch.float32
        )
        opt = self._make_optimizer(model, lr_tensor if cuda else max_lr * 0.08)
        ema = WeightAverage(model)

        counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
        weights = (counts.mean() / counts).pow(weight_power)
        weights = weights / weights.mean()
        smoothing = 0.022 if number != 2 else 0.018
        labels = F.one_hot(y, num_classes=classes).float()
        labels.mul_(1.0 - smoothing).add_(smoothing / classes)

        indices = torch.empty(batch, device=self.device, dtype=torch.long)
        strength = torch.ones((), device=self.device)
        mix_probability = torch.full((), 0.46, device=self.device)
        parameters = list(model.parameters())

        def training_step():
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                audio = x.index_select(0, indices)
                features = front.features(
                    audio, training=True, strength=strength
                )
                target = labels.index_select(0, indices)
                mix = torch.rand((batch, 1), device=self.device)
                mix = mix.square() * mix * 0.5
                mix = mix * (
                    torch.rand((batch, 1), device=self.device) < mix_probability
                )
                mix = torch.where(mix > 0.012, mix, 0.0)
                features = torch.lerp(
                    features, features.flip(0), mix[:, :, None, None]
                )
                target = torch.lerp(target, target.flip(0), mix)

            with torch.autocast(
                device_type=self.device,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(features)
                loss = F.cross_entropy(logits.float(), target, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
            opt.step()
            return loss.detach()

        self._sync()
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        step = 0
        finished = False
        seconds_per_step = None
        last_time = start
        last_step = 0
        graph = None
        graph_loss = None
        capture_at = 8
        interval = 32
        progress = 0.0
        warmup_steps = min(5 * steps_per_epoch, max(1, total_steps // 12))
        last_loss = None
        epoch = 0

        while epoch < max_epochs and not finished:
            permutation = torch.randperm(n, device=self.device)
            extra = steps_per_epoch * batch - n
            if extra:
                permutation = torch.cat((permutation, permutation[:extra]))
            permutation = permutation.view(steps_per_epoch, batch)

            for j in range(steps_per_epoch):
                if step % interval == 0:
                    self._sync()
                    now = time.monotonic()
                    if step > last_step:
                        observed = (now - last_time) / (step - last_step)
                        if seconds_per_step is None:
                            seconds_per_step = observed
                        else:
                            seconds_per_step = (
                                0.82 * seconds_per_step + 0.18 * observed
                            )
                    last_time = now
                    last_step = step
                    reserve = max(
                        2.0, 1.5 * interval * (seconds_per_step or 0.03)
                    )
                    if now >= deadline - reserve:
                        finished = True
                        break
                    progress = max(
                        progress, (now - start) / budget, step / total_steps
                    )

                progress = min(1.0, max(progress, step / total_steps))
                if progress >= 1.0:
                    finished = True
                    break

                if seconds_per_step is None:
                    warmup = warmup_steps / total_steps
                else:
                    warmup = min(
                        0.10,
                        max(
                            warmup_steps / total_steps,
                            3.5 * steps_per_epoch * seconds_per_step / budget,
                        ),
                    )

                if progress < warmup:
                    lr = max_lr * (0.075 + 0.925 * progress / warmup)
                else:
                    phase = (progress - warmup) / max(1e-8, 1.0 - warmup)
                    lr = max_lr * (
                        0.009 + 0.991 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                augmentation = 1.0 - 0.47 * min(
                    1.0, max(0.0, (progress - 0.81) / 0.19)
                )
                mix_rate = 0.46 * min(
                    1.0, max(0.0, (0.90 - progress) / 0.18)
                )

                indices.copy_(permutation[j])
                strength.fill_(augmentation)
                mix_probability.fill_(mix_rate)
                if cuda:
                    lr_tensor.fill_(lr)
                else:
                    for group in opt.param_groups:
                        group["lr"] = lr

                if cuda and step == capture_at:
                    self._sync()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_loss = training_step()

                if graph is not None:
                    graph.replay()
                    last_loss = graph_loss
                else:
                    last_loss = training_step()

                step += 1
                if step % 4 == 0:
                    ema.update()

                progress += max(
                    1.0 / total_steps,
                    (seconds_per_step or 0.0) / budget,
                )

            epoch += 1
            if last_loss is not None and not torch.isfinite(last_loss).item():
                raise FloatingPointError("Non-finite training loss")

        self._sync()
        if step == 0:
            return None, 0.0

        if ema.steps:
            ema.apply()
        model.eval()
        model.requires_grad_(False)
        front.noise = None
        self._sync()

        del graph, graph_loss, opt, ema, labels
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

        x = torch.as_tensor(
            np.asarray(X_train), dtype=torch.int16, device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train), dtype=torch.long, device=self.device
        )
        classes = int(y.max().item()) + 1
        self.classes = classes

        base_front = AudioFrontend(
            self.device, 80, 160, 400, 0.97, 0.35
        )
        noise = base_front.prepare_noise(x)
        del base_front
        self._sync()

        final_deadline = start + 4100.0
        training_start = time.monotonic()

        if self.device == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
        else:
            stream = None

        def train(number, deadline, epochs):
            torch.manual_seed(self.seed + 1009 * number)
            if self.device == "cuda":
                with torch.cuda.stream(stream):
                    result = self._train_model(
                        x, y, classes, noise, number, deadline, epochs
                    )
                torch.cuda.current_stream().wait_stream(stream)
                self._sync()
                return result
            return self._train_model(
                x, y, classes, noise, number, deadline, epochs
            )

        first_deadline = training_start + 0.425 * (
            final_deadline - training_start
        )
        result, first_epochs = train(0, first_deadline, 155)
        if result is not None:
            self.models.append((result[0], result[1], 1.0))

        now = time.monotonic()
        first_time = now - training_start
        reference_epoch = first_time / max(1.0, first_epochs)
        remaining = final_deadline - now
        second_epochs = 0.0
        second_epoch_time = reference_epoch

        if remaining > max(30.0, reference_epoch * 12.0):
            second_start = now
            if remaining > reference_epoch * 100.0:
                second_deadline = now + remaining * 0.505
            else:
                second_deadline = final_deadline

            result, second_epochs = train(1, second_deadline, 155)
            second_epoch_time = (
                time.monotonic() - second_start
            ) / max(1.0, second_epochs)

            if result is not None:
                weight = min(
                    1.0, second_epochs / max(1.0, first_epochs * 0.65)
                )
                self.models.append((result[0], result[1], weight))

        now = time.monotonic()
        remaining = final_deadline - now
        third_epochs = 0.0
        third_epoch_time = second_epoch_time

        if remaining > max(65.0, second_epoch_time * 32.0):
            third_start = now
            if remaining > second_epoch_time * 215.0:
                third_deadline = now + remaining * 0.55
            else:
                third_deadline = final_deadline

            result, third_epochs = train(2, third_deadline, 155)
            third_epoch_time = (
                time.monotonic() - third_start
            ) / max(1.0, third_epochs)

            if result is not None:
                weight = 0.96 * min(
                    1.0,
                    third_epochs
                    / max(1.0, 0.65 * min(first_epochs, second_epochs)),
                )
                self.models.append((result[0], result[1], weight))

        now = time.monotonic()
        remaining = final_deadline - now
        if remaining > max(90.0, min(second_epoch_time, third_epoch_time) * 45.0):
            result, fourth_epochs = train(3, final_deadline, 155)
            if result is not None:
                weight = 0.94 * min(
                    1.0,
                    fourth_epochs
                    / max(1.0, 0.65 * max(second_epochs, third_epochs)),
                )
                self.models.append((result[0], result[1], weight))

        del x, y, noise
        if not self.models:
            raise RuntimeError("Training did not complete a minibatch")

        for _, model, _ in self.models:
            model.eval()
            model.requires_grad_(False)

        self.view_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.952, 1.05],
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1, 1)
        self.view_shifts = torch.tensor(
            [0.0, -360.0, 360.0, 0.0, 0.0],
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1, 1)
        self.view_weights = torch.tensor(
            [0.40, 0.14, 0.14, 0.16, 0.16],
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1, 1)
        self.num_views = self.view_speeds.shape[1]
        self.infer_speed = self.view_speeds.expand(
            self.inference_batch, -1, -1
        ).reshape(-1, 1).contiguous()
        self.infer_shift = self.view_shifts.expand(
            self.inference_batch, -1, -1
        ).reshape(-1, 1).contiguous()

        if self.device == "cuda":
            torch.cuda.empty_cache()
            dummy = torch.zeros(
                self.inference_batch, 16000,
                dtype=torch.int16, device=self.device
            )
            with torch.inference_mode():
                self._infer(dummy)
                self._infer(dummy)
            self._sync()

        return self

    @torch.inference_mode()
    def _infer(self, x):
        batch = x.shape[0]
        views = x[:, None, :].expand(
            -1, self.num_views, -1
        ).reshape(-1, 16000)
        scores = None

        for front, model, weight in self.models:
            features = front.features(
                views, speed=self.infer_speed, shift=self.infer_shift
            )
            logits = model(features).float()
            logits = logits.view(batch, self.num_views, self.classes)
            logits = logits - logits.mean(2, keepdim=True)
            logits = (logits * self.view_weights).sum(dim=1)
            scale = logits.square().mean(1, keepdim=True).clamp_min(1e-6)
            logits = logits * scale.pow(-0.30)

            if scores is None:
                scores = logits * weight
            else:
                scores.add_(logits, alpha=weight)

        return scores.argmax(dim=1)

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
            x = torch.as_tensor(
                part, dtype=torch.int16, device=self.device
            )
            size = x.shape[0]
            if size < batch:
                x = F.pad(x, (0, 0, 0, batch - size))
            predictions.append(self._infer(x)[:size])

        return torch.cat(predictions, dim=0).cpu().numpy()
