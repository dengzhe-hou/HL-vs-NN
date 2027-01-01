import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LogMel:
    def __init__(self, device, bins, hop, window, preemphasis, cmn):
        self.device = device
        self.bins = bins
        self.hop = hop
        self.window = window
        self.preemphasis = preemphasis
        self.cmn = cmn
        self.frames = 16000 // hop + 1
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
        self.samples = torch.arange(
            16000, device=device, dtype=torch.float32
        )[None]
        self.centered = self.samples - 7999.5
        self.sample_ids = self.samples.long()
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
            z = z - z.mean(-1, keepdim=True)
            energy = z.square().mean(-1)
            valid = energy > 1e-10
            idx = energy.masked_fill(~valid, 1e4).argmin(1)
            rows = torch.arange(len(z), device=self.device)
            q = z[rows, idx]
            e = energy[rows, idx]
            relative = e / energy.mean(1).clamp_min(1e-10)
            keep = (e > 1e-10) & (relative < 0.03)
            q = q[keep]
            q = q * q.square().mean(1, keepdim=True).clamp_min(1e-10).rsqrt()
            chunks.append(q.half())
        self.noise = torch.cat(chunks, 0).contiguous()

    def resample(self, x, speed, shift, bend=None):
        pos = self.centered * speed + 7999.5 - shift
        if bend is not None:
            pos = pos + bend * (1.0 - (self.centered / 8000.0).square())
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
        speed = 1.0 + (self.rand(n, 1) - 0.5) * (0.245 * strength)
        speed = torch.where(self.rand(n, 1) < 0.78, speed, 1.0)
        shift = ((self.rand(n, 1) - 0.5) * (2800.0 * strength)).round()
        bend = (self.rand(n, 1) - 0.5) * (650.0 * strength)
        bend = bend * (self.rand(n, 1) < 0.32)
        x = self.resample(x, speed, shift, bend)

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()

        delay = torch.randint(120, 2100, (n, 1), device=self.device)
        pos = self.sample_ids - delay
        echo = x.gather(1, pos.clamp_min(0)) * (pos >= 0)
        gain = (0.06 + 0.28 * self.rand(n, 1))
        gain = gain * (self.rand(n, 1) < 0.25 * strength)
        gain = gain * torch.where(self.rand(n, 1) < 0.28, -1.0, 1.0)
        x = x + gain * echo

        if self.noise is not None and len(self.noise):
            ids = torch.randint(len(self.noise), (n, 8), device=self.device)
            noise = self.noise[ids].float().reshape(n, 16000)
            snr = 13.0 + 25.0 * self.rand(n, 1)
            amplitude = rms * torch.exp(-0.11512925465 * snr)
            amplitude = amplitude * (self.rand(n, 1) < 0.42 * strength)
            x = x + noise * amplitude

        snr = 19.0 + 27.0 * self.rand(n, 1)
        amplitude = rms * torch.exp(-0.11512925465 * snr)
        amplitude = amplitude * (self.rand(n, 1) < 0.29 * strength)
        return x + torch.randn_like(x) * amplitude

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

    def mask(self, axis, length, count, width, n, strength):
        size = (self.rand(n, count, 1) * (width + 1) * strength).floor()
        start = (self.rand(n, count, 1) * (length + 1 - size)).floor()
        return ((axis >= start) & (axis < start + size)).any(1)

    def normalize(self, z):
        z = z - z.mean((1, 2), keepdim=True)
        z = z * z.square().mean((1, 2), keepdim=True).clamp_min(1e-5).rsqrt()
        return z - self.cmn * z.mean(2, keepdim=True)

    def features(self, x, training=False, strength=1.0):
        n = len(x)
        x = x.float() / 32768.0
        if training:
            x = self.augment_audio(x, strength)

        z = self.spectrogram(x)

        if training:
            eq = torch.randn(n, 1, 7, device=self.device)
            eq = F.interpolate(
                eq, size=self.bins, mode="linear", align_corners=True
            ).transpose(1, 2)
            eq = eq * (self.rand(n, 1, 1) < 0.65) * (0.85 * strength)
            z = z + eq

        z = self.normalize(z)

        if training:
            tm = self.mask(
                self.time_axis, self.frames, 2,
                int(self.frames * 0.13), n, strength
            )
            fm = self.mask(
                self.freq_axis, self.bins, 2,
                int(self.bins * 0.115), n, strength
            )
            z = z.masked_fill(tm[:, None, :] | fm[:, :, None], 0.0)

        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)

    def inference_features(self, x, speeds, shifts):
        n = len(x)
        views = len(speeds)
        x = x.float() / 32768.0
        if views > 1:
            extra = x.unsqueeze(0).expand(views - 1, -1, -1)
            extra = extra.reshape(-1, 16000)
            speed = speeds[1:, None, None].expand(-1, n, 1).reshape(-1, 1)
            shift = shifts[1:, None, None].expand(-1, n, 1).reshape(-1, 1)
            extra = self.resample(extra, speed, shift)
            x = torch.cat((x, extra), 0)
        z = self.normalize(self.spectrogram(x))
        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, ((channels // 8 + 7) // 8) * 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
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


class FrequencyBias(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, bins, 1))

    def forward(self, x):
        return x + self.bias.to(dtype=x.dtype)


class SpeechResNet(nn.Module):
    def __init__(
        self, classes, bins, widths, depths, stem_stride,
        dropout, drop_path, frequency_bias, projection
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
        freq = (bins + stem_stride[0] - 1) // stem_stride[0]
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for i in range(depth):
                stride = (2, 2) if stage > 0 and i == 0 else (1, 1)
                if stride[0] == 2:
                    freq = (freq + 1) // 2
                blocks.append(
                    ResidualBlock(
                        cin, cout, stride,
                        drop_path * index / max(1, total - 1),
                        se=stage > 0,
                    )
                )
                if frequency_bias and i == 0 and stage in (1, 2):
                    blocks.append(FrequencyBias(cout, freq))
                cin = cout
                index += 1

        self.body = nn.Sequential(*blocks)
        self.proj = nn.Sequential(
            nn.Conv2d(cin, projection, 1, bias=False),
            nn.BatchNorm2d(projection),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * projection),
            nn.Dropout(dropout),
            nn.Linear(2 * projection, classes),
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

    def forward(self, x):
        h = self.proj(self.body(self.stem(x))).float()
        mean = h.mean((2, 3))
        second = h.square().mean((2, 3))
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), 1))


class WeightAverage:
    def __init__(self, model):
        self.source = [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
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
        self.inference_batch = 8
        self.inference_graph = None
        self.inference_input = None
        self.inference_output = None
        self.inference_stream = None

    def _configuration(self, number):
        configs = [
            (
                (80, 160, 400, 0.97, 0.35),
                (32, 64, 128, 256),
                (2, 3, 4, 2),
                (2, 1),
                0.22, 0.075, True, 320,
                0.0032, 0.22, 0.46,
            ),
            (
                (96, 128, 480, 0.0, 0.48),
                (48, 80, 144, 240),
                (2, 3, 4, 2),
                (2, 2),
                0.24, 0.085, False, 320,
                0.0032, 0.18, 0.50,
            ),
            (
                (64, 100, 320, 0.95, 0.65),
                (40, 80, 160, 256),
                (2, 3, 5, 2),
                (2, 2),
                0.22, 0.08, True, 384,
                0.0030, 0.26, 0.42,
            ),
            (
                (80, 160, 480, 0.85, 0.25),
                (48, 96, 160, 256),
                (2, 3, 4, 3),
                (2, 2),
                0.23, 0.09, True, 384,
                0.0030, 0.15, 0.48,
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
                {"params": decay, "weight_decay": 0.025},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=self.device == "cuda",
            capturable=self.device == "cuda",
        )

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _train_model(self, x, y, classes, noise, number, deadline, max_epochs):
        (
            front_args, widths, depths, stride, dropout, drop_path,
            frequency_bias, projection, max_lr, class_power, mix_probability
        ) = self._configuration(number)

        device = self.device
        cuda = device == "cuda"
        front = LogMel(device, *front_args)
        front.noise = noise

        model = SpeechResNet(
            classes, front_args[0], widths, depths, stride, dropout,
            drop_path, frequency_bias, projection
        ).to(device=device, memory_format=torch.channels_last)
        model.train()

        batch = min(256, len(x))
        steps_per_epoch = max(1, (len(x) + batch - 1) // batch)
        total_steps = max_epochs * steps_per_epoch
        lr_tensor = torch.tensor(max_lr * 0.08, device=device)
        opt = self._make_optimizer(model, lr_tensor if cuda else max_lr * 0.08)
        params = list(model.parameters())
        ema = WeightAverage(model)

        counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
        weights = (counts.mean() / counts).pow(class_power)
        weights = weights / ((weights * counts).sum() / counts.sum())
        targets = F.one_hot(y, num_classes=classes).float()
        targets = targets * 0.982 + 0.018 / classes

        static_idx = torch.zeros(batch, dtype=torch.long, device=device)
        strength = torch.ones((), device=device)
        mix_rate = torch.full((), mix_probability, device=device)
        running_loss = torch.zeros((), device=device)
        controls = torch.empty(3, dtype=torch.float32, device=device)

        def train_step():
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                a = front.features(x[static_idx], training=True, strength=strength)
                target = targets[static_idx]
                u = torch.rand((batch, 1), device=device)
                mix = 0.5 * u.pow(2.45)
                mix = mix * (
                    torch.rand((batch, 1), device=device) < mix_rate
                )
                mix = torch.where(mix > 0.015, mix, 0.0)
                a = torch.lerp(a, a.flip(0), mix[:, :, None, None])
                target = torch.lerp(target, target.flip(0), mix)
                target = target * weights[None]

            with torch.autocast(
                device_type=device, dtype=torch.bfloat16, enabled=cuda
            ):
                logits = model(a)
            loss = -(target * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0, foreach=True)
            opt.step()
            running_loss.add_(loss.detach())

        self._sync()
        start = time.monotonic()
        budget = deadline - start
        if budget <= 3.0:
            return None, 0.0

        step = 0
        epoch = 0
        graph = None
        last_check = start
        last_step = 0
        seconds_per_step = None
        progress = 0.0
        finished = False
        check_interval = 32
        stream = torch.cuda.Stream() if cuda else None
        if cuda:
            stream.wait_stream(torch.cuda.current_stream())

        def set_controls(p, estimated_epoch):
            warmup = min(
                0.095,
                max(0.025, min(5.0 / max_epochs, 0.06),
                    3.0 * estimated_epoch / max(budget, 1.0)),
            )
            if p < warmup:
                lr = max_lr * (0.07 + 0.93 * p / warmup)
            else:
                phase = min(1.0, (p - warmup) / (1.0 - warmup))
                lr = max_lr * (
                    0.009 + 0.991 * 0.5 * (1.0 + math.cos(math.pi * phase))
                )
            tail = max(0.0, min(1.0, (p - 0.80) / 0.20))
            aug = 1.0 - 0.53 * tail
            mix = mix_probability * min(1.0, max(0.0, (0.90 - p) / 0.18))
            if cuda:
                controls.copy_(
                    torch.tensor([lr, aug, mix], dtype=torch.float32),
                    non_blocking=True,
                )
                lr_tensor.copy_(controls[0])
                strength.copy_(controls[1])
                mix_rate.copy_(controls[2])
            else:
                for group in opt.param_groups:
                    group["lr"] = lr
                strength.fill_(aug)
                mix_rate.fill_(mix)

        def run_training():
            nonlocal step, epoch, graph, last_check, last_step
            nonlocal seconds_per_step, progress, finished
            while epoch < max_epochs and not finished:
                permutation = torch.randperm(len(x), device=device)
                missing = steps_per_epoch * batch - len(x)
                if missing:
                    permutation = torch.cat((permutation, permutation[:missing]))
                for idx in permutation.split(batch):
                    if step % check_interval == 0:
                        self._sync()
                        now = time.monotonic()
                        elapsed_steps = step - last_step
                        if elapsed_steps:
                            observed = (now - last_check) / elapsed_steps
                            if seconds_per_step is None:
                                seconds_per_step = observed
                            else:
                                seconds_per_step = (
                                    0.78 * seconds_per_step + 0.22 * observed
                                )
                            if not math.isfinite(float(running_loss.item())):
                                raise FloatingPointError("Non-finite training loss")
                            running_loss.zero_()

                        last_check = now
                        last_step = step
                        guard = 3.0
                        if seconds_per_step is not None:
                            guard = max(guard, 1.7 * check_interval * seconds_per_step)
                        if now >= deadline - guard:
                            finished = True
                            break

                        progress = max(
                            progress,
                            min(1.0, (now - start) / max(1.0, budget - guard)),
                            step / total_steps,
                        )

                    if step % 8 == 0:
                        estimate = (seconds_per_step or 0.0) * steps_per_epoch
                        set_controls(progress, estimate)

                    static_idx.copy_(idx)
                    if cuda and step == 8:
                        self._sync()
                        opt.zero_grad(set_to_none=True)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            train_step()

                    if graph is None:
                        train_step()
                    else:
                        graph.replay()

                    step += 1
                    if step % 4 == 0:
                        ema.update()

                    progress += max(
                        1.0 / total_steps,
                        (seconds_per_step or 0.0) / max(1.0, budget),
                    )
                    if progress >= 1.0 or step >= total_steps:
                        finished = True
                        break
                epoch += 1

        if cuda:
            with torch.cuda.stream(stream):
                run_training()
            torch.cuda.current_stream().wait_stream(stream)
        else:
            run_training()

        self._sync()
        if step == 0:
            return None, 0.0
        if not math.isfinite(float(running_loss.item())):
            raise FloatingPointError("Non-finite training loss")
        if ema.steps:
            ema.apply()
        opt.zero_grad(set_to_none=True)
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
        self.inference_graph = None
        self.inference_input = None
        self.inference_output = None
        self.inference_stream = None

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

        base_front = LogMel(self.device, 80, 160, 400, 0.97, 0.35)
        base_front.prepare_noise(x)
        noise = base_front.noise
        del base_front

        self._sync()
        final_deadline = start + 4110.0
        first_start = time.monotonic()
        first_deadline = first_start + 0.46 * (final_deadline - first_start)
        result, first_epochs = self._train_model(
            x, y, classes, noise, 0, first_deadline, 165
        )
        if result is not None:
            self.models.append((result[0], result[1], 1.0))

        now = time.monotonic()
        first_duration = now - first_start
        remaining = final_deadline - now
        first_epoch_time = first_duration / max(first_epochs, 1.0)
        epoch_estimates = [first_epoch_time]
        reference_epochs = max(1.0, first_epochs)

        if remaining > 30.0:
            if remaining > first_epoch_time * 165.0:
                second_deadline = now + 0.50 * remaining
            else:
                second_deadline = final_deadline

            torch.manual_seed(self.seed + 1009)
            second_start = time.monotonic()
            result, epochs = self._train_model(
                x, y, classes, noise, 1, second_deadline, 165
            )
            if result is not None:
                weight = min(1.0, epochs / max(1.0, reference_epochs * 0.65))
                self.models.append((result[0], result[1], weight))
                epoch_estimates.append(
                    (time.monotonic() - second_start) / max(1.0, epochs)
                )

        now = time.monotonic()
        remaining = final_deadline - now
        epoch_time = sum(epoch_estimates) / len(epoch_estimates)
        if remaining > max(75.0, epoch_time * 32.0):
            if remaining > epoch_time * 230.0:
                third_deadline = now + 0.54 * remaining
            else:
                third_deadline = final_deadline
            torch.manual_seed(self.seed + 2017)
            third_start = time.monotonic()
            result, epochs = self._train_model(
                x, y, classes, noise, 2, third_deadline, 165
            )
            if result is not None:
                weight = min(1.0, epochs / max(1.0, reference_epochs * 0.72))
                self.models.append((result[0], result[1], weight))
                epoch_estimates.append(
                    (time.monotonic() - third_start) / max(1.0, epochs)
                )

        remaining = final_deadline - time.monotonic()
        epoch_time = sum(epoch_estimates) / len(epoch_estimates)
        if remaining > max(100.0, epoch_time * 45.0):
            torch.manual_seed(self.seed + 3023)
            result, epochs = self._train_model(
                x, y, classes, noise, 3, final_deadline, 165
            )
            if result is not None:
                weight = min(1.0, epochs / max(1.0, reference_epochs * 0.75))
                self.models.append((result[0], result[1], weight))

        del x, y, noise
        if not self.models:
            raise RuntimeError("Training did not complete a minibatch")

        for _, model, _ in self.models:
            model.eval()
            model.requires_grad_(False)

        self.speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.965, 1.035],
            device=self.device, dtype=torch.float32
        )
        self.shifts = torch.tensor(
            [0.0, -320.0, 320.0, -80.0, 80.0],
            device=self.device, dtype=torch.float32
        )
        self.view_weights = torch.tensor(
            [0.46, 0.15, 0.15, 0.12, 0.12],
            device=self.device, dtype=torch.float32
        ).reshape(-1, 1, 1)

        if self.device == "cuda":
            torch.cuda.empty_cache()
            self._prepare_inference()
        return self

    @torch.inference_mode()
    def _infer(self, x):
        scores = None
        n = len(x)
        views = len(self.speeds)
        for front, model, weight in self.models:
            features = front.inference_features(x, self.speeds, self.shifts)
            logits = model(features).float().reshape(views, n, -1)
            logits = logits - logits.mean(2, keepdim=True)
            logits = (logits * self.view_weights).sum(0)
            scale = logits.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()
            logits = logits / scale.pow(0.65)
            if scores is None:
                scores = logits * weight
            else:
                scores.add_(logits, alpha=weight)
        return scores.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self.inference_input = torch.zeros(
            self.inference_batch, 16000,
            dtype=torch.int16, device=self.device
        )
        self.inference_stream = torch.cuda.Stream()
        self.inference_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.inference_stream):
            for _ in range(3):
                self._infer(self.inference_input)
        self._sync()
        self.inference_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.inference_graph, stream=self.inference_stream
        ):
            self.inference_output = self._infer(self.inference_input)
        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch = self.inference_batch
        output = torch.empty(n, dtype=torch.long, device=self.device)
        if self.inference_graph is not None:
            for i in range(0, n, batch):
                part = np.ascontiguousarray(X[i:i + batch], dtype=np.int16)
                size = len(part)
                if size < batch:
                    self.inference_input.zero_()
                self.inference_input[:size].copy_(
                    torch.from_numpy(part), non_blocking=True
                )
                self.inference_graph.replay()
                output[i:i + size].copy_(self.inference_output[:size])
        else:
            for i in range(0, n, batch):
                part = np.ascontiguousarray(X[i:i + batch], dtype=np.int16)
                x = torch.as_tensor(part, dtype=torch.int16, device=self.device)
                size = len(x)
                if size < batch:
                    x = F.pad(x, (0, 0, 0, batch - size))
                output[i:i + size] = self._infer(x)[:size]
        return output.cpu().numpy()
