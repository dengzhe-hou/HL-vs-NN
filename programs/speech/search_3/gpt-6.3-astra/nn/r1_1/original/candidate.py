import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFrontend:
    def __init__(self, device, n_mels=64, win_length=400, hop=160,
                 preemphasis=0.97, low_freq=40.0, high_freq=7800.0,
                 mean_subtraction=0.55):
        self.device = device
        self.n_mels = n_mels
        self.win_length = win_length
        self.hop = hop
        self.preemphasis = preemphasis
        self.mean_subtraction = mean_subtraction
        self.n_fft = 512
        self.frames = 16000 // hop + 1
        self.window = torch.hann_window(win_length, device=device)

        edges = 700.0 * (
            torch.linspace(
                math.log1p(low_freq / 700.0),
                math.log1p(high_freq / 700.0),
                n_mels + 2,
                device=device
            ).exp() - 1.0
        )
        frequencies = torch.arange(257, device=device) * 31.25
        slopes = (frequencies[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min_(0)
        self.filters = (filters / filters.sum(1, keepdim=True).clamp_min(1e-6)).contiguous()
        self.samples = torch.arange(16000, device=device, dtype=torch.float32)[None]
        self.centered_samples = self.samples - 7999.5
        self.time_axis = torch.arange(self.frames, device=device)[None, None, :]
        self.freq_axis = torch.arange(n_mels, device=device)[None, None, :]
        self.centered_frames = (
            torch.arange(self.frames, device=device, dtype=torch.float32)[None]
            - (self.frames - 1) * 0.5
        )
        self.freq_ramp = torch.linspace(-1, 1, n_mels, device=device)[None, :, None]

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device)

    def resample(self, x, speed, shift):
        pos = self.centered_samples * speed + (7999.5 + shift)
        valid = (pos >= 0) & (pos <= 15999)
        pos = pos.clamp_(0, 15999)
        left = pos.long()
        frac = pos - left
        a = x.gather(1, left)
        b = x.gather(1, (left + 1).clamp_max_(15999))
        return torch.lerp(a, b, frac).mul_(valid)

    def waveform(self, x, augment=False, speed=None, strength=1.0):
        n = x.shape[0]
        x = x.float().mul_(1.0 / 32768.0) if x.dtype == torch.int16 else x.float()

        if augment:
            rate = 1.0 + (self.rand(n, 1) * 2.0 - 1.0) * (0.125 * strength)
            rate = torch.where(self.rand(n, 1) < 0.82, rate, 1.0)
            shift = (self.rand(n, 1) * 2.0 - 1.0) * (1450.0 * strength)
            x = self.resample(x, rate, shift)
        elif speed is not None:
            x = self.resample(x, speed, 0.0)

        x = torch.cat(
            (x[:, :1] * (1.0 - self.preemphasis),
             x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1
        )

        rms = x.square().mean(1, keepdim=True).add_(1e-12).sqrt_()
        x = x / rms.clamp_min_(1e-5)

        if augment:
            noise_level = torch.exp(
                (-3.1 - 3.3 * self.rand(n, 1))
            ) * strength
            noise_level = noise_level * (self.rand(n, 1) < 0.68)
            x = x + torch.randn_like(x) * noise_level

            interference = torch.exp(-1.65 - 2.45 * self.rand(n, 1))
            interference = interference * (self.rand(n, 1) < 0.27) * strength
            x = x + x.roll(1, 0) * interference

            echo_gain = (self.rand(n, 1) * 0.32 + 0.05)
            echo_gain = echo_gain * (self.rand(n, 1) < 0.22) * strength
            delay = torch.randint(180, 1250, (n, 1), device=self.device)
            echo_idx = self.samples.long() - delay
            echo = x.gather(1, echo_idx.clamp_min(0))
            x = x + echo * (echo_idx >= 0) * echo_gain

        return x

    def logmel(self, x):
        spectrogram = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True
        )
        power = spectrogram.real.square() + spectrogram.imag.square()
        mel = torch.matmul(self.filters, power)
        return mel.clamp_min_(1e-5).log_()

    def normalize(self, z):
        mean = z.mean((1, 2), keepdim=True)
        freq_mean = z.mean(2, keepdim=True)
        z = z - mean - self.mean_subtraction * (freq_mean - mean)
        return z * torch.rsqrt(z.square().mean((1, 2), keepdim=True) + 0.15)

    def time_warp(self, z, strength):
        n, f, t = z.shape
        rate = 1.0 + (self.rand(n, 1) * 2.0 - 1.0) * (0.105 * strength)
        rate = torch.where(self.rand(n, 1) < 0.55, rate, 1.0)
        pos = self.centered_frames * rate + (t - 1) * 0.5
        pos = pos.clamp_(0, t - 1)
        left = pos.long()
        frac = (pos - left)[:, None]
        a = z.gather(2, left[:, None].expand(-1, f, -1))
        b = z.gather(2, (left + 1).clamp_max_(t - 1)[:, None].expand(-1, f, -1))
        return torch.lerp(a, b, frac)

    def mask(self, axis, n, length, count, width, strength):
        widths = (self.rand(n, count, 1) * (width * strength + 1)).long()
        starts = (self.rand(n, count, 1) * (length - widths + 1)).long()
        return ((axis >= starts) & (axis < starts + widths)).any(1)

    def augment_features(self, z, strength):
        n, f, t = z.shape
        z = self.time_warp(z, strength)

        eq = torch.randn(n, 1, 6, device=self.device)
        eq = F.interpolate(eq, size=f, mode="linear", align_corners=True)
        eq = eq.transpose(1, 2)
        eq = eq * (0.18 * strength) * (self.rand(n, 1, 1) < 0.7)
        tilt = (self.rand(n, 1, 1) - 0.5) * (0.5 * strength)
        z = z + eq + tilt * self.freq_ramp

        tm = self.mask(self.time_axis, n, t, 2, max(8, round(t * 0.115)), strength)
        fm = self.mask(self.freq_axis, n, f, 2, max(4, round(f * 0.105)), strength)
        z = z.masked_fill(tm[:, None, :] | fm[:, :, None], 0.0)
        return z

    @torch.no_grad()
    def __call__(self, x, augment=False, speed=None, strength=1.0):
        x = self.waveform(x, augment, speed, strength)
        z = self.normalize(self.logmel(x))
        if augment:
            z = self.augment_features(z, strength)
        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, kernel=3, stride=1, activation=True):
        if isinstance(kernel, tuple):
            padding = (kernel[0] // 2, kernel[1] // 2)
        else:
            padding = kernel // 2
        layers = [
            nn.Conv2d(cin, cout, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(cout, eps=1e-5, momentum=0.08)
        ]
        if activation:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, (channels // 4 + 7) // 8 * 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        y = x.mean((2, 3))
        y = F.silu(self.reduce(y))
        y = self.expand(y).sigmoid()
        return x * y[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1), drop=0.0, se=True,
                 kernel=(3, 3)):
        super().__init__()
        self.conv1 = ConvBN(cin, cout, kernel, stride)
        self.conv2 = ConvBN(cout, cout, 3, activation=False)
        self.attention = SqueezeExcite(cout) if se else nn.Identity()
        if cin != cout or stride != (1, 1):
            self.shortcut = ConvBN(cin, cout, 1, stride, activation=False)
        else:
            self.shortcut = nn.Identity()
        self.drop = drop

    def forward(self, x):
        shortcut = self.shortcut(x)
        y = self.attention(self.conv2(self.conv1(x)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (y.shape[0], 1, 1, 1), dtype=y.dtype, device=y.device
            ).bernoulli_(keep)
            y = y * (mask / keep)
        return F.silu(shortcut + y)


class SpeechResNet(nn.Module):
    def __init__(self, classes=35, variant=0):
        super().__init__()
        if variant == 0:
            widths = (48, 80, 144, 224)
            depths = (2, 2, 3, 2)
            stem_stride = (2, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
            kernel = (3, 3)
            stem_kernel = (5, 5)
        elif variant == 1:
            widths = (40, 72, 128, 224)
            depths = (2, 2, 3, 2)
            stem_stride = (2, 1)
            strides = ((1, 1), (2, 2), (2, 2), (2, 2))
            kernel = (3, 3)
            stem_kernel = (5, 5)
        elif variant == 2:
            widths = (48, 96, 160, 256)
            depths = (2, 2, 3, 2)
            stem_stride = (2, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
            kernel = (3, 3)
            stem_kernel = (5, 7)
        else:
            widths = (48, 80, 144, 224)
            depths = (2, 3, 3, 2)
            stem_stride = (2, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
            kernel = (3, 5)
            stem_kernel = (5, 5)

        self.stem = ConvBN(1, widths[0], stem_kernel, stem_stride)
        blocks = []
        cin = widths[0]
        total = sum(depths)
        index = 0
        for stage, (cout, depth, stride) in enumerate(zip(widths, depths, strides)):
            for j in range(depth):
                blocks.append(
                    ResidualBlock(
                        cin, cout,
                        stride if j == 0 else (1, 1),
                        drop=0.075 * index / max(total - 1, 1),
                        se=stage > 0 or j > 0,
                        kernel=kernel if stage < 3 else (3, 3)
                    )
                )
                cin = cout
                index += 1
        self.blocks = nn.Sequential(*blocks)
        self.final = ConvBN(cin, 256, 1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(768),
            nn.Dropout(0.22),
            nn.Linear(768, classes)
        )
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.025)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.constant_(module.conv2[1].weight, 0.8)

    def forward(self, x):
        x = self.final(self.blocks(self.stem(x)))
        x = x.float()
        temporal = x.mean(3)
        split = temporal.shape[2] // 2
        low = temporal[:, :, :split].mean(2)
        high = temporal[:, :, split:].mean(2)
        mean = x.mean((2, 3))
        std = (x.square().mean((2, 3)) - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((low, high, std), dim=1))


class ModelAverage:
    def __init__(self, model):
        self.source = [
            t for t in model.state_dict().values() if t.is_floating_point()
        ]
        self.average = [t.detach().clone() for t in self.source]
        self.steps = 0

    @torch.no_grad()
    def update(self):
        self.steps += 1
        decay = min(0.993, (1.0 + self.steps) / (10.0 + self.steps))
        torch._foreach_lerp_(self.average, self.source, 1.0 - decay)

    @torch.no_grad()
    def apply(self):
        torch._foreach_copy_(self.source, self.average)


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.inference_batch = 16
        self.tta_rates = (1.0, 0.95, 1.05)

    def _frontend(self, variant):
        settings = (
            (64, 400, 160, 0.97, 40.0, 7800.0, 0.55),
            (64, 480, 160, 0.94, 30.0, 7600.0, 0.78),
            (80, 400, 160, 0.97, 50.0, 7900.0, 0.35),
            (64, 384, 160, 0.95, 25.0, 7800.0, 0.65)
        )
        return AudioFrontend(self.device, *settings[variant])

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _optimizer(self, model, lr):
        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0}
            ],
            lr=lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device.type == "cuda"
        )

    @torch.no_grad()
    def _mix(self, features, targets, strength):
        n = features.shape[0]
        r = torch.rand(n, 1, device=self.device)
        mix = 0.47 * r.square()
        mix = mix * (torch.rand(n, 1, device=self.device) < 0.42) * strength
        features = torch.lerp(
            features, features.roll(1, 0), mix[:, :, None, None]
        )
        targets = torch.lerp(targets, targets.roll(1, 0), mix)
        return features, targets

    @staticmethod
    def _lr(progress, peak, warmup):
        if progress < warmup:
            return peak * (0.06 + 0.94 * progress / warmup)
        q = min(1.0, (progress - warmup) / (1.0 - warmup))
        return peak * (0.008 + 0.992 * 0.5 * (1.0 + math.cos(math.pi * q)))

    @staticmethod
    def _fuse(model):
        model.eval()
        for module in list(model.modules()):
            if isinstance(module, ConvBN):
                module[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(module[0], module[1])
                module[1] = nn.Identity()
        return model

    def _train_model(self, x, targets, variant, deadline, max_epochs, seed):
        torch.manual_seed(seed)
        frontend = self._frontend(variant)
        model = SpeechResNet(35, variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        batch = 256
        if len(x) < batch:
            batch = len(x)
        steps_per_epoch = len(x) // batch
        max_steps = max_epochs * steps_per_epoch
        peak = (0.0032, 0.0030, 0.0028, 0.0028)[variant]
        optimizer = self._optimizer(model, peak)
        ema = ModelAverage(model)
        amp = self.device.type == "cuda"
        self._sync()
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        elapsed = 0.0
        step = 0
        progress = 0.0
        stop = False
        step_time = None
        last_check = start
        last_step = 0
        running_loss = torch.zeros((), device=self.device)
        check_interval = 32

        for epoch in range(max_epochs):
            order = torch.randperm(len(x), device=self.device)
            for j in range(steps_per_epoch):
                if step % check_interval == 0 and step > 0:
                    self._sync()
                    now = time.monotonic()
                    elapsed = now - start
                    observed = (now - last_check) / (step - last_step)
                    if step_time is None:
                        step_time = observed
                    else:
                        step_time = 0.8 * step_time + 0.2 * observed
                    last_check = now
                    last_step = step
                    if not torch.isfinite(running_loss).item():
                        raise FloatingPointError("Non-finite training loss")
                    running_loss.zero_()
                    if now + max(1.0, step_time * (check_interval + 2)) >= deadline:
                        stop = True
                        break

                virtual_elapsed = elapsed
                if step_time is not None:
                    virtual_elapsed += (step - last_step) * step_time
                progress = min(
                    1.0,
                    max(step / max(1, max_steps - 1), virtual_elapsed / duration)
                )
                warmup = 0.055
                lr = self._lr(progress, peak, warmup)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                if progress < 0.78:
                    strength = 1.0
                else:
                    strength = 1.0 - 0.55 * (progress - 0.78) / 0.22

                idx = order[j * batch:(j + 1) * batch]
                features = frontend(x.index_select(0, idx), True, strength=strength)
                labels = targets.index_select(0, idx)
                features, labels = self._mix(features, labels, strength)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=amp
                ):
                    logits = model(features)
                    loss = F.cross_entropy(logits.float(), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
                optimizer.step()
                ema.update()
                running_loss.add_(loss.detach())
                step += 1

            if stop:
                break

        self._sync()
        if not torch.isfinite(running_loss).item():
            raise FloatingPointError("Non-finite training loss")
        ema.apply()
        model.eval()
        del optimizer, ema
        model = self._fuse(model)
        model.requires_grad_(False)
        self._sync()
        elapsed = time.monotonic() - start
        return model, frontend, step / max(1, steps_per_epoch), elapsed

    def fit(self, X_train, y_train, seed=0):
        fit_start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self.frontends = []
        x = torch.as_tensor(X_train, dtype=torch.int16, device=self.device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        targets = F.one_hot(y, num_classes=35).float()
        targets.mul_(0.965).add_(0.035 / 35.0)
        del y

        hard_deadline = fit_start + 4140.0
        first_deadline = min(hard_deadline, fit_start + 2110.0)
        model, frontend, epochs, elapsed = self._train_model(
            x, targets, 0, first_deadline, 115, int(seed)
        )
        self.models.append(model)
        self.frontends.append(frontend)
        seconds_per_epoch = elapsed / max(epochs, 0.1)

        for variant in (1, 2, 3):
            now = time.monotonic()
            remaining = hard_deadline - now
            relative_cost = (1.0, 1.38, 1.32, 1.28)[variant]
            estimate = seconds_per_epoch * relative_cost
            if remaining < max(120.0, min(28.0 * estimate, 1450.0)):
                break

            if variant == 1 and remaining >= estimate * 155:
                allocation = remaining * 0.51
            elif variant == 2 and remaining >= estimate * 155:
                allocation = remaining * 0.51
            else:
                allocation = remaining

            model, frontend, epochs, elapsed = self._train_model(
                x, targets, variant,
                min(hard_deadline, now + allocation),
                110, int(seed) + 1009 * variant
            )
            if epochs >= 8.0 or not self.models:
                self.models.append(model)
                self.frontends.append(frontend)
            else:
                break
            seconds_per_epoch = (
                0.5 * seconds_per_epoch
                + 0.5 * elapsed / max(epochs, 0.1) / relative_cost
            )

        del x, targets
        self._sync()
        self._rates = torch.tensor(
            self.tta_rates, dtype=torch.float32, device=self.device
        ).repeat(self.inference_batch).view(-1, 1)
        self._tta_weights = torch.tensor(
            [0.5, 0.25, 0.25], dtype=torch.float32, device=self.device
        ).view(1, -1, 1)
        with torch.inference_mode():
            warmup = torch.zeros(
                (self.inference_batch, 16000), dtype=torch.int16, device=self.device
            )
            self._predict_block(warmup)
        self._sync()
        return self

    @torch.inference_mode()
    def _predict_block(self, pcm):
        batch = self.inference_batch
        views = len(self.tta_rates)
        expanded = pcm[:, None, :].expand(-1, views, -1).reshape(batch * views, 16000)
        scores = torch.zeros((batch, 35), dtype=torch.float32, device=self.device)
        for model, frontend in zip(self.models, self.frontends):
            features = frontend(expanded, False, speed=self._rates)
            logits = model(features).float().reshape(batch, views, 35)
            scores.add_((logits * self._tta_weights).sum(1))
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch = self.inference_batch
        output = torch.empty(n, dtype=torch.long, device=self.device)
        for i in range(0, n, batch):
            size = min(batch, n - i)
            block = torch.zeros(
                (batch, 16000), dtype=torch.int16, device=self.device
            )
            block[:size].copy_(
                torch.as_tensor(
                    np.ascontiguousarray(X[i:i + size]),
                    dtype=torch.int16,
                    device=self.device
                )
            )
            output[i:i + size] = self._predict_block(block)[:size]
        return output.cpu().numpy()
