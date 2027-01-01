import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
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
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.se(self.bn2(self.conv2(z)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep)
            z = z * mask.to(z.dtype) / keep
        return F.silu(identity + z)


class SpeechResNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config["channels"]
        depths = config["depths"]
        strides = config["strides"]
        stem_stride = config["stem_stride"]
        self.stem = nn.Sequential(
            nn.Conv2d(
                1, channels[0], 5, stride=stem_stride,
                padding=2, bias=False
            ),
            nn.BatchNorm2d(channels[0]),
            nn.SiLU(),
        )

        freq = (config["mels"] + stem_stride[0] - 1) // stem_stride[0]
        self.position = nn.Parameter(torch.zeros(1, channels[0], freq, 1))
        layers = []
        cin = channels[0]
        index = 0
        total = sum(depths)
        for stage, (cout, depth, stride) in enumerate(
            zip(channels, depths, strides)
        ):
            freq = (freq + stride[0] - 1) // stride[0]
            for j in range(depth):
                step = stride if j == 0 else (1, 1)
                layers.append(
                    ResidualBlock(
                        cin, cout, step,
                        config["drop_path"] * index / max(1, total - 1),
                        stage >= 1 and (j == depth - 1 or stage >= 2),
                    )
                )
                cin = cout
                index += 1

        self.body = nn.Sequential(*layers)
        hidden = config["hidden"]
        self.head = nn.Sequential(
            nn.Conv2d(cin, hidden, (freq, 1), bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(config["dropout"])
        self.classifier = nn.Linear(hidden, 35)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.5)
        nn.init.normal_(self.position, std=0.015)

    def forward(self, x):
        x = self.stem(x)
        x = x + self.position.to(x.dtype)
        x = self.body(x)
        x = self.head(x)
        x = x.mean((2, 3))
        return self.classifier(self.dropout(x))


class AudioFrontend:
    def __init__(self, config, device):
        self.device = device
        self.mels = config["mels"]
        self.hop = config["hop"]
        self.frames = 16000 // self.hop
        self.preemphasis = config["preemphasis"]
        self.cm = config["cm"]
        self.win_length = config["win"]
        self.window = F.pad(
            torch.hann_window(self.win_length, device=device),
            (
                (512 - self.win_length) // 2,
                512 - self.win_length - (512 - self.win_length) // 2,
            ),
        )

        low = config["low"]
        high = config["high"]
        edges = 700.0 * (
            torch.linspace(
                math.log1p(low / 700.0),
                math.log1p(high / 700.0),
                self.mels + 2,
                device=device,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.filters = filters.t().contiguous()

        self.samples = torch.arange(
            16000, device=device, dtype=torch.float32
        )[None]
        self.t_axis = torch.arange(
            self.frames, device=device, dtype=torch.float32
        )[None, None]
        self.f_axis = torch.arange(
            self.mels, device=device, dtype=torch.float32
        )[None, None]
        self.time_grid = torch.linspace(
            -1, 1, self.frames, device=device
        )[None, None, :]
        self.freq_grid = torch.linspace(
            -1, 1, self.mels, device=device
        )[None, :, None]
        self.eq_axis = self.freq_grid

    def uniform(self, n, low, high):
        return torch.empty(
            n, 1, device=self.device
        ).uniform_(low, high)

    def augment_wave(self, x):
        n = x.shape[0]
        speed = self.uniform(n, 0.885, 1.125)
        speed = torch.where(
            self.uniform(n, 0, 1) < 0.24,
            torch.ones_like(speed),
            speed,
        )
        shift = self.uniform(n, -1450, 1450)
        pos = (self.samples - 7999.5) * speed + 7999.5 + shift
        valid = (pos >= 0) & (pos < 15999)
        pos = pos.clamp(0, 15998.999)
        left = pos.long()
        frac = pos - left
        first = x.gather(1, left)
        second = x.gather(1, left + 1)
        x = (first + frac * (second - first)) * valid

        delay = torch.randint(110, 1250, (n, 1), device=self.device)
        delayed_idx = self.samples.long() - delay
        echo = x.gather(1, delayed_idx.clamp_min(0))
        echo = echo * (delayed_idx >= 0)
        echo_gain = self.uniform(n, -0.26, 0.32)
        echo_gain = echo_gain * (self.uniform(n, 0, 1) < 0.30)
        x = x + echo * echo_gain

        rms = x.square().mean(1, keepdim=True).add(1e-9).sqrt()
        noise = torch.randn_like(x)
        noise_level = torch.exp(self.uniform(n, -6.0, -2.25))
        noise_level = noise_level * (self.uniform(n, 0, 1) < 0.72)
        x = x + noise * (noise_level * rms)

        background = x.flip(0)
        background_rms = background.square().mean(
            1, keepdim=True
        ).add(1e-9).sqrt()
        ratio = torch.exp(self.uniform(n, -4.15, -1.95))
        ratio = ratio * (self.uniform(n, 0, 1) < 0.24)
        x = x + background * (rms * ratio / background_rms)

        gain = torch.exp(self.uniform(n, -0.55, 0.55))
        return (x * gain).clamp_(-1.0, 1.0)

    def spectrogram(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1
        )
        x = F.pad(x, (256, 256))
        frames = x.unfold(1, 512, self.hop)[:, :self.frames]
        spectrum = torch.fft.rfft(frames * self.window, n=512, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters)
        mel = mel.transpose(1, 2).contiguous()
        floor = mel.amax((1, 2), keepdim=True) * 1e-8 + 1e-11
        mel = torch.log(mel + floor)
        return mel

    def normalize(self, z):
        global_mean = z.mean((1, 2), keepdim=True)
        freq_mean = z.mean(2, keepdim=True)
        z = z - global_mean - self.cm * (freq_mean - global_mean)
        scale = z.square().mean((1, 2), keepdim=True).add(0.01).rsqrt()
        return z * scale

    def warp(self, z):
        n = z.shape[0]
        time_scale = self.uniform(n, 0.91, 1.105)[:, :, None]
        time_scale = torch.where(
            self.uniform(n, 0, 1)[:, :, None] < 0.48,
            torch.ones_like(time_scale),
            time_scale,
        )
        f_curve = self.uniform(n, -0.048, 0.048)[:, :, None]
        f_curve = f_curve * (self.uniform(n, 0, 1)[:, :, None] < 0.55)
        t = self.time_grid * time_scale
        f = self.freq_grid + f_curve * (1.0 - self.freq_grid.square())
        grid = torch.stack(
            (
                t.expand(n, self.mels, self.frames),
                f.expand(n, self.mels, self.frames),
            ),
            dim=-1,
        )
        return F.grid_sample(
            z[:, None], grid, mode="bilinear",
            padding_mode="border", align_corners=True
        )[:, 0]

    def mask(self, z, strength):
        n = z.shape[0]
        max_t = max(2, int(self.frames * 0.125 * strength))
        max_f = max(2, int(self.mels * 0.115 * strength))
        tw = torch.randint(
            0, max_t + 1, (n, 2, 1), device=self.device
        )
        fw = torch.randint(
            0, max_f + 1, (n, 2, 1), device=self.device
        )
        ts = (
            torch.rand(n, 2, 1, device=self.device)
            * (self.frames - tw + 1)
        ).floor()
        fs = (
            torch.rand(n, 2, 1, device=self.device)
            * (self.mels - fw + 1)
        ).floor()
        tm = ((self.t_axis >= ts) & (self.t_axis < ts + tw)).any(1)
        fm = ((self.f_axis >= fs) & (self.f_axis < fs + fw)).any(1)
        mask = tm[:, None, :] | fm[:, :, None]
        return z.masked_fill_(mask, 0.0)

    @torch.no_grad()
    def training_features(self, x, strength):
        x = self.augment_wave(x)
        z = self.spectrogram(x)
        n = z.shape[0]
        tilt = self.uniform(n, -1.15, 1.15)[:, :, None]
        curve = self.uniform(n, -0.85, 0.85)[:, :, None]
        z = z + tilt * self.eq_axis + curve * self.eq_axis.square()
        z = self.warp(z)
        z = self.normalize(z)
        z = self.mask(z, strength)
        return z[:, None].contiguous(memory_format=torch.channels_last)

    def inference_features(self, x):
        z = self.normalize(self.spectrogram(x))
        return z[:, None].contiguous(memory_format=torch.channels_last)


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.model_weights = []
        self.graph = None
        self.static_input = None
        self.static_output = None

    def _configs(self):
        return [
            {
                "mels": 64,
                "hop": 160,
                "win": 400,
                "low": 40.0,
                "high": 7900.0,
                "preemphasis": 0.97,
                "cm": 0.35,
                "channels": (32, 64, 128, 192),
                "depths": (2, 2, 3, 2),
                "strides": ((1, 1), (2, 2), (2, 2), (2, 2)),
                "stem_stride": (2, 1),
                "hidden": 384,
                "dropout": 0.18,
                "drop_path": 0.065,
                "batch": 384,
                "epochs": 145,
                "lr": 0.0032,
                "mix": 0.48,
                "weight": 1.0,
            },
            {
                "mels": 80,
                "hop": 160,
                "win": 480,
                "low": 25.0,
                "high": 8000.0,
                "preemphasis": 0.94,
                "cm": 0.65,
                "channels": (48, 80, 144, 224),
                "depths": (2, 3, 3, 2),
                "strides": ((1, 1), (2, 2), (2, 2), (2, 1)),
                "stem_stride": (2, 2),
                "hidden": 448,
                "dropout": 0.20,
                "drop_path": 0.08,
                "batch": 384,
                "epochs": 140,
                "lr": 0.0028,
                "mix": 0.42,
                "weight": 1.0,
            },
            {
                "mels": 64,
                "hop": 128,
                "win": 320,
                "low": 55.0,
                "high": 7600.0,
                "preemphasis": 0.98,
                "cm": 0.48,
                "channels": (40, 72, 128, 192),
                "depths": (2, 2, 4, 2),
                "strides": ((1, 1), (2, 2), (2, 2), (2, 2)),
                "stem_stride": (2, 1),
                "hidden": 384,
                "dropout": 0.18,
                "drop_path": 0.075,
                "batch": 320,
                "epochs": 135,
                "lr": 0.0028,
                "mix": 0.52,
                "weight": 0.95,
            },
        ]

    @staticmethod
    def _mixup(features, targets, probability):
        n = features.shape[0]
        d = features.device
        r = torch.rand(n, device=d).clamp_(1e-5, 1.0 - 1e-5)
        a = r.pow(3.5)
        b = (1.0 - r).pow(3.5)
        amount = torch.minimum(a, b) / (a + b)
        amount = amount * (torch.rand(n, device=d) < probability)
        perm = torch.randperm(n, device=d)
        features = torch.lerp(
            features, features[perm], amount[:, None, None, None]
        )
        targets = torch.lerp(targets, targets[perm], amount[:, None])
        return features, targets

    @staticmethod
    def _ema_pairs(model, ema):
        source = []
        dest = []
        for a, b in zip(model.parameters(), ema.parameters()):
            source.append(a.detach())
            dest.append(b.detach())
        for a, b in zip(model.buffers(), ema.buffers()):
            if a.is_floating_point():
                source.append(a.detach())
                dest.append(b.detach())
        return source, dest

    def _train_one(self, x, targets, config, deadline):
        device = self.device
        frontend = AudioFrontend(config, device)
        model = SpeechResNet(config).to(
            device=device, memory_format=torch.channels_last
        )
        ema = SpeechResNet(config).to(
            device=device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        decay = []
        no_decay = []
        for name, parameter in model.named_parameters():
            if parameter.ndim >= 2 and name != "position":
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=config["lr"],
            betas=(0.9, 0.995),
            eps=1e-8,
            fused=self.cuda,
        )

        source, dest = self._ema_pairs(model, ema)
        batch = config["batch"]
        steps = len(x) // batch
        planned_epochs = config["epochs"]
        epoch_times = []
        update_count = 0
        completed = 0
        stopped = False
        previous_progress = 0.0

        if self.cuda:
            torch.cuda.synchronize()
        start = time.monotonic()

        for epoch in range(config["epochs"]):
            if epoch >= planned_epochs:
                break
            now = time.monotonic()
            if now >= deadline - 5.0:
                break

            if epoch >= 2 and epoch_times:
                recent = sum(epoch_times[-4:]) / len(epoch_times[-4:])
                affordable = max(
                    0, int((deadline - now - 9.0) / (recent * 1.025))
                )
                planned_epochs = min(
                    planned_epochs, max(epoch + 1, epoch + affordable)
                )

            epoch_start = time.monotonic()
            order = torch.randperm(len(x), device=device)
            remaining_steps = max(1, (planned_epochs - epoch) * steps)
            progress_start = previous_progress
            strength = 1.0
            if progress_start > 0.85:
                strength = max(
                    0.42, 1.0 - 0.58 * (progress_start - 0.85) / 0.15
                )
            mix_probability = config["mix"] * min(
                1.0, max(0.0, (1.0 - progress_start) / 0.18)
            )

            for step in range(steps):
                if step > 0 and step % 40 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline - 5.0:
                        stopped = True
                        break

                progress = progress_start + (
                    (1.0 - progress_start) * (step + 1) / remaining_steps
                )
                progress = min(1.0, progress)
                previous_progress = progress
                warmup = min(5.0 / max(planned_epochs, 1), 0.12)
                if progress < warmup:
                    ratio = 0.06 + 0.94 * progress / warmup
                else:
                    phase = (progress - warmup) / (1.0 - warmup)
                    ratio = 0.012 + 0.988 * (
                        0.5 + 0.5 * math.cos(math.pi * phase)
                    )
                lr = config["lr"] * ratio
                for group in optimizer.param_groups:
                    group["lr"] = lr

                idx = order[step * batch:(step + 1) * batch]
                wave = x[idx].float().mul_(1.0 / 32768.0)
                features = frontend.training_features(wave, strength)
                labels = targets[idx]
                features, labels = self._mixup(
                    features, labels, mix_probability
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = model(features)
                    loss = F.cross_entropy(
                        logits.float(), labels, label_smoothing=0.018
                    )
                loss.backward()
                optimizer.step()

                if step % 4 == 0 or step == steps - 1:
                    update_count += 1
                    alpha = max(0.018, 1.0 / update_count)
                    if progress > 0.90:
                        alpha = max(alpha, 0.035)
                    with torch.no_grad():
                        torch._foreach_lerp_(dest, source, alpha)

            if self.cuda:
                torch.cuda.synchronize()
            if stopped:
                break
            if not torch.isfinite(loss.detach()).item():
                raise FloatingPointError("Non-finite training loss")
            elapsed = time.monotonic() - epoch_start
            epoch_times.append(elapsed)
            completed += 1

        if self.cuda:
            torch.cuda.synchronize()
        duration = time.monotonic() - start
        if epoch_times:
            speed = sum(epoch_times[-5:]) / len(epoch_times[-5:])
        else:
            speed = max(1.0, duration)

        ema.eval()
        return ema, frontend, completed, speed

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "cpu"
        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self.frontends = []
        self.model_weights = []
        self.graph = None
        self.static_input = None
        self.static_output = None

        x = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.int16,
            device=self.device,
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train),
            dtype=torch.long,
            device=self.device,
        )
        targets = F.one_hot(y, num_classes=35).float()
        configs = self._configs()
        final_deadline = started + 4140.0
        estimated_epoch = None

        for index, config in enumerate(configs):
            now = time.monotonic()
            remaining = final_deadline - now
            if index > 0:
                if remaining < max(240.0, 30.0 * estimated_epoch):
                    break

            if index == 0:
                deadline = min(final_deadline, now + 2240.0)
            elif index == 1:
                if remaining > 185.0 * estimated_epoch:
                    deadline = min(
                        final_deadline,
                        now + max(remaining * 0.55, 115.0 * estimated_epoch),
                    )
                else:
                    deadline = final_deadline
            else:
                deadline = final_deadline

            torch.manual_seed(int(seed) + index * 104729)
            model, frontend, epochs, speed = self._train_one(
                x, targets, config, deadline
            )
            estimated_epoch = speed
            if epochs >= 8 or not self.models:
                weight = config["weight"] * min(
                    1.0, max(0.20, epochs / 75.0)
                )
                self.models.append(model)
                self.frontends.append(frontend)
                self.model_weights.append(weight)
            else:
                del model, frontend

            if self.cuda:
                torch.cuda.empty_cache()

        del x, y, targets
        total_weight = sum(self.model_weights)
        self.model_weights = [
            weight / total_weight for weight in self.model_weights
        ]

        self.tta_weights = torch.tensor(
            [0.56, 0.22, 0.22],
            device=self.device,
            dtype=torch.float32,
        )[:, None]

        if self.cuda:
            torch.cuda.empty_cache()
            self._prepare_inference()
        return self

    def _infer_single(self, sample):
        x = sample.float().mul(1.0 / 32768.0).reshape(1, 16000)
        shifted = F.pad(x, (480, 480))
        wave = torch.cat(
            (
                x,
                shifted[:, :16000],
                shifted[:, 960:16960],
            ),
            dim=0,
        )
        result = None
        for model, frontend, weight in zip(
            self.models, self.frontends, self.model_weights
        ):
            features = frontend.inference_features(wave)
            logits = model(features).float()
            logits = (logits * self.tta_weights).sum(0)
            logits = logits * weight
            result = logits if result is None else result + logits
        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        self.static_input = torch.zeros(
            16000, device=self.device, dtype=torch.int16
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer_single(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_output = self._infer_single(self.static_input)
        torch.cuda.synchronize()

    @torch.no_grad()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if not self.cuda:
            samples = torch.as_tensor(
                np.ascontiguousarray(X), dtype=torch.int16
            )
            return torch.stack(
                [self._infer_single(sample) for sample in samples]
            ).numpy()

        output = torch.empty(n, dtype=torch.long, device=self.device)
        for start in range(0, n, 1024):
            samples = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 1024]),
                dtype=torch.int16,
                device=self.device,
            )
            for offset, sample in enumerate(samples.unbind(0)):
                self.static_input.copy_(sample)
                self.graph.replay()
                output[start + offset].copy_(self.static_output)
        return output.cpu().numpy()
