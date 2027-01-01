import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFrontend(nn.Module):
    def __init__(self, n_mels=80, hop=160, win_length=400, preemphasis=0.97):
        super().__init__()
        self.hop = hop
        self.win_length = win_length
        self.preemphasis = preemphasis
        self.n_mels = n_mels
        self.n_frames = 16000 // hop
        self.register_buffer("window", torch.hann_window(win_length))

        low = math.log1p(30.0 / 700.0)
        high = math.log1p(7900.0 / 700.0)
        edges = 700.0 * (torch.linspace(low, high, n_mels + 2).exp() - 1.0)
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("filters", filters.contiguous())
        self.register_buffer("sample_index", torch.arange(16000, dtype=torch.float32)[None])
        self.register_buffer("freq_index", torch.arange(n_mels, dtype=torch.float32)[None, :, None])
        self.register_buffer("time_index", torch.arange(self.n_frames, dtype=torch.float32)[None, None, :])
        self.register_buffer("frequency", torch.linspace(-1.0, 1.0, n_mels)[None, :, None])
        self.register_buffer("timeline", torch.linspace(-1.0, 1.0, self.n_frames)[None, None, :])
        self.register_buffer(
            "test_speed",
            torch.tensor([1.0, 1.0, 1.0, 0.965, 1.035], dtype=torch.float32)[:, None],
        )
        self.register_buffer(
            "test_shift",
            torch.tensor([0.0, -437.0, 437.0, -173.0, 173.0], dtype=torch.float32)[:, None],
        )

    def resample(self, x, speed, shift):
        pos = (self.sample_index - 7999.5) * speed + 7999.5 + shift
        left = pos.floor()
        frac = pos - left
        left = left.long()
        a = x.gather(1, left.clamp(0, 15999))
        b = x.gather(1, (left + 1).clamp(0, 15999))
        return torch.lerp(a, b, frac) * ((pos >= 0) & (pos <= 15999))

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 7, device=d)
        speed = 1.0 + (r[:, 0:1] * 2.0 - 1.0) * (0.045 + 0.105 * strength)
        speed = torch.where(r[:, 1:2] < 0.16, 1.0, speed)
        shift = (r[:, 2:3] * 2.0 - 1.0) * (500.0 + 1100.0 * strength)
        x = self.resample(x, speed, shift)

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        noise = torch.randn_like(x)
        smooth = F.avg_pool1d(noise[:, None], kernel_size=9, stride=1, padding=4)[:, 0] * 3.0
        color = r[:, 3:4]
        noise = noise * (1.0 - color) + smooth * color
        snr = 43.0 - (12.0 + 16.0 * strength) * r[:, 4:5]
        amplitude = torch.exp(-0.11512925465 * snr)
        amplitude = amplitude * (r[:, 5:6] < 0.75)
        x = x + noise * rms * amplitude

        gain = torch.exp((r[:, 6:7] - 0.5) * 1.5)
        return (x * gain).clamp(-1.0, 1.0)

    def logmel(self, x):
        x = torch.cat((x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1)
        spec = torch.stft(
            x,
            n_fft=512,
            hop_length=self.hop,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        spec = spec[:, :, :self.n_frames]
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(self.filters, power)
        peak = mel.amax(dim=(1, 2), keepdim=True).clamp_min(1e-9)
        return torch.log(mel / peak + 1e-8)

    def warp(self, z, strength):
        n, f, t = z.shape
        r = torch.rand(n, 5, 1, 1, device=z.device) * 2.0 - 1.0
        freq = self.frequency
        tm = self.timeline
        fy = freq * (1.0 + r[:, 0] * (0.025 + 0.045 * strength))
        fy = fy + r[:, 1] * (1.0 - freq.square()) * 0.065 * strength
        tx = tm * (1.0 + r[:, 2] * (0.035 + 0.085 * strength))
        tx = tx + r[:, 3] * (1.0 - tm.square()) * 0.055 * strength
        grid = torch.stack((tx.expand(n, f, t), fy.expand(n, f, t)), dim=-1)
        z = F.grid_sample(
            z[:, None],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]
        return z + r[:, 4] * freq * (0.5 + 1.5 * strength)

    def normalize(self, z):
        mean = z.mean(dim=(1, 2), keepdim=True)
        centered = z - mean
        scale = centered.square().mean(dim=(1, 2), keepdim=True).add(0.25).rsqrt()
        global_z = centered * scale
        local_z = z - z.mean(dim=2, keepdim=True)
        local_z = local_z * local_z.square().mean(dim=2, keepdim=True).add(1.0).rsqrt()
        return torch.stack(
            (global_z, local_z, self.frequency.expand_as(z)),
            dim=1,
        )

    def mask(self, x, strength):
        n, _, f, t = x.shape
        d = x.device
        r = torch.rand(n, 4, 1, 1, device=d)
        widths = torch.floor(r * (f * (0.045 + 0.085 * strength) + 1.0))
        starts = torch.floor(torch.rand_like(widths) * (f - widths + 1.0))
        fm = ((self.freq_index >= starts) & (self.freq_index < starts + widths))
        fm = fm[:, :2].any(dim=1)

        widths = torch.floor(r[:, 2:] * (t * (0.045 + 0.105 * strength) + 1.0))
        starts = torch.floor(torch.rand_like(widths) * (t - widths + 1.0))
        tm = ((self.time_index >= starts) & (self.time_index < starts + widths)).any(dim=1)

        mask = (fm | tm)[:, None]
        x[:, :2].masked_fill_(mask, 0.0)
        return x

    def training_features(self, x, strength):
        x = self.augment_waveform(x, strength)
        z = self.logmel(x)
        z = self.warp(z, strength)
        x = self.normalize(z)
        x = self.mask(x, strength)
        return x.contiguous(memory_format=torch.channels_last)

    def clean_features(self, x):
        return self.normalize(self.logmel(x)).contiguous(memory_format=torch.channels_last)

    def test_features(self, x):
        x = x.expand(5, -1)
        x = self.resample(x, self.test_speed, self.test_shift)
        return self.clean_features(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        w = x.mean((2, 3), keepdim=True)
        w = self.expand(F.silu(self.reduce(w)))
        return x * torch.sigmoid(w)


class ResidualUnit(nn.Module):
    def __init__(self, inp, out, stride=(1, 1), se=True, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out, momentum=0.08)
        self.conv2 = nn.Conv2d(out, out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out, momentum=0.08)
        self.se = SqueezeExcitation(out) if se else nn.Identity()
        self.drop = drop

        if stride != (1, 1) or inp != out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inp, out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out, momentum=0.08),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand((y.shape[0], 1, 1, 1), device=y.device) < keep
            y = y * mask.to(y.dtype) * (1.0 / keep)
        return F.silu(residual + y)


class SpeechNet(nn.Module):
    def __init__(self, classes=35, variant=0):
        super().__init__()
        if variant == 0:
            widths = (32, 64, 128, 256)
            depths = (2, 3, 4, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 2))
            stem_stride = (2, 1)
        else:
            widths = (32, 64, 160, 256)
            depths = (2, 3, 4, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
            stem_stride = (2, 2)

        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 5, stride=stem_stride, padding=2, bias=False),
            nn.BatchNorm2d(widths[0], momentum=0.08),
            nn.SiLU(),
        )
        units = []
        current = widths[0]
        total = sum(depths)
        for stage, (width, depth, stride) in enumerate(zip(widths, depths, strides)):
            for j in range(depth):
                units.append(
                    ResidualUnit(
                        current,
                        width,
                        stride=stride if j == 0 else (1, 1),
                        se=stage >= 1,
                        drop=0.065 * len(units) / (total - 1),
                    )
                )
                current = width
        self.body = nn.Sequential(*units)
        self.final = nn.Sequential(
            nn.Conv2d(current, 384, 1, bias=False),
            nn.BatchNorm2d(384, momentum=0.08),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(768, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, ResidualUnit):
                nn.init.constant_(module.bn2.weight, 0.7)
            elif isinstance(module, SqueezeExcitation):
                nn.init.zeros_(module.expand.weight)
                nn.init.zeros_(module.expand.bias)

    def forward(self, x):
        x = self.final(self.body(self.stem(x)))
        x = x.float()
        mean = x.mean(dim=(2, 3))
        std = (x.square().mean(dim=(2, 3)) - mean.square()).clamp_min(1e-5).sqrt()
        return self.classifier(self.dropout(torch.cat((mean, std), dim=1)))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _make_frontend(self, variant):
        if variant == 0:
            return AudioFrontend(80, 160, 400, 0.97).to(self.device)
        return AudioFrontend(96, 128, 480, 0.93).to(self.device)

    def _make_model(self, variant):
        return SpeechNet(35, variant).to(
            device=self.device,
            memory_format=torch.channels_last,
        )

    def _optimizer(self, model, lr):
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
            betas=(0.9, 0.995),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )

    @torch.no_grad()
    def _recalibrate(self, model, frontend, x, batch_size, deadline):
        model.eval()
        norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        old_momentum = [m.momentum for m in norms]
        for m in norms:
            m.train()
            m.momentum = 0.09

        indices = torch.randperm(len(x), device=self.device)[:batch_size * 64]
        for j, idx in enumerate(indices.split(batch_size)):
            if j % 8 == 0:
                self._sync()
                if time.perf_counter() >= deadline:
                    break
            wave = x.index_select(0, idx).float().mul_(1.0 / 32768.0)
            features = frontend.clean_features(wave)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.amp,
            ):
                model(features)

        for m, momentum in zip(norms, old_momentum):
            m.momentum = momentum
        model.eval()
        self._sync()

    def _train_one(self, x, y, variant, nominal_epochs, deadline, batch_size):
        frontend = self._make_frontend(variant)
        model = self._make_model(variant)
        ema = self._make_model(variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        params = list(model.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in model.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        base_lr = 0.0032 * math.sqrt(batch_size / 384.0)
        optimizer = self._optimizer(model, base_lr)
        counts = torch.bincount(y, minlength=35).float().clamp_min(1)
        class_weight = (counts.mean() / counts).pow(0.25)
        targets = F.one_hot(y, num_classes=35).float()
        n = len(x)
        steps_per_epoch = math.ceil(n / batch_size)
        epoch_times = []
        planned_epochs = nominal_epochs
        global_step = 0
        completed_epochs = 0
        stop = False

        for epoch in range(nominal_epochs):
            self._sync()
            start = time.perf_counter()
            remaining = deadline - start

            if epoch_times:
                recent = epoch_times[-5:]
                seconds_per_epoch = sum(recent) / len(recent)
                if len(epoch_times) >= 2:
                    seconds_per_epoch = max(
                        seconds_per_epoch,
                        sum(epoch_times[-2:]) / min(2, len(epoch_times)),
                    )
                available = int(max(0.0, remaining - 12.0) / (seconds_per_epoch * 1.035))
                planned_epochs = min(planned_epochs, epoch + available)
                if epoch >= planned_epochs:
                    break
            elif remaining < 10.0:
                break

            progress = epoch / max(1, planned_epochs - 1)
            strength = min(1.0, max(0.0, (1.0 - progress) / 0.20))
            strength = 0.22 + 0.78 * strength
            warmup_epochs = min(5.0, max(1.0, planned_epochs * 0.07))
            mix_prob = 0.52 * strength
            smoothing = 0.035 * strength + 0.005

            model.train()
            permutation = torch.randperm(n, device=self.device)
            loss_total = torch.zeros((), device=self.device)

            for j, idx in enumerate(permutation.split(batch_size)):
                if j % 24 == 0:
                    self._sync()
                    if time.perf_counter() >= deadline - 5.0:
                        stop = True
                        break

                position = epoch + j / steps_per_epoch
                if position < warmup_epochs:
                    lr = base_lr * (0.08 + 0.92 * position / warmup_epochs)
                else:
                    phase = (position - warmup_epochs) / max(1.0, planned_epochs - warmup_epochs)
                    phase = min(1.0, max(0.0, phase))
                    lr = base_lr * (0.012 + 0.988 * 0.5 * (1.0 + math.cos(math.pi * phase)))
                for group in optimizer.param_groups:
                    group["lr"] = lr

                with torch.no_grad():
                    wave = x.index_select(0, idx).float().mul_(1.0 / 32768.0)
                    features = frontend.training_features(wave, strength)
                    target = targets.index_select(0, idx)
                    b = idx.shape[0]

                    mix_idx = torch.randperm(b, device=self.device)
                    r = torch.rand(b, 2, device=self.device)
                    mix = 0.5 * r[:, 0].square() * (r[:, 1] < mix_prob)
                    features = torch.lerp(
                        features,
                        features.index_select(0, mix_idx),
                        mix[:, None, None, None],
                    ).contiguous(memory_format=torch.channels_last)
                    target = torch.lerp(
                        target,
                        target.index_select(0, mix_idx),
                        mix[:, None],
                    )
                    sample_weight = (target * class_weight).sum(dim=1)
                    target = target * (1.0 - smoothing) + smoothing / 35.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.amp,
                ):
                    logits = model(features)
                loss = -(target * F.log_softmax(logits.float(), dim=1)).sum(dim=1)
                loss = (loss * sample_weight).sum() / sample_weight.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0, foreach=True)
                optimizer.step()

                with torch.no_grad():
                    global_step += 1
                    if global_step <= 20:
                        alpha = 1.0 / global_step
                    else:
                        alpha = max(0.012, 2.0 / (global_step + 1.0))
                    torch._foreach_lerp_(ema_params, params, alpha)
                    torch._foreach_lerp_(ema_buffers, buffers, 0.05)
                    loss_total.add_(loss.detach())

            self._sync()
            elapsed = time.perf_counter() - start
            if not bool(torch.isfinite(loss_total)):
                raise FloatingPointError("Non-finite training loss")
            if stop:
                break
            completed_epochs += 1
            epoch_times.append(elapsed)

            if epoch + 1 >= planned_epochs:
                break

        del optimizer, model, params, buffers, ema_params, ema_buffers, targets
        if global_step == 0:
            return None, None, 0, 0.0

        self._recalibrate(ema, frontend, x, batch_size, deadline)
        typical_time = (
            sum(epoch_times[-5:]) / len(epoch_times[-5:])
            if epoch_times else 0.0
        )
        return ema, frontend, completed_epochs, typical_time

    @torch.no_grad()
    def _infer_one(self, wave):
        accumulated = None
        for frontend, model in zip(self.frontends, self.models):
            features = frontend.test_features(wave)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.amp,
            ):
                logits = model(features).float()
            score = (
                logits[0] * 0.36
                + (logits[1] + logits[2]) * 0.18
                + (logits[3] + logits[4]) * 0.14
            )
            accumulated = score if accumulated is None else accumulated + score
        return accumulated.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        self.graph_input = None
        self.graph_output = None
        if self.device.type != "cuda":
            return

        self.graph_input = torch.zeros((1, 16000), device=self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._infer_one(self.graph_input)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.graph_output = self._infer_one(self.graph_input)
        self.graph = graph
        self._sync()

    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = self.device.type == "cuda"

        if self.amp:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.graph = None
        self.graph_input = None
        self.graph_output = None
        self.models = []
        self.frontends = []

        x = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device, dtype=torch.int16)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device, dtype=torch.long)

        batch_size = 384 if self.amp else 64
        training_deadline = started + 4080.0

        model, frontend, epochs, epoch_time = self._train_one(
            x, y, 0, 115, training_deadline, batch_size,
        )
        if model is None:
            raise RuntimeError("Training time budget exhausted before the first update")
        self.models.append(model)
        self.frontends.append(frontend)

        self._sync()
        remaining = training_deadline - time.perf_counter()
        if (
            self.amp
            and epochs >= 80
            and epoch_time > 0.0
            and remaining > max(300.0, 58.0 * epoch_time * 1.25)
        ):
            second_epochs = min(110, int((remaining - 20.0) / (epoch_time * 1.20)))
            model2, frontend2, epochs2, _ = self._train_one(
                x, y, 1, second_epochs, training_deadline, batch_size,
            )
            if model2 is not None and epochs2 >= 35:
                self.models.append(model2)
                self.frontends.append(frontend2)

        del x, y
        for model in self.models:
            model.eval()
        for frontend in self.frontends:
            frontend.eval()

        if self.amp:
            torch.cuda.empty_cache()
        self._prepare_inference()
        return self

    @torch.no_grad()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        output = torch.empty(n, dtype=torch.long, device=self.device)
        for start in range(0, n, 512):
            end = min(n, start + 512)
            wave = torch.as_tensor(
                np.ascontiguousarray(X[start:end]),
                dtype=torch.int16,
                device=self.device,
            ).float().mul_(1.0 / 32768.0)

            for j in range(end - start):
                sample = wave[j:j + 1]
                if self.graph is not None:
                    self.graph_input.copy_(sample)
                    self.graph.replay()
                    output[start + j].copy_(self.graph_output)
                else:
                    output[start + j].copy_(self._infer_one(sample))

        return output.cpu().numpy()
