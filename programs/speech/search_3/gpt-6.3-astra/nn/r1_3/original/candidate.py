import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFeatures(nn.Module):
    def __init__(self, bands, hop, window, variant):
        super().__init__()
        self.bands = bands
        self.hop = hop
        self.window = window
        self.variant = variant
        self.frames = 16000 // hop
        self.emphasis = (0.97, 0.95, 0.98, 0.97)[variant]
        self.cm = (0.65, 0.45, 0.75, 0.55)[variant]

        lo = (30.0, 50.0, 20.0, 40.0)[variant]
        hi = (7800.0, 8000.0, 7600.0, 8000.0)[variant]
        edges = 700.0 * (
            torch.linspace(math.log1p(lo / 700.0),
                           math.log1p(hi / 700.0), bands + 2).exp() - 1.0
        )
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)

        self.register_buffer("filters", filters.t().contiguous())
        self.register_buffer("win", torch.hann_window(window))
        self.register_buffer("samples", torch.arange(16000, dtype=torch.float32)[None])
        self.register_buffer("freq", torch.arange(bands, dtype=torch.float32)[None, :, None])
        self.register_buffer("frame", torch.arange(self.frames, dtype=torch.float32)[None, None, :])
        self.register_buffer("freq_grid", torch.linspace(-1, 1, bands)[None, :, None])
        self.register_buffer("time_grid", torch.linspace(-1, 1, self.frames)[None, None, :])

    def resample(self, x, rate, shift):
        pos = (self.samples - 7999.5) * rate + 7999.5 - shift
        i = pos.floor()
        frac = pos - i
        idx = i.long().clamp(0, 15998)
        a = x.gather(1, idx)
        b = x.gather(1, idx + 1)
        return (a + frac * (b - a)) * ((pos >= 0) & (pos < 15999))

    def waveform_augmentation(self, x, strength):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 10, device=d)
        spread = (0.15, 0.13, 0.16, 0.14)[self.variant]
        rate = 1.0 + (r[:, 0:1] * 2.0 - 1.0) * spread * strength
        rate = torch.where(r[:, 1:2] < 0.16, 1.0, rate)
        shift = (r[:, 2:3] * 2.0 - 1.0) * 1900.0 * strength
        x = self.resample(x, rate, shift)

        delay = (r[:, 3:4] * 1050.0 + 100.0).long()
        idx = self.samples.long() - delay
        echo = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        amount = (r[:, 4:5] * 0.42 - 0.16) * (r[:, 5:6] < 0.35)
        x = x + echo * amount * strength

        rms = (x.square().mean(1, keepdim=True) + 1e-10).sqrt()
        noise_scale = torch.exp(-0.11512925465 * (19.0 + 25.0 * r[:, 6:7]))
        noise_scale = noise_scale * (r[:, 7:8] < 0.72) * strength
        noise = torch.randn_like(x)
        x = x + noise * (rms * noise_scale)

        other = x.roll(1, 0)
        scale = rms / rms.roll(1, 0).clamp_min(1e-5)
        interference = (0.015 + 0.09 * r[:, 8:9]) * (r[:, 9:10] < 0.14)
        x = x + other * scale.clamp_max(8.0) * interference * strength
        return x

    def spectrogram(self, x):
        x = torch.cat((x[:, :1], x[:, 1:] - self.emphasis * x[:, :-1]), dim=1)
        left = (self.window - self.hop) // 2
        right = self.window - self.hop - left
        x = F.pad(x, (left, right))
        frames = x.unfold(1, self.window, self.hop)
        spec = torch.fft.rfft(frames * self.win, n=512, dim=-1)
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2)
        peak = mel.amax(dim=(1, 2), keepdim=True).clamp_min(1e-9)
        z = torch.log(mel + peak * 1e-7 + 1e-12)
        z = z - z.mean(dim=(1, 2), keepdim=True)
        z = z - self.cm * z.mean(dim=2, keepdim=True)
        z = z * torch.rsqrt(z.square().mean(dim=(1, 2), keepdim=True) + 0.02)
        return z

    def spec_augmentation(self, z, strength):
        n = z.shape[0]
        d = z.device
        r = torch.rand(n, 7, 1, 1, device=d)

        fscale = 1.0 + (r[:, 0] - 0.5) * 0.075 * strength
        fshift = (r[:, 1] - 0.5) * 0.065 * strength
        tscale = 1.0 + (r[:, 2] - 0.5) * 0.16 * strength
        bend = (r[:, 3] - 0.5) * 0.105 * strength
        tg = self.time_grid
        fg = self.freq_grid
        grid_t = tg * tscale + bend * (1.0 - tg.square())
        grid_f = fg * fscale + fshift
        grid = torch.stack(
            (grid_t.expand(-1, self.bands, -1),
             grid_f.expand(-1, -1, self.frames)), dim=-1
        )
        z = F.grid_sample(
            z[:, None], grid, mode="bilinear",
            padding_mode="border", align_corners=True
        )[:, 0]

        tilt = (r[:, 4] - 0.5) * 0.48
        curve = (r[:, 5] - 0.5) * 0.28
        z = z + (tilt * fg + curve * (fg.square() - 0.33)) * strength

        widths = torch.rand(n, 4, 1, 1, device=d)
        offsets = torch.rand(n, 4, 1, 1, device=d)
        tw1 = (widths[:, 0] * (self.frames * 0.145) * strength).floor()
        tw2 = (widths[:, 1] * (self.frames * 0.105) * strength).floor()
        fw1 = (widths[:, 2] * (self.bands * 0.14) * strength).floor()
        fw2 = (widths[:, 3] * (self.bands * 0.10) * strength).floor()

        t1 = (offsets[:, 0] * (self.frames - tw1 + 1)).floor()
        t2 = (offsets[:, 1] * (self.frames - tw2 + 1)).floor()
        f1 = (offsets[:, 2] * (self.bands - fw1 + 1)).floor()
        f2 = (offsets[:, 3] * (self.bands - fw2 + 1)).floor()

        tm = ((self.frame >= t1) & (self.frame < t1 + tw1))
        tm = tm | ((self.frame >= t2) & (self.frame < t2 + tw2))
        fm = ((self.freq >= f1) & (self.freq < f1 + fw1))
        fm = fm | ((self.freq >= f2) & (self.freq < f2 + fw2))
        z = z.masked_fill(tm | fm, 0.0)
        return z

    def forward(self, x, strength=None):
        if strength is not None:
            x = self.waveform_augmentation(x, strength)
        z = self.spectrogram(x)
        if strength is not None:
            z = self.spec_augmentation(z, strength)
        return z[:, None].contiguous(memory_format=torch.channels_last)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, kernel=3, stride=1):
        super().__init__(
            nn.Conv2d(cin, cout, kernel, stride=stride, padding=kernel // 2,
                      bias=False),
            nn.BatchNorm2d(cout, eps=1e-5, momentum=0.08),
            nn.SiLU(inplace=True)
        )


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)
        nn.init.constant_(self.expand.bias, 1.0)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)


class ResidualUnit(nn.Module):
    def __init__(self, cin, cout, stride, se, drop):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout, eps=1e-5, momentum=0.08)
        self.se = SqueezeExcite(cout) if se else nn.Identity()
        if cin != cout or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout, eps=1e-5, momentum=0.08)
            )
        else:
            self.shortcut = nn.Identity()
        self.drop = drop
        nn.init.constant_(self.bn2.weight, 0.7)

    def forward(self, x):
        y = self.conv1(x)
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand((y.shape[0], 1, 1, 1), device=y.device)
            y = y * (mask < keep).to(y.dtype) / keep
        return F.silu(self.shortcut(x) + y)


class SpeechNet(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        configs = (
            ((32, 64, 128, 192), (1, 2, 3, 2)),
            ((32, 64, 112, 192), (1, 2, 3, 3)),
            ((32, 64, 128, 224), (1, 2, 3, 2)),
            ((32, 80, 128, 192), (1, 2, 3, 2))
        )
        widths, depths = configs[variant]
        self.stem = ConvBNAct(1, widths[0], 5, (2, 1))
        blocks = []
        cin = widths[0]
        total = sum(depths)
        index = 0
        for stage, (cout, count) in enumerate(zip(widths, depths)):
            for j in range(count):
                stride = (2, 2) if stage > 0 and j == 0 else (1, 1)
                blocks.append(ResidualUnit(
                    cin, cout, stride, stage >= 1,
                    0.065 * index / max(1, total - 1)
                ))
                cin = cout
                index += 1
        self.blocks = nn.Sequential(*blocks)
        self.head = ConvBNAct(cin, 256, 1)
        self.dropout = nn.Dropout(0.18)
        self.fc = nn.Linear(256, classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = x.mean(dim=(2, 3))
        return self.fc(self.dropout(x))


class Classifier:
    def __init__(self):
        self.models = []
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.inference_batch = 16

    def _make_features(self, variant):
        configs = (
            (64, 160, 400),
            (80, 160, 480),
            (64, 128, 384),
            (72, 160, 400)
        )
        return AudioFeatures(*configs[variant], variant).to(self.device)

    def _make_model(self, variant):
        return SpeechNet(self.classes, variant).to(
            device=self.device, memory_format=torch.channels_last
        )

    def _train_model(self, x, targets, variant, seed, deadline, remaining_models):
        torch.manual_seed(seed)
        cuda = self.device == "cuda"
        d = self.device
        features = self._make_features(variant)
        model = self._make_model(variant)
        ema = self._make_model(variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        params_decay = []
        params_other = []
        for p in model.parameters():
            if p.ndim >= 2:
                params_decay.append(p)
            else:
                params_other.append(p)

        batch = 256 if cuda else 64
        steps = (len(x) + batch - 1) // batch
        peak_lr = (0.0032, 0.0030, 0.0031, 0.0030)[variant]
        lr_tensor = torch.tensor(peak_lr * 0.08, device=d)
        strength = torch.tensor(0.85, device=d)
        ema_rate = torch.tensor(0.04, device=d)
        mix_strength = torch.tensor(0.34, device=d)

        optimizer = torch.optim.AdamW(
            [{"params": params_decay, "weight_decay": 0.025},
             {"params": params_other, "weight_decay": 0.0}],
            lr=lr_tensor if cuda else peak_lr * 0.08,
            betas=(0.9, 0.98), eps=1e-8,
            fused=cuda, capturable=cuda
        )

        source = list(model.parameters())
        averaged = list(ema.parameters())
        for b, eb in zip(model.buffers(), ema.buffers()):
            if b.is_floating_point():
                source.append(b)
                averaged.append(eb)

        indices = torch.empty(batch, dtype=torch.long, device=d)
        indices.copy_(torch.randint(len(x), (batch,), device=d))

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            wave = x.index_select(0, indices).float() * (1.0 / 32768.0)
            labels = targets.index_select(0, indices)
            z = features(wave, strength)

            random_mix = torch.rand(batch, 2, device=d)
            lam = random_mix[:, 0].square() * 0.48
            lam = lam * (random_mix[:, 1] < mix_strength)
            lx = lam[:, None, None, None]
            z = z + lx * (z.roll(1, 0) - z)
            labels = labels + lam[:, None] * (labels.roll(1, 0) - labels)

            with torch.autocast(device_type=d, dtype=torch.bfloat16, enabled=cuda):
                logits = model(z)
            loss = -(labels * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(averaged, source, ema_rate)
            return loss.detach()

        graph = None
        if cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    indices.random_(0, len(x))
                    loss = train_step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                loss = train_step()

        start = time.monotonic()
        epoch_seconds = None
        planned_epochs = 150
        min_epochs = 1
        epoch = 0
        last_progress = 0.0
        finished_steps = 0
        stop = False
        model_deadline = start + (deadline - start) / max(1, remaining_models)

        while epoch < planned_epochs and not stop:
            epoch_start = time.monotonic()
            if epoch_start >= model_deadline - 1.5:
                break

            permutation = torch.randperm(len(x), device=d)
            missing = steps * batch - len(x)
            if missing:
                permutation = torch.cat((permutation, permutation[:missing]))

            for j in range(steps):
                if epoch == 0 and j == 0:
                    last_progress = 0.0

                if j % 16 == 0:
                    progress = (epoch + j / steps) / max(1, planned_epochs)
                    progress = min(1.0, max(last_progress, progress))
                    last_progress = progress
                    warmup = min(5.0, max(1.0, planned_epochs * 0.065))
                    absolute_epoch = epoch + j / steps

                    if absolute_epoch < warmup:
                        lr = peak_lr * (0.08 + 0.92 * absolute_epoch / warmup)
                    else:
                        p = (absolute_epoch - warmup) / max(1.0, planned_epochs - warmup)
                        p = min(1.0, max(0.0, p))
                        lr = peak_lr * (0.008 + 0.992 * 0.5 * (1.0 + math.cos(math.pi * p)))

                    if cuda:
                        lr_tensor.fill_(lr)
                    else:
                        for group in optimizer.param_groups:
                            group["lr"] = lr

                    tail = min(1.0, max(0.0, (progress - 0.78) / 0.22))
                    strength.fill_(1.0 - 0.53 * tail)
                    mix_strength.fill_(0.37 * (1.0 - tail))
                    ema_rate.fill_(max(0.004, min(0.15, 5.0 / (finished_steps + 20.0))))

                indices.copy_(permutation[j * batch:(j + 1) * batch])
                if cuda:
                    graph.replay()
                else:
                    loss = train_step()

                finished_steps += 1

                if (j + 1) % 64 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= model_deadline - 2.0:
                        stop = True
                        break

            if cuda:
                torch.cuda.synchronize()
            now = time.monotonic()
            if not math.isfinite(float(loss)):
                raise FloatingPointError("Non-finite training loss")

            elapsed = now - epoch_start
            epoch += 1
            if not stop:
                if epoch_seconds is None:
                    epoch_seconds = elapsed
                else:
                    epoch_seconds = 0.8 * epoch_seconds + 0.2 * elapsed

                if epoch <= 3:
                    available = max(0.0, model_deadline - now - 4.0)
                    estimate = epoch + int(available / max(0.001, epoch_seconds * 1.035))
                    planned_epochs = min(155, max(min_epochs, estimate))
                elif epoch % 5 == 0:
                    available = max(0.0, model_deadline - now - 3.0)
                    estimate = epoch + int(available / max(0.001, epoch_seconds * 1.015))
                    planned_epochs = max(epoch, min(planned_epochs, estimate))

            if now >= model_deadline - 2.0:
                stop = True

        if cuda:
            torch.cuda.synchronize()
        ema.eval()
        features.eval()
        del graph, optimizer, model, source, averaged, params_decay, params_other
        if cuda:
            torch.cuda.empty_cache()
        return features, ema, epoch, epoch_seconds

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        deadline = start + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.models = []
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda = self.device == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        if x.dtype != torch.int16:
            x = x.to(torch.int16)
        y = torch.as_tensor(np.ascontiguousarray(y_train),
                            device=self.device, dtype=torch.long)
        self.classes = int(y.max().item()) + 1

        counts = torch.bincount(y, minlength=self.classes).float()
        weights = (counts.mean() / counts.clamp_min(1.0)).pow(0.18)
        weights = weights / weights.index_select(0, y).mean()
        onehot = F.one_hot(y, num_classes=self.classes).float()
        targets = (onehot * 0.975 + 0.025 / self.classes)
        targets = targets * weights.index_select(0, y)[:, None]
        del onehot, y, counts, weights

        model_count = 2 if cuda else 1
        variant = 0
        while variant < model_count:
            now = time.monotonic()
            if variant > 0 and now >= deadline - 35.0:
                break
            features, model, epochs, seconds = self._train_model(
                x, targets, variant, int(seed) + 1009 * variant,
                deadline, model_count - variant
            )
            self.models.append((features, model))
            variant += 1

            if cuda and seconds is not None and epochs >= 145:
                remaining = deadline - time.monotonic()
                possible = int(remaining / max(1.0, seconds * 130.0 * 1.12 + 8.0))
                model_count = max(model_count, min(4, variant + possible))

        del x, targets
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False

        self._prepare_inference()
        return self

    @torch.inference_mode()
    def _prepare_inference(self):
        d = self.device
        b = self.inference_batch
        self._infer_input = torch.zeros((b, 16000), dtype=torch.float32, device=d)
        self._rates = torch.tensor(
            [1.0, 0.95, 1.05], dtype=torch.float32, device=d
        ).repeat_interleave(b)[:, None]
        self._shifts = torch.tensor(
            [0.0, -240.0, 240.0], dtype=torch.float32, device=d
        ).repeat_interleave(b)[:, None]
        self._infer_graph = None

        if d == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._infer_output = self._inference_forward(self._infer_input)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self._infer_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._infer_graph, stream=stream):
                self._infer_output = self._inference_forward(self._infer_input)
            self._infer_graph.replay()
            torch.cuda.synchronize()

    def _inference_forward(self, x):
        b = x.shape[0]
        features0 = self.models[0][0]
        wave = x.repeat(3, 1)
        wave = features0.resample(wave, self._rates, self._shifts)
        wave = torch.cat((x, wave[b:]), dim=0)
        total = None
        for features, model in self.models:
            z = features(wave)
            logits = model(z).float()
            logits = logits.reshape(3, b, self.classes)
            scores = logits[0] * 0.54 + (logits[1] + logits[2]) * 0.23
            total = scores if total is None else total + scores
        return total.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        b = self.inference_batch
        result = torch.empty(n, dtype=torch.long, device=self.device)
        for i in range(0, n, b):
            count = min(b, n - i)
            wave = torch.as_tensor(
                np.ascontiguousarray(X[i:i + count]), device=self.device
            )
            self._infer_input.zero_()
            self._infer_input[:count].copy_(wave)
            self._infer_input.mul_(1.0 / 32768.0)
            if self._infer_graph is not None:
                self._infer_graph.replay()
                pred = self._infer_output
            else:
                pred = self._inference_forward(self._infer_input)
            result[i:i + count].copy_(pred[:count])
        return result.cpu().numpy()
