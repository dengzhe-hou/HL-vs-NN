import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFeatures(nn.Module):
    def __init__(self, bands, hop, frames, win_length, preemphasis, cmn):
        super().__init__()
        self.bands = bands
        self.hop = hop
        self.frames = frames
        self.win_length = win_length
        self.preemphasis = preemphasis
        self.cmn = cmn
        self.nfft = 512
        self.length = (frames - 1) * hop + win_length

        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer(
            "positions",
            torch.arange(self.length, dtype=torch.float32) - (self.length - 1) * 0.5
        )
        self.register_buffer("time_axis", torch.arange(frames, dtype=torch.float32))
        self.register_buffer("freq_axis", torch.arange(bands, dtype=torch.float32))

        low = math.log1p(30.0 / 700.0)
        high = math.log1p(7900.0 / 700.0)
        edges = 700.0 * (torch.linspace(low, high, bands + 2).exp() - 1.0)
        hz = torch.arange(self.nfft // 2 + 1, dtype=torch.float32) * (16000.0 / self.nfft)
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("filters", filters.t().contiguous())

        self.register_buffer(
            "test_speed",
            torch.tensor([1.0, 1.0, 1.0, 0.945, 1.055], dtype=torch.float32)[:, None]
        )
        self.register_buffer(
            "test_shift",
            torch.tensor([0.0, -480.0, 480.0, 0.0, 0.0], dtype=torch.float32)[:, None]
        )

    def resample(self, x, speed, shift):
        positions = self.positions[None, :] * speed + 7999.5 + shift
        left = positions.floor()
        frac = positions - left
        left = left.long()
        a = x.gather(1, left.clamp(0, 15999))
        b = x.gather(1, (left + 1).clamp(0, 15999))
        values = torch.lerp(a, b, frac)
        return values * ((positions >= 0.0) & (positions <= 15999.0))

    def waveform_augmentation(self, x):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 10, device=d)
        speed = torch.exp((r[:, 0:1] - 0.5) * 0.30)
        speed = torch.where(r[:, 1:2] < 0.18, torch.ones_like(speed), speed)
        shift = (r[:, 2:3] - 0.5) * 3200.0
        x = self.resample(x, speed, shift)

        delay = (r[:, 3:4] * 1150.0 + 90.0).long()
        indices = torch.arange(self.length, device=d)[None, :] - delay
        echo = x.gather(1, indices.clamp_min(0)) * (indices >= 0)
        strength = (r[:, 4:5] * 0.48 - 0.19) * (r[:, 5:6] < 0.38)
        x = x + strength * echo

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        noise = torch.randn_like(x)
        colored = F.interpolate(
            torch.randn(n, 1, self.length // 8, device=d),
            size=self.length,
            mode="linear",
            align_corners=False
        ).squeeze(1)
        color = r[:, 6:7]
        noise = noise * (1.0 - color) + colored * color
        amplitude = torch.exp(-0.11512925465 * (15.0 + 25.0 * r[:, 7:8]))
        amplitude = amplitude * (r[:, 8:9] < 0.72)
        return x + noise * (rms * amplitude)

    def spectrogram(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1
        )
        frames = x.unfold(1, self.win_length, self.hop) * self.window
        spectrum = torch.fft.rfft(frames, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2)
        peak = mel.amax(dim=(1, 2), keepdim=True).clamp_min(1e-10)
        z = torch.log(mel + peak * 1e-7 + 1e-12)
        mean = z.mean(dim=(1, 2), keepdim=True)
        z = z - mean
        z = z - self.cmn * z.mean(dim=2, keepdim=True)
        scale = z.square().mean(dim=(1, 2), keepdim=True).clamp_min(0.04).rsqrt()
        return z * scale

    def masks(self, axis, batch, count, width):
        d = axis.device
        length = axis.numel()
        widths = torch.randint(0, width + 1, (batch, count, 1), device=d)
        starts = torch.floor(
            torch.rand(batch, count, 1, device=d) * (length - widths + 1)
        )
        pos = axis[None, None, :] - starts
        return ((pos >= 0) & (pos < widths)).any(1)

    def augment_spectrogram(self, z):
        n = z.shape[0]
        d = z.device
        r = torch.rand(n, 5, 1, device=d)

        scale = 1.0 + (r[:, 0] - 0.5) * 0.20
        center = (self.frames - 1) * 0.5
        t = (self.time_axis[None, :] - center) * scale + center
        t = t.clamp(0, self.frames - 1)
        left = t.floor().long()
        frac = (t - left)[:, None, :]
        a = z.gather(2, left[:, None, :].expand(-1, self.bands, -1))
        b = z.gather(
            2, (left + 1).clamp_max(self.frames - 1)[:, None, :].expand(-1, self.bands, -1)
        )
        z = torch.lerp(a, b, frac)

        slope = (r[:, 1] - 0.5) * 0.55
        f = self.freq_axis[None, :] / (self.bands - 1) - 0.5
        z = z + (slope * f)[:, :, None]

        tm = self.masks(self.time_axis, n, 2, max(1, self.frames // 9))
        fm = self.masks(self.freq_axis, n, 2, max(1, self.bands // 10))
        mask = tm[:, None, :] | fm[:, :, None]
        return z.masked_fill(mask, 0.0)

    def train_features(self, x):
        x = self.waveform_augmentation(x)
        z = self.spectrogram(x)
        z = self.augment_spectrogram(z)
        return z.unsqueeze(1)

    def test_features(self, x):
        x = x.expand(5, -1)
        x = self.resample(x, self.test_speed, self.test_shift)
        return self.spectrogram(x).unsqueeze(1)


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
    def __init__(self, in_channels, out_channels, stride, se, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation(out_channels) if se else nn.Identity()
        if in_channels != out_channels or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip = nn.Identity()
        self.drop = drop

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.se(y)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            gate = torch.rand(
                y.shape[0], 1, 1, 1, device=y.device, dtype=torch.float32
            ) < keep
            y = y * gate.to(y.dtype) / keep
        return F.silu(self.skip(x) + y)


class FrequencyBias(nn.Module):
    def __init__(self, channels, bins):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, bins, 1))

    def forward(self, x):
        return x + self.bias.to(x.dtype)


class SpeechNet(nn.Module):
    def __init__(self, bands, widths, depths, classes, dropout):
        super().__init__()
        w = widths[0]
        self.stem = nn.Sequential(
            nn.Conv2d(1, w, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(),
            FrequencyBias(w, (bands + 1) // 2)
        )
        bins = (bands + 1) // 2
        previous = w
        layers = []
        strides = [(1, 1), (2, 1), (2, 2), (2, 2)]
        total = sum(depths)
        index = 0
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = strides[stage] if block == 0 else (1, 1)
                layers.append(
                    ResidualBlock(
                        previous,
                        width,
                        stride,
                        se=stage >= 1,
                        drop=0.07 * index / max(1, total - 1)
                    )
                )
                previous = width
                index += 1
                if stride[0] == 2:
                    bins = (bins + 1) // 2
            if stage in (1, 2):
                layers.append(FrequencyBias(width, bins))

        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(previous, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU()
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
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.65)
            elif isinstance(m, SqueezeExcitation):
                nn.init.zeros_(m.expand.weight)
                nn.init.constant_(m.expand.bias, 1.0)

    def forward(self, x):
        x = self.head(self.body(self.stem(x)))
        x = x.float()
        mean = x.mean((2, 3))
        deviation = (x.square().mean((2, 3)) - mean.square()).clamp_min(1e-5).sqrt()
        return self.classifier(self.dropout(torch.cat((mean, deviation), dim=1)))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.graph = None

    def _configuration(self, index):
        configs = [
            (
                (80, 125, 144, 400, 0.90, 0.45),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.20,
                0.0030,
                112
            ),
            (
                (64, 160, 112, 480, 0.97, 0.70),
                (32, 64, 128, 224),
                (2, 3, 3, 2),
                0.20,
                0.0028,
                118
            ),
            (
                (96, 128, 140, 512, 0.65, 0.30),
                (32, 64, 128, 192),
                (2, 2, 3, 2),
                0.22,
                0.0028,
                106
            )
        ]
        return configs[index]

    def _train_one(self, x, y, index, deadline):
        feature_args, widths, depths, dropout, peak_lr, epochs = self._configuration(index)
        frontend = AudioFeatures(*feature_args).to(self.device)
        model = SpeechNet(
            feature_args[0], widths, depths, self.classes, dropout
        ).to(device=self.device, memory_format=torch.channels_last)

        ema = SpeechNet(
            feature_args[0], widths, depths, self.classes, dropout
        ).to(device=self.device, memory_format=torch.channels_last)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay = []
        no_decay = []
        for name, p in model.named_parameters():
            if p.ndim >= 2 and not name.endswith("bias"):
                decay.append(p)
            else:
                no_decay.append(p)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0}
            ],
            lr=peak_lr,
            betas=(0.9, 0.99),
            eps=1e-8,
            fused=self.cuda
        )

        source_params = list(model.parameters())
        target_params = list(ema.parameters())
        source_buffers = [b for b in model.buffers() if b.is_floating_point()]
        target_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        batch = 256 if self.cuda else 64
        n = x.shape[0]
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = epochs * steps_per_epoch
        onehot = F.one_hot(y, num_classes=self.classes).float()
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        step = 0
        clock_progress = 0.0
        last_progress = 0.0
        done = False
        model.train()

        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            extra = steps_per_epoch * batch - n
            if extra:
                order = torch.cat((order, order[:extra]))
            for idx in order.split(batch):
                if step % 24 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    clock_progress = (now - start) / duration
                    if now >= deadline:
                        done = True
                        break

                progress = max(step / total_steps, clock_progress)
                progress = min(1.0, max(last_progress, progress))
                last_progress = progress
                warmup = 0.055
                if progress < warmup:
                    multiplier = 0.05 + 0.95 * progress / warmup
                else:
                    phase = (progress - warmup) / (1.0 - warmup)
                    multiplier = 0.008 + 0.992 * 0.5 * (1.0 + math.cos(math.pi * phase))
                lr = peak_lr * multiplier
                for group in optimizer.param_groups:
                    group["lr"] = lr

                with torch.no_grad():
                    audio = x.index_select(0, idx).float().mul_(1.0 / 32768.0)
                    features = frontend.train_features(audio)
                    targets = onehot.index_select(0, idx)
                    if progress < 0.90:
                        mix_probability = 0.45 if index != 1 else 0.35
                        mix = torch.rand(batch, 1, device=self.device)
                        mix = 0.5 * mix.pow(2.5)
                        mix = mix * (
                            torch.rand(batch, 1, device=self.device) < mix_probability
                        )
                        permutation = torch.randperm(batch, device=self.device)
                        features = torch.lerp(
                            features,
                            features.index_select(0, permutation),
                            mix[:, :, None, None]
                        )
                        targets = torch.lerp(
                            targets, targets.index_select(0, permutation), mix
                        )
                    smoothing = 0.025 if progress < 0.85 else 0.01
                    targets = targets * (1.0 - smoothing) + smoothing / self.classes
                    features = features.contiguous(memory_format=torch.channels_last)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device,
                    dtype=torch.bfloat16,
                    enabled=self.cuda
                ):
                    logits = model(features)
                    loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
                loss.backward()
                optimizer.step()

                if step % 4 == 0:
                    with torch.no_grad():
                        coefficient = max(0.012, 4.0 / (step + 4.0))
                        torch._foreach_lerp_(target_params, source_params, coefficient)
                        torch._foreach_lerp_(target_buffers, source_buffers, coefficient)

                step += 1

            if done:
                break
            if not torch.isfinite(loss.detach()).item():
                raise FloatingPointError("Nonfinite training loss")

        if self.cuda:
            torch.cuda.synchronize()
        if step == 0:
            raise RuntimeError("Training time exhausted before the first update")

        ema.eval()
        frontend.eval()
        self.models.append(ema)
        self.frontends.append(frontend)
        return time.monotonic() - start

    @torch.no_grad()
    def _infer_one(self, pcm):
        audio = pcm.float().mul(1.0 / 32768.0)
        output = None
        for frontend, model in zip(self.frontends, self.models):
            z = frontend.test_features(audio)
            z = z.contiguous(memory_format=torch.channels_last)
            logits = model(z).float()
            logits = (
                0.38 * logits[0]
                + 0.15 * (logits[1] + logits[2])
                + 0.16 * (logits[3] + logits[4])
            )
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
            for _ in range(4):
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
        self.graph = None

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.885)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(
            np.asarray(X_train, dtype=np.int16), device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        self.classes = int(y.max().item()) + 1

        training_end = start + 4070.0
        first_end = min(training_end, start + 1910.0)
        first_duration = self._train_one(x, y, 0, first_end)

        now = time.monotonic()
        remaining = training_end - now
        if remaining > max(120.0, first_duration * 0.32):
            if remaining > first_duration * 1.85:
                second_end = now + remaining * 0.51
            else:
                second_end = training_end
            second_duration = self._train_one(x, y, 1, second_end)

            now = time.monotonic()
            remaining = training_end - now
            if remaining > max(180.0, 0.55 * min(first_duration, second_duration)):
                self._train_one(x, y, 2, training_end)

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
