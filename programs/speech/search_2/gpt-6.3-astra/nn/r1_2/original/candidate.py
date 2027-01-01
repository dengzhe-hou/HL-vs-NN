import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AudioFrontend(nn.Module):
    def __init__(self, bands=80, window=400, hop=160, preemphasis=0.97):
        super().__init__()
        self.bands = bands
        self.window = window
        self.hop = hop
        self.preemphasis = preemphasis
        self.nfft = 512
        self.register_buffer("win", torch.hann_window(window))
        edges = 700.0 * (
            torch.linspace(math.log1p(25.0 / 700.0),
                           math.log1p(7900.0 / 700.0),
                           bands + 2).exp() - 1.0
        )
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("filters", filters)
        self.register_buffer("samples", torch.arange(16000, dtype=torch.float32)[None])
        self.register_buffer("freq", torch.arange(bands, dtype=torch.float32)[None, None])
        self.register_buffer("frames", torch.arange(16000 // hop + 1,
                                                     dtype=torch.float32)[None, None])

    def resample(self, x, speed, shift):
        p = (self.samples - 7999.5) * speed + 7999.5 + shift
        left = p.floor()
        frac = p - left
        index = left.long().clamp_(0, 15998)
        a = x.gather(1, index)
        b = x.gather(1, index + 1)
        return (a + (b - a) * frac) * ((p >= 0.0) & (p < 15999.0))

    def augment_audio(self, x):
        n = x.shape[0]
        d = x.device
        r = torch.rand(n, 13, device=d)
        speed = 1.0 + (r[:, 0:1] - 0.5) * 0.32
        speed = torch.where(r[:, 1:2] < 0.15, torch.ones_like(speed), speed)
        shift = (r[:, 2:3] - 0.5) * 3200.0
        x = self.resample(x, speed, shift)

        delay = (r[:, 3:4] * 1500.0 + 180.0).long()
        idx = self.samples.long() - delay
        echo = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        gain = (0.08 + 0.32 * r[:, 4:5]) * (r[:, 5:6] < 0.32)
        x = x + echo * gain

        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        noise = torch.randn_like(x)
        noise_level = torch.exp(-0.11512925465 * (13.0 + 29.0 * r[:, 6:7]))
        noise_level = noise_level * (r[:, 7:8] < 0.78)
        background = x.flip(0).roll(5743, dims=1)
        bg_rms = background.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        bg_level = torch.exp(-0.11512925465 * (12.0 + 18.0 * r[:, 8:9]))
        bg_level = bg_level * (r[:, 9:10] < 0.23)
        x = x + rms * (noise * noise_level + background * (bg_level / bg_rms))

        scale = (0.5 + 1.5 * r[:, 10:11]) / rms.clamp_min(1e-5)
        clipped = torch.tanh(x * scale * 0.18) / (scale * 0.18)
        return torch.where(r[:, 11:12] < 0.15, clipped, x)

    def spectrogram(self, x):
        x = x - x.mean(1, keepdim=True)
        x = torch.cat((x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), 1)
        x = F.pad(x, (self.window // 2, self.window // 2))
        x = x.unfold(1, self.window, self.hop) * self.win
        spectrum = torch.fft.rfft(x, n=self.nfft, dim=-1)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = F.linear(power, self.filters).transpose(1, 2)
        peak = mel.amax((1, 2), keepdim=True)
        mel = torch.log(mel + peak * 1e-7 + 1e-12)
        mean = mel.mean((1, 2), keepdim=True)
        z = mel - mean
        z = z * torch.rsqrt(z.square().mean((1, 2), keepdim=True) + 1e-5)
        centered = mel - mel.mean(2, keepdim=True)
        centered = centered * torch.rsqrt(
            centered.square().mean(2, keepdim=True) + 0.16
        )
        return torch.stack((z, centered), 1)

    def mask(self, z):
        n, _, f, t = z.shape
        d = z.device
        r = torch.rand(n, 2, 4, device=d)
        fw = torch.floor(r[:, :, 0:1] * (0.125 * f + 1.0))
        fs = torch.floor(r[:, :, 1:2] * (f - fw + 1.0))
        tw = torch.floor(r[:, :, 2:3] * (0.14 * t + 1.0))
        ts = torch.floor(r[:, :, 3:4] * (t - tw + 1.0))
        fm = ((self.freq >= fs) & (self.freq < fs + fw)).any(1)
        tm = ((self.frames >= ts) & (self.frames < ts + tw)).any(1)
        mask = fm[:, None, :, None] | tm[:, None, None, :]
        return z.masked_fill(mask, 0.0)

    def training_features(self, x):
        x = self.augment_audio(x)
        z = self.spectrogram(x)
        n = z.shape[0]
        d = z.device
        r = torch.rand(n, 4, device=d)
        slope = (r[:, 0:1] - 0.5) * 0.65
        tilt = slope[:, :, None] * (self.freq.transpose(1, 2) / self.bands - 0.5)
        z[:, 0] = z[:, 0] + tilt
        z = self.mask(z)
        lam = 0.48 * r[:, 1].square() * (r[:, 2] < 0.55)
        z = torch.lerp(z, z.flip(0), lam[:, None, None, None])
        return z.contiguous(memory_format=torch.channels_last), lam


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s))).sigmoid()
        return x * s[:, :, None, None]


class ResidualUnit(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1), se=False, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcite(cout) if se else nn.Identity()
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout)
            )
        else:
            self.skip = nn.Identity()
        self.drop = drop

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.se(y)
        if self.training and self.drop > 0.0:
            keep = torch.rand((x.shape[0], 1, 1, 1), device=x.device) >= self.drop
            y = y * keep.to(y.dtype) / (1.0 - self.drop)
        return F.silu(self.skip(x) + y)


class SpeechNet(nn.Module):
    def __init__(self, bands, classes, variant=0):
        super().__init__()
        if variant == 0:
            widths = (32, 64, 128, 192)
            depths = (2, 2, 3, 2)
        else:
            widths = (32, 64, 112, 192)
            depths = (2, 3, 3, 2)
        self.stem = nn.Sequential(
            nn.Conv2d(2, widths[0], 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(widths[0])
        )
        self.frequency_bias = nn.Parameter(
            torch.zeros(1, widths[0], (bands + 1) // 2, 1)
        )
        units = []
        cin = widths[0]
        total = sum(depths)
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for i in range(depth):
                stride = (2, 2) if stage > 0 and i == 0 else (1, 1)
                units.append(ResidualUnit(
                    cin, width, stride, se=stage >= 2,
                    drop=0.065 * len(units) / (total - 1)
                ))
                cin = width
        self.body = nn.Sequential(*units)
        self.head = nn.Sequential(
            nn.Conv2d(cin, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )
        self.dropout = nn.Dropout(0.22)
        self.classifier = nn.Linear(512, classes)
        self.apply(self.initialize)
        for module in self.modules():
            if isinstance(module, ResidualUnit):
                nn.init.constant_(module.bn2.weight, 0.5)

    @staticmethod
    def initialize(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = F.silu(x + self.frequency_bias.to(x.dtype))
        x = self.head(self.body(x))
        mean = x.mean((2, 3))
        second = x.square().mean((2, 3))
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.classifier(self.dropout(torch.cat((mean, std), 1)))


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.weights = []
        self._graph = None

    def _make_optimizer(self, model, lr):
        decay = []
        no_decay = []
        for name, p in model.named_parameters():
            if p.ndim <= 1 or name == "frequency_bias":
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [
            {"params": decay, "weight_decay": 0.035},
            {"params": no_decay, "weight_decay": 0.0}
        ]
        return torch.optim.AdamW(
            groups, lr=lr, betas=(0.9, 0.995), eps=1e-8,
            fused=True, capturable=True
        )

    def _train_model(self, x, y, variant, budget, max_epochs):
        start = time.monotonic()
        device = self.device
        bands, window, hop, pre = (
            (80, 400, 160, 0.97) if variant == 0
            else (64, 480, 128, 0.94)
        )
        frontend = AudioFrontend(bands, window, hop, pre).to(device)
        model = SpeechNet(bands, self.classes, variant).to(
            device=device, memory_format=torch.channels_last
        )
        ema = SpeechNet(bands, self.classes, variant).to(
            device=device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()
        batch = 256
        steps = x.shape[0] // batch
        lr = torch.tensor(0.00025, device=device)
        optimizer = self._make_optimizer(model, lr)
        index = torch.empty(batch, device=device, dtype=torch.long)
        graph = torch.cuda.CUDAGraph()
        source = list(model.parameters())
        target = list(ema.parameters())
        source_buffers = [v for v in model.buffers() if v.is_floating_point()]
        target_buffers = [v for v in ema.buffers() if v.is_floating_point()]
        loss_value = torch.zeros((), device=device)
        ema_alpha = torch.tensor(0.08, device=device)

        def step():
            optimizer.zero_grad(set_to_none=True)
            xb = x.index_select(0, index).float().mul_(1.0 / 32768.0)
            labels = y.index_select(0, index)
            features, lam = frontend.training_features(xb)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(features)
            logp = F.log_softmax(logits.float(), dim=1)
            a = -logp.gather(1, labels[:, None]).squeeze(1)
            b = -logp.gather(1, labels.flip(0)[:, None]).squeeze(1)
            loss = (0.975 * torch.lerp(a, b, lam) - 0.025 * logp.mean(1)).mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(target, source, ema_alpha)
                torch._foreach_lerp_(target_buffers, source_buffers, 0.04)
                loss_value.copy_(loss.detach())

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                index.copy_(torch.randint(x.shape[0], (batch,), device=device))
                step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            step()

        epoch_times = []
        planned = max_epochs
        peak_lr = 0.0032 if variant == 0 else 0.0030
        finished = 0
        for epoch in range(max_epochs):
            elapsed = time.monotonic() - start
            if epoch >= 2:
                estimate = sum(epoch_times[-5:]) / len(epoch_times[-5:])
                available = max(0.0, budget - elapsed - 4.0)
                possible = epoch + int(available / (estimate * 1.025))
                planned = min(planned, max(epoch + 1, possible))
                if available < estimate * 0.93:
                    break
            if epoch >= planned:
                break

            warmup = min(5, max(1, planned // 10))
            if epoch < warmup:
                rate = peak_lr * (0.12 + 0.88 * (epoch + 1) / warmup)
            else:
                progress = (epoch - warmup + 1) / max(1, planned - warmup)
                rate = 0.000018 + 0.5 * (peak_lr - 0.000018) * (
                    1.0 + math.cos(math.pi * min(progress, 1.0))
                )
            lr.fill_(rate)
            ema_alpha.fill_(0.06 if epoch < 3 else 0.012)
            tick = time.monotonic()
            permutation = torch.randperm(x.shape[0], device=device)
            batches = permutation[:steps * batch].view(steps, batch)
            for j in range(steps):
                index.copy_(batches[j])
                graph.replay()
            torch.cuda.synchronize()
            duration = time.monotonic() - tick
            epoch_times.append(duration)
            finished = epoch + 1
            if not math.isfinite(loss_value.item()):
                raise FloatingPointError("Non-finite training loss")
            if finished >= planned:
                break
            if time.monotonic() - start >= budget - 3.0:
                break

        torch.cuda.synchronize()
        del graph, optimizer, model
        ema.eval()
        self.frontends.append(frontend)
        self.models.append(ema)
        self.weights.append(1.0 if variant == 0 else min(1.0, finished / 65.0))
        return finished, sum(epoch_times) / max(1, len(epoch_times))

    @torch.no_grad()
    def _forward_single(self, pcm):
        x = pcm.float().mul(1.0 / 32768.0)
        speed = self._speeds
        shift = self._shifts
        views = self.frontends[0].resample(x.expand(speed.shape[0], -1), speed, shift)
        views[0].copy_(x[0])
        result = None
        for frontend, model, weight in zip(self.frontends, self.models, self.weights):
            z = frontend.spectrogram(views).contiguous(memory_format=torch.channels_last)
            logits = model(z).float()
            prediction = (logits * self._view_weights).sum(0) * weight
            result = prediction if result is None else result + prediction
        return result.argmax().reshape(1)

    @torch.no_grad()
    def _prepare_prediction(self):
        self._speeds = torch.tensor(
            [[1.0], [0.955], [1.045], [1.0], [1.0]],
            device=self.device
        )
        self._shifts = torch.tensor(
            [[0.0], [0.0], [0.0], [-480.0], [480.0]],
            device=self.device
        )
        self._view_weights = torch.tensor(
            [[0.44], [0.17], [0.17], [0.11], [0.11]],
            device=self.device
        )
        self._input = torch.zeros((1, 16000), device=self.device, dtype=torch.int16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._forward_single(self._input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._output = self._forward_single(self._input)
        self._graph.replay()
        torch.cuda.synchronize()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device("cuda")
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self._graph = None
        self.models = []
        self.frontends = []
        self.weights = []
        self.classes = int(np.max(y_train)) + 1
        x = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.int16),
            device=self.device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device
        )
        torch.cuda.synchronize()
        remaining = 4090.0 - (time.monotonic() - start)
        epochs, epoch_time = self._train_model(
            x, y, variant=0, budget=min(remaining, 2650.0), max_epochs=125
        )
        remaining = 4090.0 - (time.monotonic() - start)
        if epochs >= 55 and remaining > max(300.0, 42.0 * epoch_time):
            self._train_model(
                x, y, variant=1, budget=remaining, max_epochs=115
            )
        del x, y
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self._prepare_prediction()
        return self

    @torch.no_grad()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        result = torch.empty(n, device=self.device, dtype=torch.long)
        for begin in range(0, n, 512):
            end = min(begin + 512, n)
            pcm = torch.as_tensor(
                np.ascontiguousarray(X[begin:end], dtype=np.int16),
                device=self.device
            )
            for j in range(end - begin):
                self._input.copy_(pcm[j:j + 1])
                self._graph.replay()
                result[begin + j:begin + j + 1].copy_(self._output)
        return result.cpu().numpy()
