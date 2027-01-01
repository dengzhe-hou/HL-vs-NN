import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SpeechFeatures(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.nmel = 64
        self.hop = 160
        self.nfft = 512
        self.win_length = (400, 480, 352)[variant]
        self.preemphasis = (0.97, 0.94, 0.98)[variant]

        window = torch.hann_window(self.win_length)
        left = (512 - self.win_length) // 2
        self.register_buffer("window", F.pad(window, (left, 512 - left - self.win_length)))

        low = (40.0, 25.0, 55.0)[variant]
        high = (7800.0, 8000.0, 7600.0)[variant]
        edges = 700.0 * torch.expm1(
            torch.linspace(math.log1p(low / 700.0), math.log1p(high / 700.0), 66)
        )
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("filters", filters.t().contiguous())

        self.register_buffer("samples", torch.arange(16000, dtype=torch.float32)[None])
        self.register_buffer("times", torch.arange(100, dtype=torch.float32)[None, None])
        self.register_buffer("freqs", torch.arange(64, dtype=torch.float32)[None, None])

    def resample(self, x, speed, shift):
        pos = (self.samples - 7999.5) * speed + 7999.5 + shift
        base = pos.floor()
        frac = pos - base
        idx = base.long()
        a = x.gather(1, idx.clamp(0, 15999))
        b = x.gather(1, (idx + 1).clamp(0, 15999))
        return torch.lerp(a, b, frac) * ((pos >= 0) & (pos <= 15999))

    def waveform(self, x, strength):
        n = x.shape[0]
        device = x.device
        r = torch.rand((n, 8), device=device)
        rate = (0.145, 0.16, 0.125)[self.variant]
        speed = 1.0 + (r[:, 0:1] * 2.0 - 1.0) * rate * strength
        shift = (r[:, 1:2] * 2.0 - 1.0) * 1650.0 * strength
        x = self.resample(x, speed, shift)

        delay = (r[:, 2:3] * 1250.0 + 100.0).long()
        idx = self.samples.long() - delay
        echo = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        echo_gain = (r[:, 3:4] * 0.36 - 0.13) * (r[:, 4:5] < 0.35)
        x = x + echo_gain * strength * echo

        rms = x.square().mean(1, keepdim=True).add_(1e-10).sqrt_()
        noise = torch.randn_like(x)
        noise_level = torch.exp(-3.0 - 4.5 * r[:, 5:6])
        noise_level = noise_level * (r[:, 6:7] < 0.80) * strength
        x = x + noise * (rms * noise_level)
        return x

    def spectrogram(self, x):
        x = x - x.mean(dim=1, keepdim=True)
        x = x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1e-9)
        x = torch.cat((x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1)
        x = F.pad(x, (176, 176))
        frames = x.unfold(1, 512, 160) * self.window
        fft = torch.fft.rfft(frames, n=512, dim=-1)
        power = fft.real.square() + fft.imag.square()
        mel = torch.matmul(power, self.filters)
        mel = torch.log(mel + 1e-6)
        mel = mel.transpose(1, 2)
        mean = mel.mean(dim=(1, 2), keepdim=True)
        mel = mel - mean
        mel = mel * torch.rsqrt(mel.square().mean(dim=(1, 2), keepdim=True) + 1e-5)
        local = mel - mel.mean(dim=2, keepdim=True)
        local = local * torch.rsqrt(local.square().mean(dim=2, keepdim=True) + 0.12)
        return torch.stack((mel, local), dim=1)

    def mask(self, z, strength):
        n = z.shape[0]
        device = z.device
        r = torch.rand((n, 10, 1), device=device)
        tw = ((16.0 * strength + 1.0) * r[:, 0:2]).floor()
        ts = ((101.0 - tw) * r[:, 2:4]).floor()
        fw = ((8.0 * strength + 1.0) * r[:, 4:6]).floor()
        fs = ((65.0 - fw) * r[:, 6:8]).floor()
        tm = ((self.times >= ts) & (self.times < ts + tw)).any(dim=1)
        fm = ((self.freqs >= fs) & (self.freqs < fs + fw)).any(dim=1)
        m = tm[:, None, :] | fm[:, :, None]
        z = z.masked_fill(m[:, None], 0.0)

        gain = 1.0 + (r[:, 8:9] - 0.5) * 0.25 * strength
        tilt = (r[:, 9:10] - 0.5) * 0.45 * strength
        freq_gain = gain + tilt * (self.freqs - 31.5) / 32.0
        return z * freq_gain[:, :, :, None]

    def forward(self, x, strength=None):
        if strength is not None:
            x = self.waveform(x, strength)
        z = self.spectrogram(x)
        if strength is not None:
            z = self.mask(z, strength)
        return z.contiguous(memory_format=torch.channels_last)


class SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, use_se):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcite(cout) if use_se else nn.Identity()
        self.drop = drop
        if cin != cout or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        if self.training and self.drop > 0:
            keep = torch.rand((y.shape[0], 1, 1, 1), device=y.device) >= self.drop
            y = y * keep.to(y.dtype) * (1.0 / (1.0 - self.drop))
        return F.silu(self.shortcut(x) + y)


class SpeechNet(nn.Module):
    def __init__(self, variant):
        super().__init__()
        widths = (
            (32, 64, 128, 192),
            (32, 64, 128, 224),
            (32, 64, 112, 192),
        )[variant]
        depths = (
            (2, 3, 4, 3),
            (2, 3, 4, 3),
            (2, 3, 5, 3),
        )[variant]
        strides = (
            ((1, 1), (2, 2), (2, 2), (2, 2)),
            ((1, 1), (2, 2), (2, 2), (2, 1)),
            ((1, 1), (2, 2), (2, 2), (2, 2)),
        )[variant]
        self.stem = nn.Sequential(
            nn.Conv2d(2, widths[0], (5, 5), stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )
        blocks = []
        cin = widths[0]
        total = sum(depths)
        index = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = strides[stage] if j == 0 else (1, 1)
                drop = 0.085 * index / (total - 1)
                blocks.append(ResidualBlock(cin, cout, stride, drop, stage >= 1))
                cin = cout
                index += 1
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Conv2d(cin, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(),
        )
        self.dropout = nn.Dropout(0.20)
        self.fc = nn.Linear(256, 35)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.5)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = x.mean((2, 3))
        return self.fc(self.dropout(x))


class Classifier:
    def __init__(self):
        self.models = []
        self.features = []
        self.inference_graph = None

    def _make_model(self, variant):
        return SpeechNet(variant).to(
            device=self.device, memory_format=torch.channels_last
        )

    def _train_model(self, x, targets, variant, deadline, requested_epochs):
        device = self.device
        n = x.shape[0]
        batch = 256
        steps = (n + batch - 1) // batch
        model = self._make_model(variant)
        feature = SpeechFeatures(variant).to(device)
        ema = self._make_model(variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        max_lr = (0.0032, 0.0028, 0.0030)[variant]
        lr_tensor = torch.tensor(max_lr * 0.075, device=device)
        strength = torch.ones((), device=device)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr_tensor,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=True,
            capturable=True,
        )

        source = [p.detach() for p in model.parameters()]
        shadow = [p.detach() for p in ema.parameters()]
        source_buffers = [b for b in model.buffers() if b.is_floating_point()]
        shadow_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        indices = torch.arange(batch, device=device)
        mix_probability = (0.36, 0.42, 0.30)[variant]

        def step():
            optimizer.zero_grad(set_to_none=True)
            wav = x.index_select(0, indices).float().mul_(1.0 / 32768.0)
            label = targets.index_select(0, indices)
            z = feature(wav, strength)
            r = torch.rand((batch, 2), device=device)
            mix = 0.48 * r[:, 0].square() * (r[:, 1] < mix_probability * strength)
            partner = z.flip(0)
            z = torch.lerp(z, partner, mix[:, None, None, None])
            label = torch.lerp(label, label.flip(0), mix[:, None])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(z)
            logprob = F.log_softmax(logits.float(), dim=1)
            loss = -(label * logprob).sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadow, source, 0.005)
                torch._foreach_lerp_(shadow_buffers, source_buffers, 0.025)
            return loss.detach()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                indices.copy_(torch.randint(n, (batch,), device=device))
                step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph, stream=stream):
            graph_loss = step()

        with torch.no_grad():
            torch._foreach_copy_(shadow, source)
            torch._foreach_copy_(shadow_buffers, source_buffers)

        start = time.monotonic()
        epoch_times = []
        planned = requested_epochs
        completed = 0
        progress = 0.0

        for epoch in range(requested_epochs):
            now = time.monotonic()
            remaining = deadline - now
            if epoch_times:
                epoch_cost = sum(epoch_times[-5:]) / len(epoch_times[-5:])
                available = max(0, int((remaining - 1.5) / max(epoch_cost, 1e-3)))
                if available == 0:
                    break
                if epoch >= 2:
                    planned = min(planned, epoch + available)
            if remaining <= 1.5:
                break

            warmup = min(6, max(2, planned // 15))
            if epoch < warmup:
                lr = max_lr * (0.10 + 0.90 * (epoch + 1) / warmup)
            else:
                progress = max(
                    progress,
                    (epoch - warmup) / max(1, planned - warmup - 1),
                )
                progress = min(progress, 1.0)
                lr = max_lr * (0.009 + 0.991 * 0.5 * (1.0 + math.cos(math.pi * progress)))

            fraction = epoch / max(1, planned - 1)
            aug = 1.0 - 0.68 * max(0.0, min(1.0, (fraction - 0.81) / 0.19))
            lr_tensor.fill_(lr)
            strength.fill_(aug)

            permutation = torch.randperm(n, device=device)
            extra = steps * batch - n
            if extra:
                permutation = torch.cat((permutation, permutation[:extra]))
            permutation = permutation.view(steps, batch)

            interrupted = False
            for j in range(steps):
                indices.copy_(permutation[j])
                graph.replay()
                if (j + 1) % 64 == 0:
                    torch.cuda.synchronize()
                    if time.monotonic() >= deadline - 1.5:
                        interrupted = True
                        break

            loss_value = graph_loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite training loss")

            if epoch == 0:
                with torch.no_grad():
                    torch._foreach_copy_(shadow, source)
                    torch._foreach_copy_(shadow_buffers, source_buffers)

            torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - now)
            completed = epoch + 1
            if interrupted or completed >= planned:
                break

        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        del graph, optimizer, model, source, source_buffers
        ema.eval()
        feature.eval()
        return ema, feature, elapsed / max(1, completed), completed

    @torch.no_grad()
    def _inference_forward(self, x):
        wav = x.float().mul(1.0 / 32768.0)
        total = None
        for model, feature in zip(self.models, self.features):
            views = feature.resample(wav.expand(5, -1), self.test_speed, self.test_shift)
            z = feature(views)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(z)
            score = (logits.float() * self.test_weights).sum(dim=0)
            if total is None:
                total = score
            else:
                total = total + score
        return total.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        device = self.device
        self.test_speed = torch.tensor(
            [1.0, 1.0, 1.0, 0.966, 1.034], device=device
        ).view(-1, 1)
        self.test_shift = torch.tensor(
            [0.0, -320.0, 320.0, 0.0, 0.0], device=device
        ).view(-1, 1)
        self.test_weights = torch.tensor(
            [0.36, 0.16, 0.16, 0.16, 0.16], device=device
        ).view(-1, 1)
        self.inference_input = torch.zeros((1, 16000), dtype=torch.int16, device=device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._inference_forward(self.inference_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.inference_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.inference_graph, stream=stream):
            self.inference_output = self._inference_forward(self.inference_input)
        self.inference_graph.replay()
        torch.cuda.synchronize()

    def fit(self, X_train, y_train, seed):
        begin = time.monotonic()
        deadline = begin + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.device = torch.device("cuda")
        self.models = []
        self.features = []
        self.inference_graph = None

        x = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.int16),
            device=self.device,
            dtype=torch.int16,
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        )
        targets = F.one_hot(y, num_classes=35).float()
        targets.mul_(0.975).add_(0.025 / 35.0)

        epoch_cost = None
        for variant, target_epochs in enumerate((165, 145, 135)):
            remaining = deadline - time.monotonic()
            if variant > 0:
                factor = 1.28 if variant == 1 else 1.05
                if remaining < 82.0 * epoch_cost * factor + 15.0:
                    break
                target_epochs = min(
                    target_epochs,
                    max(1, int((remaining - 12.0) / (epoch_cost * factor))),
                )

            model, feature, measured_cost, completed = self._train_model(
                x, targets, variant, deadline, target_epochs
            )
            self.models.append(model)
            self.features.append(feature)
            if variant == 0:
                epoch_cost = measured_cost
            elif variant == 1:
                epoch_cost = 0.5 * (epoch_cost + measured_cost / 1.18)
            if completed < target_epochs:
                break

        del x, y, targets
        torch.cuda.empty_cache()
        self._prepare_inference()
        return self

    @torch.no_grad()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        result = torch.empty(n, dtype=torch.long, device=self.device)
        for start in range(0, n, 512):
            chunk = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 512], dtype=np.int16),
                dtype=torch.int16,
                device=self.device,
            )
            for j in range(len(chunk)):
                self.inference_input[0].copy_(chunk[j])
                self.inference_graph.replay()
                result[start + j].copy_(self.inference_output)
        return result.cpu().numpy()
