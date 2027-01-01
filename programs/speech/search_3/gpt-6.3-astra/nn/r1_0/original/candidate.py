import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s))).sigmoid()
        return x * s[:, :, None, None]


class Residual(nn.Module):
    def __init__(self, a, b, stride=(1, 1), se=True, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(a, b, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(b)
        self.se = SE(b) if se else nn.Identity()
        self.drop = drop
        if a != b or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(a, b, 1, stride, bias=False),
                nn.BatchNorm2d(b)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        shortcut = self.skip(x)
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (out.shape[0], 1, 1, 1),
                dtype=out.dtype, device=out.device
            ).bernoulli_(keep)
            out = out * mask / keep
        return F.silu(out + shortcut)


class SpeechNet(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        if variant == 0:
            widths = (32, 64, 128, 192)
            depths = (2, 3, 4, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
        elif variant == 1:
            widths = (32, 64, 112, 192)
            depths = (2, 3, 3, 3)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
        else:
            widths = (32, 64, 128, 224)
            depths = (2, 2, 4, 3)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))

        self.stem = nn.Sequential(
            nn.Conv2d(2, widths[0], 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU()
        )

        layers = []
        a = widths[0]
        index = 0
        total = sum(depths)
        for stage, (b, depth, stride) in enumerate(zip(widths, depths, strides)):
            for j in range(depth):
                layers.append(Residual(
                    a, b,
                    stride if j == 0 else (1, 1),
                    se=(stage >= 1 or j == depth - 1),
                    drop=0.055 * index / (total - 1)
                ))
                a = b
                index += 1

        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(a, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )
        self.attention = nn.Conv2d(256, 1, 1)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, classes)
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, Residual):
                nn.init.constant_(module.bn2.weight, 0.7)

        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)

    def forward(self, x):
        x = self.head(self.body(self.stem(x)))
        attention = self.attention(x).flatten(2).float().softmax(-1)
        values = x.flatten(2).float()
        avg = values.mean(-1)
        weighted = (values * attention).sum(-1)
        return self.classifier(torch.cat((avg, weighted), dim=1))


class Frontend:
    def __init__(self, device, variant):
        self.device = device
        self.variant = variant
        self.bins = (64, 80, 72)[variant]
        self.window_size = (400, 480, 320)[variant]
        self.preemphasis = (0.97, 0.94, 0.98)[variant]
        self.window = torch.hann_window(self.window_size, device=device)
        self.positions = torch.arange(16000, device=device, dtype=torch.float32)
        self.time_index = torch.arange(100, device=device)
        self.freq_index = torch.arange(self.bins, device=device)
        self.freq_axis = torch.linspace(-1, 1, self.bins, device=device)

        low = (30.0, 45.0, 20.0)[variant]
        high = (7800.0, 7900.0, 7600.0)[variant]
        mel = torch.linspace(
            math.log1p(low / 700.0),
            math.log1p(high / 700.0),
            self.bins + 2,
            device=device
        )
        edges = torch.expm1(mel) * 700.0
        hz = torch.arange(257, device=device) * (16000.0 / 512)
        left = (hz[None, :] - edges[:-2, None]) / (
            edges[1:-1, None] - edges[:-2, None]
        )
        right = (edges[2:, None] - hz[None, :]) / (
            edges[2:, None] - edges[1:-1, None]
        )
        filters = torch.minimum(left, right).clamp_min_(0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.filters = filters.t().contiguous()

    def resample(self, x, speed, shift):
        pos = (self.positions[None, :] - 7999.5) * speed + 7999.5 + shift
        lower = pos.floor()
        frac = pos - lower
        lower = lower.long()
        upper = lower + 1
        a = x.gather(1, lower.clamp(0, 15999))
        b = x.gather(1, upper.clamp(0, 15999))
        out = torch.lerp(a, b, frac)
        return out.masked_fill_((pos < 0) | (pos > 15999), 0)

    def augment_audio(self, x, noise_bank, strength):
        n = x.shape[0]
        d = self.device
        speed = 1.0 + (torch.rand(n, 1, device=d) * 2 - 1) * (
            0.055 + 0.095 * strength
        )
        speed = torch.where(
            torch.rand(n, 1, device=d) < 0.18,
            torch.ones_like(speed), speed
        )
        shift = (torch.rand(n, 1, device=d) * 2 - 1) * (
            550 + 1250 * strength
        )
        x = self.resample(x, speed, shift)

        delays = torch.randint(180, 1450, (n, 1), device=d)
        indices = self.positions.long()[None, :] - delays
        echo = x.gather(1, indices.clamp_min(0))
        echo.masked_fill_(indices < 0, 0)
        echo_gain = (torch.rand(n, 1, device=d) * 0.34 - 0.12)
        echo_gain *= (torch.rand(n, 1, device=d) < 0.32 * strength)
        x = x + echo_gain * echo

        rms = x.square().mean(1, keepdim=True).add_(1e-10).sqrt_()
        x = x / rms.clamp_min(1e-4)

        noise_idx = torch.randint(0, len(noise_bank), (n,), device=d)
        noise = noise_bank[noise_idx]
        offset = torch.randint(0, 4000, (n, 1), device=d)
        p = (self.positions.long()[None, :] + offset) % 4000
        p = torch.minimum(p, 3999 - p)
        noise = noise.gather(1, p)
        snr = 17.0 + 23.0 * torch.rand(n, 1, device=d)
        noise_gain = torch.exp(-0.11512925465 * snr)
        noise_gain *= (torch.rand(n, 1, device=d) < 0.52 * strength)
        x = x + noise * noise_gain

        white_snr = 28.0 + 34.0 * torch.rand(n, 1, device=d)
        white_gain = torch.exp(-0.11512925465 * white_snr)
        white_gain *= (torch.rand(n, 1, device=d) < 0.68 * strength)
        x = x + torch.randn_like(x) * white_gain
        return x

    def extract(self, x, augment=False, strength=1.0):
        n = x.shape[0]
        d = self.device
        x = x - x.mean(1, keepdim=True)
        x = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-9)
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]), dim=1
        )

        pad = (self.window_size - 160) // 2
        frames = F.pad(x, (pad, pad)).unfold(1, self.window_size, 160)
        fft = torch.fft.rfft(frames * self.window, n=512)
        power = fft.real.square() + fft.imag.square()
        mel = torch.matmul(power, self.filters).transpose(1, 2)
        peak = mel.amax((1, 2), keepdim=True).clamp_min_(1e-8)
        logmel = torch.log(mel / peak + 1e-7)

        if augment:
            tilt = torch.randn(n, 1, 1, device=d) * (0.65 * strength)
            curve = torch.randn(n, 1, 1, device=d) * (0.45 * strength)
            axis = self.freq_axis[None, :, None]
            logmel = logmel + tilt * axis + curve * axis.square()

            equalizer = torch.randn(n, 1, 7, device=d)
            equalizer = F.interpolate(
                equalizer, size=self.bins, mode="linear", align_corners=True
            ).transpose(1, 2)
            logmel = logmel + equalizer * (0.32 * strength)

        mean = logmel.mean((1, 2), keepdim=True)
        centered = logmel - mean
        global_norm = centered * torch.rsqrt(
            centered.square().mean((1, 2), keepdim=True) + 0.1
        )

        local = logmel - logmel.mean(2, keepdim=True)
        local_norm = local * torch.rsqrt(
            local.square().mean(2, keepdim=True) + 0.45
        )

        z = torch.stack((global_norm, local_norm), dim=1)

        if augment:
            max_t = int(5 + 8 * strength)
            max_f = int(self.bins * (0.045 + 0.095 * strength))
            tw = torch.randint(0, max_t + 1, (n, 2, 1), device=d)
            ts = (torch.rand(n, 2, 1, device=d) * (101 - tw)).long()
            tm = self.time_index[None, None, :] - ts
            tm = ((tm >= 0) & (tm < tw)).any(1)

            fw = torch.randint(0, max_f + 1, (n, 2, 1), device=d)
            fs = (
                torch.rand(n, 2, 1, device=d) * (self.bins + 1 - fw)
            ).long()
            fm = self.freq_index[None, None, :] - fs
            fm = ((fm >= 0) & (fm < fw)).any(1)

            mask = fm[:, :, None] | tm[:, None, :]
            z = z.masked_fill(mask[:, None, :, :], 0.0)

        return z.contiguous(memory_format=torch.channels_last)

    def inference_features(self, x):
        x = x.expand(5, -1)
        speeds = self.test_speeds
        shifts = self.test_shifts
        return self.extract(self.resample(x, speeds, shifts))

    def prepare_inference(self):
        self.test_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.965, 1.035],
            device=self.device, dtype=torch.float32
        )[:, None]
        self.test_shifts = torch.tensor(
            [0.0, -480.0, 480.0, 0.0, 0.0],
            device=self.device, dtype=torch.float32
        )[:, None]


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.graph = None

    @torch.no_grad()
    def _noise_bank(self, x):
        pieces = []
        for batch in x[:32768].split(1024):
            wave = batch.float() / 32768.0
            parts = wave.reshape(-1, 8, 2000)
            parts = parts - parts.mean(2, keepdim=True)
            energy = parts.square().mean(2)
            valid = energy > 2.5e-9
            energy = energy.masked_fill(~valid, float("inf"))
            minimum, index = energy.min(1)
            chosen = parts[
                torch.arange(len(parts), device=x.device), index
            ]
            full_energy = wave.square().mean(1)
            keep = (
                torch.isfinite(minimum)
                & (minimum < full_energy * 0.035)
                & (minimum < 0.0006)
            )
            chosen = chosen[keep]
            chosen = chosen * torch.rsqrt(
                chosen.square().mean(1, keepdim=True) + 1e-10
            )
            pieces.append(chosen)
        bank = torch.cat(pieces, dim=0)
        if len(bank) < 32:
            bank = torch.randn(256, 2000, device=x.device)
        return bank.contiguous()

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def _new_model(self, variant):
        model = SpeechNet(self.classes, variant).to(self.device)
        if self.cuda:
            model = model.to(memory_format=torch.channels_last)
        return model

    def _train_one(self, x, y, noise_bank, variant, deadline):
        d = self.device
        frontend = Frontend(d, variant)
        model = self._new_model(variant)
        ema = self._new_model(variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_params = []
        other_params = []
        for p in model.parameters():
            if p.ndim > 1:
                decay_params.append(p)
            else:
                other_params.append(p)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.035},
                {"params": other_params, "weight_decay": 0.0}
            ],
            lr=0.001,
            betas=(0.9, 0.995),
            eps=1e-8,
            fused=self.cuda
        )

        params = list(model.parameters())
        ema_params = list(ema.parameters())
        buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        ema_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]

        batch_size = 384 if self.cuda else 64
        batches = (len(x) + batch_size - 1) // batch_size
        max_epochs = (145, 135, 125)[variant]
        peak_lr = (0.0032, 0.0028, 0.0030)[variant]
        target_epochs = max_epochs
        estimated_epoch = None
        epoch = 0
        steps = 0
        progress = 0.0
        last_time = time.monotonic()
        stop = False
        loss_check = torch.zeros((), device=d)

        while epoch < target_epochs and not stop:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 2.0:
                break

            if estimated_epoch is not None:
                available_epochs = max(
                    1, int((remaining - 2.0) / (estimated_epoch * 1.025))
                )
                target_epochs = min(max_epochs, epoch + available_epochs)
                progress = max(progress, epoch / max(target_epochs, 1))

            warmup_epochs = min(6, max(1, target_epochs // 10))
            if epoch < warmup_epochs:
                epoch_lr = peak_lr * (
                    0.12 + 0.88 * (epoch + 1) / warmup_epochs
                )
            else:
                phase = max(
                    0.0,
                    (progress - warmup_epochs / max(target_epochs, 1))
                    / max(0.01, 1 - warmup_epochs / max(target_epochs, 1))
                )
                phase = min(1.0, phase)
                epoch_lr = peak_lr * (
                    0.012 + 0.988 * (1 + math.cos(math.pi * phase)) / 2
                )

            for group in optimizer.param_groups:
                group["lr"] = epoch_lr

            strength = 1.0 - 0.66 * min(
                1.0, max(0.0, (progress - 0.75) / 0.24)
            )
            mix_probability = (0.58 if variant != 1 else 0.48) * min(
                1.0, max(0.0, (0.93 - progress) / 0.20)
            )
            smoothing = 0.035 - 0.018 * progress

            order = torch.randperm(len(x), device=d)
            extra = batches * batch_size - len(x)
            if extra:
                order = torch.cat((order, order[:extra]))

            model.train()
            for j, idx in enumerate(order.split(batch_size)):
                audio = x.index_select(0, idx).float().mul_(1.0 / 32768.0)
                target = y.index_select(0, idx)

                with torch.no_grad():
                    audio = frontend.augment_audio(
                        audio, noise_bank, strength
                    )
                    z = frontend.extract(
                        audio, augment=True, strength=strength
                    )
                    labels = F.one_hot(target, self.classes).float()
                    if mix_probability > 0:
                        permutation = torch.randperm(len(idx), device=d)
                        amount = torch.rand(len(idx), device=d)
                        amount = 0.5 * amount.pow(3.0)
                        amount *= (
                            torch.rand(len(idx), device=d) < mix_probability
                        )
                        z = torch.lerp(
                            z, z.index_select(0, permutation),
                            amount[:, None, None, None]
                        )
                        labels = torch.lerp(
                            labels, labels.index_select(0, permutation),
                            amount[:, None]
                        )
                    labels.mul_(1.0 - smoothing).add_(
                        smoothing / self.classes
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=d.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda
                ):
                    logits = model(z)
                    loss = F.cross_entropy(logits.float(), labels)

                loss.backward()
                optimizer.step()
                steps += 1
                loss_check = loss.detach()

                if steps % 4 == 0:
                    with torch.no_grad():
                        rate = max(
                            0.012,
                            min(1.0, 8.0 / (steps / 4.0 + 8.0))
                        )
                        torch._foreach_lerp_(ema_params, params, rate)
                        torch._foreach_lerp_(
                            ema_buffers, buffers, max(rate, 0.08)
                        )

                if j % 32 == 31:
                    self._sync()
                    if time.monotonic() >= deadline - 1.5:
                        stop = True
                        break

            self._sync()
            now = time.monotonic()
            elapsed = now - last_time
            last_time = now
            if not torch.isfinite(loss_check).item():
                raise FloatingPointError("Non-finite training loss")

            epoch += 1
            if not stop:
                if estimated_epoch is None:
                    estimated_epoch = elapsed
                elif epoch == 2:
                    estimated_epoch = 0.15 * estimated_epoch + 0.85 * elapsed
                else:
                    estimated_epoch = 0.75 * estimated_epoch + 0.25 * elapsed

                progress = min(
                    1.0,
                    progress + (1.0 - progress) /
                    max(1, target_epochs - epoch + 1)
                )

        if steps < 16:
            ema.load_state_dict(model.state_dict())
        ema.eval()
        frontend.prepare_inference()
        return ema, frontend, epoch, estimated_epoch

    @torch.no_grad()
    def _infer_one(self, pcm):
        audio = pcm.float() * (1.0 / 32768.0)
        total = None
        for model, frontend in zip(self.models, self.frontends):
            z = frontend.inference_features(audio)
            logits = model(z).float()
            score = (logits * self.view_weights).sum(0)
            total = score if total is None else total + score
        return total.argmax(dim=0)

    @torch.no_grad()
    def _prepare_prediction(self):
        self.view_weights = torch.tensor(
            [0.44, 0.15, 0.15, 0.13, 0.13],
            dtype=torch.float32, device=self.device
        )[:, None]
        self.input_buffer = torch.zeros(
            (1, 16000), dtype=torch.int16, device=self.device
        )
        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._infer_one(self.input_buffer)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output_buffer = self._infer_one(self.input_buffer)
            torch.cuda.synchronize()
        else:
            self.graph = None

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.models = []
        self.frontends = []
        self.graph = None

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(
            np.asarray(X_train), dtype=torch.int16, device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train), dtype=torch.long, device=self.device
        ).reshape(-1)
        self.classes = int(y.max().item()) + 1
        noise_bank = self._noise_bank(x)
        self._sync()

        final_deadline = start + 4140.0
        first_deadline = start + 2070.0
        for variant in range(3):
            now = time.monotonic()
            remaining = final_deadline - now
            if variant == 0:
                deadline = first_deadline
            elif variant == 1:
                if remaining < 90.0:
                    break
                deadline = final_deadline
            else:
                if remaining < max(300.0, 65.0 * epoch_cost):
                    break
                deadline = final_deadline

            model, frontend, epochs, epoch_cost = self._train_one(
                x, y, noise_bank, variant, deadline
            )
            if variant == 0 or epochs >= 30:
                self.models.append(model)
                self.frontends.append(frontend)
            if epoch_cost is None:
                break

        del x, y, noise_bank
        if self.cuda:
            torch.cuda.empty_cache()
        self._prepare_prediction()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        result = torch.empty(
            len(X), dtype=torch.long, device=self.device
        )
        for start in range(0, len(X), 512):
            batch = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 512]),
                dtype=torch.int16, device=self.device
            )
            for j in range(len(batch)):
                if self.graph is not None:
                    self.input_buffer.copy_(batch[j:j + 1])
                    self.graph.replay()
                    result[start + j].copy_(self.output_buffer)
                else:
                    result[start + j].copy_(
                        self._infer_one(batch[j:j + 1])
                    )
        return result.cpu().numpy()
