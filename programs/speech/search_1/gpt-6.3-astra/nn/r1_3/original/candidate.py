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
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.fc2(F.silu(self.fc1(s)))
        return x * torch.sigmoid(s)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcite(cout)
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
        y = self.bn2(self.conv2(y))
        y = self.se(y)
        if self.training and self.drop > 0:
            keep = torch.rand(
                (y.shape[0], 1, 1, 1), device=y.device
            ) >= self.drop
            y = y * keep.to(y.dtype) / (1.0 - self.drop)
        return F.silu(y + self.shortcut(x))


class SpeechNet(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant == 0:
            widths = (32, 64, 128, 192)
            depths = (2, 2, 3, 2)
        elif variant == 1:
            widths = (32, 64, 112, 192)
            depths = (2, 3, 3, 2)
        else:
            widths = (32, 64, 128, 224)
            depths = (2, 2, 3, 2)

        self.stem = nn.Sequential(
            nn.Conv2d(
                1, widths[0], 5, stride=(2, 1), padding=2, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        blocks = []
        cin = widths[0]
        index = 0
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = (2, 2) if stage > 0 and j == 0 else (1, 1)
                blocks.append(
                    ResidualBlock(
                        cin, cout, stride, 0.075 * index / (total - 1)
                    )
                )
                cin = cout
                index += 1

        self.blocks = nn.Sequential(*blocks)
        self.proj = nn.Sequential(
            nn.Conv2d(cin, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(768),
            nn.Dropout(0.22),
            nn.Linear(768, 35),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.7)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.proj(x).float()

        mean = x.mean((2, 3))
        std = (
            x.square().mean((2, 3)) - mean.square()
        ).clamp_min(1e-5).sqrt()
        peak = x.mean(2).amax(2)
        return self.head(torch.cat((mean, std, peak), dim=1))


class AudioFeatures(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.n_fft = 512

        if variant == 0:
            self.hop = 160
            self.window_size = 400
            self.n_mels = 64
            self.preemphasis = 0.97
            self.centering = 0.85
            low = 30.0
            high = 7850.0
        elif variant == 1:
            self.hop = 128
            self.window_size = 384
            self.n_mels = 72
            self.preemphasis = 0.92
            self.centering = 1.0
            low = 40.0
            high = 7900.0
        else:
            self.hop = 160
            self.window_size = 480
            self.n_mels = 80
            self.preemphasis = 0.97
            self.centering = 0.65
            low = 20.0
            high = 7950.0

        self.frames = 16000 // self.hop + 1

        window = torch.hann_window(self.window_size)
        self.register_buffer("window", window)

        edges = 700.0 * (
            torch.linspace(
                math.log1p(low / 700.0),
                math.log1p(high / 700.0),
                self.n_mels + 2,
            ).exp() - 1.0
        )
        hz = torch.arange(257).float() * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:])
        filters = filters.clamp_min(0.0)
        filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("filters", filters.contiguous())

        self.register_buffer(
            "samples", torch.arange(16000, dtype=torch.float32)[None]
        )
        self.register_buffer(
            "freq_axis", torch.arange(self.n_mels, dtype=torch.float32)[None]
        )
        self.register_buffer(
            "time_axis", torch.arange(self.frames, dtype=torch.float32)[None]
        )
        self.register_buffer(
            "freq_position",
            torch.linspace(-1.0, 1.0, self.n_mels)[None, :, None],
        )

    def resample(self, x, speed, shift):
        p = (self.samples - 7999.5) * speed + 7999.5 - shift
        valid = (p >= 0.0) & (p <= 15999.0)
        p = p.clamp(0.0, 15999.0)
        left = p.long()
        right = (left + 1).clamp_max(15999)
        frac = p - left
        a = torch.gather(x, 1, left)
        b = torch.gather(x, 1, right)
        return (a + (b - a) * frac) * valid

    def normalize_wave(self, x):
        x = x - x.mean(1, keepdim=True)
        rms = x.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()
        return x / rms.clamp_min(0.0003)

    def augment_wave(self, x):
        n = x.shape[0]
        device = x.device

        speed = 1.0 + (
            torch.rand(n, 1, device=device) - 0.5
        ) * (0.26 if self.variant != 1 else 0.30)
        speed = torch.where(
            torch.rand(n, 1, device=device) < 0.18,
            torch.ones_like(speed),
            speed,
        )
        shift = (torch.rand(n, 1, device=device) - 0.5) * 3200.0
        x = self.resample(x, speed, shift)
        x = self.normalize_wave(x)

        other = x.roll(1, dims=0)
        interference = torch.exp(
            -2.1 - torch.rand(n, 1, device=device) * 2.1
        )
        interference = interference * (
            torch.rand(n, 1, device=device) < 0.22
        )
        x = x + other * interference

        noise = torch.randn_like(x)
        noise_level = torch.exp(
            -2.35 - torch.rand(n, 1, device=device) * 4.2
        )
        noise_level = noise_level * (
            torch.rand(n, 1, device=device) < 0.65
        )
        x = x + noise * noise_level

        echo_delay = torch.randint(
            150, 1500, (n, 1), device=device
        )
        echo_idx = self.samples.long() - echo_delay
        echo = x.gather(1, echo_idx.clamp_min(0)) * (echo_idx >= 0)
        echo_gain = torch.rand(n, 1, device=device) * 0.30
        echo_gain = echo_gain * (
            torch.rand(n, 1, device=device) < 0.18
        )
        return x + echo * echo_gain

    def spectrogram(self, x):
        x = torch.cat(
            (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
            dim=1,
        )
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.window_size,
            window=self.window,
            center=True,
            pad_mode="constant",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power = stft.real.square() + stft.imag.square()
        mel = torch.matmul(self.filters, power)
        z = torch.log(mel.clamp_min(1e-7))

        floor = z.amax((1, 2), keepdim=True) - 18.0
        z = torch.maximum(z, floor)

        global_mean = z.mean((1, 2), keepdim=True)
        freq_mean = z.mean(2, keepdim=True)
        z = z - (
            self.centering * freq_mean
            + (1.0 - self.centering) * global_mean
        )
        scale = z.square().mean((1, 2), keepdim=True).clamp_min(0.01)
        return z * torch.rsqrt(scale)

    def mask(self, axis, length, width, n, count):
        device = axis.device
        w = torch.randint(
            0, width + 1, (n, count, 1), device=device
        )
        start = torch.floor(
            torch.rand(n, count, 1, device=device) * (length - w + 1)
        )
        relative = axis[:, None, :] - start
        return ((relative >= 0) & (relative < w)).any(1)

    def augment_spectrogram(self, z):
        n = z.shape[0]
        device = z.device

        tilt = (
            torch.rand(n, 1, 1, device=device) - 0.5
        ) * 0.32
        z = z + tilt * self.freq_position

        if self.variant != 0:
            stretch = 1.0 + (
                torch.rand(n, 1, device=device) - 0.5
            ) * 0.14
            center = (self.frames - 1) * 0.5
            positions = (
                (self.time_axis - center) * stretch + center
            ).clamp(0, self.frames - 1)
            left = positions.long()
            right = (left + 1).clamp_max(self.frames - 1)
            alpha = (positions - left)[:, None]
            left = left[:, None].expand(-1, self.n_mels, -1)
            right = right[:, None].expand(-1, self.n_mels, -1)
            z = torch.lerp(
                z.gather(2, left), z.gather(2, right), alpha
            )

        tmask = self.mask(
            self.time_axis,
            self.frames,
            int(self.frames * 0.13),
            n,
            2,
        )
        fmask = self.mask(
            self.freq_axis,
            self.n_mels,
            int(self.n_mels * 0.12),
            n,
            2,
        )
        mask = tmask[:, None, :] | fmask[:, :, None]
        z = z.masked_fill(mask, 0.0)
        return z

    def forward(self, x, augment=False):
        if augment:
            x = self.augment_wave(x)
        else:
            x = self.normalize_wave(x)

        z = self.spectrogram(x)

        if augment:
            z = self.augment_spectrogram(z)

        return z[:, None].contiguous(memory_format=torch.channels_last)


class TrainingState:
    def __init__(self, model, features, x, y, batch_size, device):
        self.model = model
        self.features = features
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.device = device
        self.cuda = device.type == "cuda"

        self.idx = torch.zeros(
            batch_size, device=device, dtype=torch.long
        )
        self.lr = torch.tensor(0.00012, device=device)
        self.mix_strength = torch.tensor(1.0, device=device)
        self.ema_decay = 0.992
        self.params = list(model.parameters())

        decay = []
        no_decay = []
        for p in self.params:
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.lr if self.cuda else 0.00012,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.cuda,
            capturable=self.cuda,
        )

        self.tracked = [
            p.detach() for p in model.parameters()
        ] + [
            b.detach() for b in model.buffers()
            if b.is_floating_point()
        ]
        self.ema = [v.clone() for v in self.tracked]
        self.graph = None
        self.loss = None

    def step(self):
        self.optimizer.zero_grad(set_to_none=True)

        x = self.x.index_select(0, self.idx).float() * (1.0 / 32768.0)
        y = self.y.index_select(0, self.idx)
        z = self.features(x, augment=True)

        n = self.batch_size
        mix = torch.rand(n, 1, 1, 1, device=self.device)
        mix = 0.45 * mix.square()
        mix = mix * (
            torch.rand(n, 1, 1, 1, device=self.device) < 0.32
        )
        mix = mix * self.mix_strength

        z = torch.lerp(z, z.roll(1, dims=0), mix)
        target = F.one_hot(y, num_classes=35).float()
        target = torch.lerp(
            target, target.roll(1, dims=0), mix.view(n, 1)
        )
        target = target * 0.975 + 0.025 / 35.0

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            logits = self.model(z)

        loss = -(target * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.params, 5.0, foreach=True
        )
        self.optimizer.step()

        with torch.no_grad():
            torch._foreach_lerp_(
                self.ema, self.tracked, 1.0 - self.ema_decay
            )
        self.loss = loss.detach()

    def prepare(self):
        if not self.cuda:
            return

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                self.idx.copy_(
                    torch.randint(
                        len(self.x),
                        (self.batch_size,),
                        device=self.device,
                    )
                )
                self.step()
            with torch.no_grad():
                torch._foreach_copy_(self.ema, self.tracked)

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.step()
        torch.cuda.synchronize()

    def run(self, idx):
        self.idx.copy_(idx)
        if self.graph is None:
            self.step()
        else:
            self.graph.replay()

    def set_schedule(self, lr, strength):
        if self.cuda:
            self.lr.fill_(lr)
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
        self.mix_strength.fill_(strength)

    def finish(self):
        if self.cuda:
            torch.cuda.synchronize()
        with torch.no_grad():
            torch._foreach_copy_(self.tracked, self.ema)
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        self.graph = None


class Classifier:
    def __init__(self):
        self.models = []
        self.feature_modules = []
        self.inference_graph = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _train_one(self, x, y, variant, deadline, max_epochs):
        device = self.device
        cuda = device.type == "cuda"
        batch_size = 256 if cuda else 64
        model = SpeechNet(variant).to(
            device=device, memory_format=torch.channels_last
        )
        features = AudioFeatures(variant).to(device)
        model.train()

        state = TrainingState(
            model, features, x, y, batch_size, device
        )
        state.prepare()

        steps_per_epoch = len(x) // batch_size
        maximum_steps = max_epochs * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch
        peak_lr = (0.0035, 0.0032, 0.0033)[variant]
        if not cuda:
            peak_lr *= 0.5

        start = time.perf_counter()
        span = max(deadline - start, 1.0)
        step = 0
        progress = 0.0
        done = False
        last_check = start
        seconds_per_step = 0.0

        for epoch in range(max_epochs):
            order = torch.randperm(len(x), device=device)
            order = order[:steps_per_epoch * batch_size]
            order = order.view(steps_per_epoch, batch_size)

            for j in range(0, steps_per_epoch, 32):
                now = time.perf_counter()
                elapsed = now - start
                time_progress = elapsed / span
                progress = max(
                    progress,
                    step / maximum_steps,
                    time_progress,
                )

                if progress >= 1.0:
                    done = True
                    break

                warm = min(
                    1.0,
                    (step + 32) / warmup_steps,
                )
                warm_fraction = min(
                    0.08,
                    warmup_steps / maximum_steps,
                )
                phase = min(
                    1.0,
                    max(
                        0.0,
                        (progress - warm_fraction)
                        / (1.0 - warm_fraction),
                    ),
                )
                cosine = 0.5 * (1.0 + math.cos(math.pi * phase))
                lr = peak_lr * (0.025 + 0.975 * cosine)
                lr *= 0.08 + 0.92 * warm

                strength = min(
                    1.0, max(0.0, (0.94 - progress) / 0.18)
                )
                state.set_schedule(lr, strength)

                count = min(32, steps_per_epoch - j)
                if seconds_per_step > 0:
                    remaining_steps = int(
                        (deadline - now) / seconds_per_step
                    )
                    if remaining_steps < 1:
                        done = True
                        break
                    count = min(count, remaining_steps)

                for k in range(count):
                    state.run(order[j + k])

                step += count
                self._sync()
                current = time.perf_counter()
                observed = (current - last_check) / count
                if seconds_per_step == 0.0:
                    seconds_per_step = observed
                else:
                    seconds_per_step = (
                        0.8 * seconds_per_step + 0.2 * observed
                    )
                last_check = current

                if not math.isfinite(float(state.loss)):
                    raise FloatingPointError("Nonfinite training loss")

                if current >= deadline:
                    done = True
                    break

            if done:
                break

        state.finish()
        self.models.append(model)
        self.feature_modules.append(features)
        del state
        self._sync()
        if cuda:
            torch.cuda.empty_cache()
        return step, time.perf_counter() - start

    def fit(self, X_train, y_train, seed):
        started = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self.feature_modules = []
        self.inference_graph = None

        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.cuda.set_per_process_memory_fraction(0.895)

        x = torch.as_tensor(
            np.asarray(X_train, dtype=np.int16),
            dtype=torch.int16,
            device=self.device,
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )

        final_deadline = started + 4130.0
        first_start = time.perf_counter()
        first_deadline = first_start + (
            final_deadline - first_start
        ) * (0.42 if cuda else 1.0)

        steps, duration = self._train_one(
            x, y, 0, first_deadline, 155
        )

        if cuda:
            steps_per_epoch = len(x) // 256
            epoch_time = duration * steps_per_epoch / max(steps, 1)
            now = time.perf_counter()
            remaining = final_deadline - now

            if remaining > max(120.0, 30.0 * epoch_time):
                use_third = remaining > 150.0 * epoch_time
                fraction = 0.53 if use_third else 1.0
                second_deadline = now + fraction * remaining
                steps2, duration2 = self._train_one(
                    x, y, 1, second_deadline, 145
                )

                now = time.perf_counter()
                remaining = final_deadline - now
                epoch_time2 = (
                    duration2 * steps_per_epoch / max(steps2, 1)
                )
                if remaining > max(
                    110.0, 35.0 * min(epoch_time, epoch_time2)
                ):
                    self._train_one(
                        x, y, 2, final_deadline, 145
                    )

        del x, y
        self._sync()
        if cuda:
            torch.cuda.empty_cache()

        for model in self.models:
            model.eval()

        self._prepare_inference()
        return self

    def _infer_one(self, pcm):
        wave = pcm.float() * (1.0 / 32768.0)
        wave = wave.expand(self.tta_speed.shape[0], -1)
        wave = self.feature_modules[0].resample(
            wave, self.tta_speed, self.tta_shift
        )

        result = None
        for model, features in zip(
            self.models, self.feature_modules
        ):
            z = features(wave, augment=False)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                logits = model(z)
            logits = logits.float()
            scores = (logits * self.tta_weight).sum(dim=0)
            if result is None:
                result = scores
            else:
                result = result + scores

        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        device = self.device
        self.tta_speed = torch.tensor(
            [1.0, 1.0, 1.0, 0.965, 1.035],
            device=device,
            dtype=torch.float32,
        )[:, None]
        self.tta_shift = torch.tensor(
            [0.0, -480.0, 480.0, 0.0, 0.0],
            device=device,
            dtype=torch.float32,
        )[:, None]
        self.tta_weight = torch.tensor(
            [0.44, 0.14, 0.14, 0.14, 0.14],
            device=device,
            dtype=torch.float32,
        )[:, None]

        self.inference_input = torch.zeros(
            (1, 16000), dtype=torch.int16, device=device
        )

        if device.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._infer_one(self.inference_input)

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.inference_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.inference_graph, stream=stream
            ):
                self.inference_output = self._infer_one(
                    self.inference_input
                )
            torch.cuda.synchronize()

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X, dtype=np.int16)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        output = torch.empty(
            n, dtype=torch.long, device=self.device
        )

        for start in range(0, n, 512):
            chunk = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 512]),
                dtype=torch.int16,
                device=self.device,
            )
            for j in range(len(chunk)):
                self.inference_input.copy_(chunk[j:j + 1])
                if self.inference_graph is not None:
                    self.inference_graph.replay()
                    output[start + j].copy_(self.inference_output)
                else:
                    output[start + j].copy_(
                        self._infer_one(self.inference_input)
                    )

        return output.cpu().numpy()
