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
    def __init__(self, cin, cout, stride, se, drop):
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
                nn.BatchNorm2d(cout)
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.bn2(self.conv2(z))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = (
                torch.rand(
                    (z.shape[0], 1, 1, 1),
                    device=z.device
                ) < keep
            )
            z = z * mask.to(z.dtype) / keep
        return F.silu(residual + z)


class SpeechNet(nn.Module):
    def __init__(self, variant, classes=35):
        super().__init__()
        if variant == 0:
            channels = (32, 64, 128, 192)
            depths = (2, 2, 3, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 2))
            initial_stride = (2, 1)
            frequency = 4
        else:
            channels = (32, 64, 128, 224)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))
            initial_stride = (2, 2)
            frequency = 5

        self.stem = nn.Sequential(
            nn.Conv2d(
                1, channels[0], 5,
                stride=initial_stride, padding=2, bias=False
            ),
            nn.BatchNorm2d(channels[0]),
            nn.SiLU()
        )

        blocks = []
        current = channels[0]
        total = sum(depths)
        index = 0
        for stage, (width, depth, stride) in enumerate(
            zip(channels, depths, strides)
        ):
            for j in range(depth):
                blocks.append(
                    ResidualBlock(
                        current,
                        width,
                        stride if j == 0 else (1, 1),
                        stage >= 1,
                        0.075 * index / max(1, total - 1)
                    )
                )
                current = width
                index += 1

        self.blocks = nn.Sequential(*blocks)
        self.collapse = nn.Sequential(
            nn.Conv2d(
                current, 256, (frequency, 1), bias=False
            ),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(0.22),
            nn.Linear(512, classes)
        )

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0.5)
            if isinstance(m, SqueezeExcite):
                nn.init.zeros_(m.expand.weight)
                nn.init.constant_(m.expand.bias, 1.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.collapse(x).squeeze(2)
        x = self.temporal(x)
        x = x.float()
        mean = x.mean(dim=-1)
        std = (
            (x - mean.unsqueeze(-1)).square().mean(dim=-1) + 1e-5
        ).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class AudioFrontend:
    def __init__(self, device, variant):
        self.device = device
        self.variant = variant
        if variant == 0:
            self.bins = 64
            self.hop = 160
            self.window_size = 400
            self.low = 30.0
            self.high = 7800.0
            self.preemphasis = 0.97
            self.mean_fraction = 0.65
        else:
            self.bins = 80
            self.hop = 125
            self.window_size = 480
            self.low = 40.0
            self.high = 7950.0
            self.preemphasis = 0.92
            self.mean_fraction = 0.85

        self.frames = 16000 // self.hop
        self.window = torch.hann_window(
            self.window_size, device=device
        )
        edges = 700.0 * (
            torch.linspace(
                math.log1p(self.low / 700.0),
                math.log1p(self.high / 700.0),
                self.bins + 2,
                device=device
            ).exp() - 1.0
        )
        freq = torch.arange(257, device=device) * (16000.0 / 512)
        slopes = (
            freq[None, :] - edges[:-1, None]
        ) / edges.diff()[:, None]
        filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min(0.0)
        filters = filters / filters.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-6)
        self.filters = filters.t().contiguous()
        self.positions = torch.arange(
            16000, device=device, dtype=torch.float32
        )[None, :]
        self.sample_indices = torch.arange(
            16000, device=device, dtype=torch.long
        )[None, :]
        self.freq_indices = torch.arange(
            self.bins, device=device
        )[None, None, :]
        self.time_indices = torch.arange(
            self.frames, device=device
        )[None, None, :]
        self.freq_coordinate = torch.linspace(
            -1.0, 1.0, self.bins, device=device
        )[None, :, None]

    def resample(self, x, speed, shift):
        position = (self.positions - 7999.5) * speed + 7999.5 + shift
        lower = position.floor()
        fraction = position - lower
        lower = lower.long()
        a = x.gather(1, lower.clamp(0, 15999))
        b = x.gather(1, (lower + 1).clamp(0, 15999))
        signal = torch.lerp(a, b, fraction)
        return signal * ((position >= 0) & (position <= 15999))

    def normalize_audio(self, x):
        x = x - x.mean(1, keepdim=True)
        return x * torch.rsqrt(
            x.square().mean(1, keepdim=True) + 1e-8
        )

    def augment_audio(self, x, noise_bank):
        n = x.shape[0]
        d = self.device

        speed = torch.empty(n, 1, device=d).uniform_(0.865, 1.145)
        speed = torch.where(
            torch.rand(n, 1, device=d) < 0.18,
            torch.ones_like(speed),
            speed
        )
        shift = torch.empty(n, 1, device=d).uniform_(-1450, 1450)
        x = self.resample(x, speed, shift)
        x = self.normalize_audio(x)

        delay = torch.randint(120, 1700, (n, 1), device=d)
        idx = self.sample_indices - delay
        reflected = x.gather(1, idx.clamp_min(0)) * (idx >= 0)
        echo_gain = torch.empty(n, 1, device=d).uniform_(-0.28, 0.38)
        echo_gain = echo_gain * (torch.rand(n, 1, device=d) < 0.35)
        x = x + reflected * echo_gain

        noise_id = torch.randint(
            noise_bank.shape[0], (n,), device=d
        )
        noise = noise_bank.index_select(0, noise_id)
        start = torch.randint(0, 3200, (n, 1), device=d)
        p = (self.sample_indices + start).remainder(3200)
        p = torch.minimum(p, 3199 - p)
        noise = noise.gather(1, p)
        noise_level = torch.empty(n, 1, device=d).uniform_(
            -3.9, -1.05
        ).exp()
        noise_level = noise_level * (
            torch.rand(n, 1, device=d) < 0.63
        )
        x = x + noise * noise_level

        white_level = torch.empty(n, 1, device=d).uniform_(
            -6.1, -2.0
        ).exp()
        white_level = white_level * (
            torch.rand(n, 1, device=d) < 0.72
        )
        x = x + torch.randn_like(x) * white_level

        gain = torch.empty(n, 1, device=d).uniform_(0.75, 1.35)
        return x * gain

    def spectrogram(self, x):
        x = torch.cat(
            (
                x[:, :1],
                x[:, 1:] - self.preemphasis * x[:, :-1]
            ),
            dim=1
        )
        half = self.window_size // 2
        x = F.pad(x, (half, half))
        frames = x.unfold(
            1, self.window_size, self.hop
        )[:, :self.frames, :]
        spectrum = torch.fft.rfft(frames * self.window, n=512)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(power, self.filters)
        mel = mel.transpose(1, 2)
        peak = mel.amax((1, 2), keepdim=True)
        z = torch.log(
            mel + peak * 1e-7 + 1e-9
        )
        return z

    def normalize_features(self, z):
        mean = z.mean(dim=2, keepdim=True)
        global_mean = mean.mean(dim=1, keepdim=True)
        z = z - global_mean - self.mean_fraction * (
            mean - global_mean
        )
        z = z * torch.rsqrt(
            z.square().mean((1, 2), keepdim=True) + 1e-5
        )
        return z.clamp(-5.0, 5.0)

    def mask(self, z):
        n = z.shape[0]
        d = self.device

        tw = torch.randint(
            0, int(0.115 * self.frames) + 1,
            (n, 2, 1), device=d
        )
        ts = (
            torch.rand(n, 2, 1, device=d)
            * (self.frames - tw + 1)
        ).floor()
        tm = (
            (self.time_indices >= ts)
            & (self.time_indices < ts + tw)
        ).any(1)

        fw = torch.randint(
            0, int(0.105 * self.bins) + 1,
            (n, 2, 1), device=d
        )
        fs = (
            torch.rand(n, 2, 1, device=d)
            * (self.bins - fw + 1)
        ).floor()
        fm = (
            (self.freq_indices >= fs)
            & (self.freq_indices < fs + fw)
        ).any(1)

        return z.masked_fill(
            tm[:, None, :] | fm[:, :, None], 0.0
        )

    def training_features(self, x, noise_bank):
        x = self.augment_audio(x, noise_bank)
        z = self.spectrogram(x)
        n = z.shape[0]
        d = self.device

        tilt = torch.empty(n, 1, 1, device=d).uniform_(-1.3, 1.3)
        curve = torch.empty(n, 1, 1, device=d).uniform_(-0.7, 0.7)
        z = z + tilt * self.freq_coordinate
        z = z + curve * self.freq_coordinate.square()

        z = self.normalize_features(z)
        z = self.mask(z)
        return z.unsqueeze(1)

    def inference_features(self, x):
        return self.normalize_features(
            self.spectrogram(self.normalize_audio(x))
        ).unsqueeze(1)


class Classifier:
    def __init__(self):
        self.models = []
        self.frontends = []
        self.device = None
        self._inference_graph = None

    @torch.no_grad()
    def _make_noise_bank(self, x):
        d = x.device
        pieces = []
        for batch in x.split(2048):
            chunks = batch.reshape(-1, 10, 1600)
            energy = chunks.square().mean(dim=2)
            average = energy.mean(dim=1, keepdim=True)
            valid = (
                (energy > 2e-10)
                & (energy < average * 0.025)
            )
            score = torch.where(
                valid, energy, torch.full_like(energy, 10.0)
            )
            value, which = score.min(dim=1)
            selected = chunks[
                torch.arange(len(batch), device=d), which
            ]
            selected = selected[value < 1.0]
            pieces.append(selected)

        bank = torch.cat(pieces, dim=0)
        if len(bank) > 24576:
            bank = bank[
                torch.randperm(len(bank), device=d)[:24576]
            ]
        if len(bank) < 128:
            bank = torch.randn(2048, 1600, device=d)

        bank = bank - bank.mean(dim=1, keepdim=True)
        bank = bank * torch.rsqrt(
            bank.square().mean(dim=1, keepdim=True) + 1e-12
        )
        return bank.clamp(-6.0, 6.0).contiguous()

    @staticmethod
    def _ema_tensors(model):
        result = list(model.parameters())
        result.extend(
            b for b in model.buffers()
            if b.is_floating_point()
        )
        return result

    def _train_model(
        self, x, y, noise_bank, variant, deadline, max_epochs
    ):
        d = self.device
        cuda = d.type == "cuda"
        batch_size = min(384 if cuda else 64, len(x))
        steps = len(x) // batch_size

        front = AudioFrontend(d, variant)
        model = SpeechNet(variant).to(
            device=d, memory_format=torch.channels_last
        )
        ema = SpeechNet(variant).to(
            device=d, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        live_tensors = self._ema_tensors(model)
        avg_tensors = self._ema_tensors(ema)

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        max_lr = 0.0028 * math.sqrt(batch_size / 256.0)
        lr_tensor = torch.tensor(
            max_lr * 0.08, device=d, dtype=torch.float32
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.025},
                {"params": no_decay, "weight_decay": 0.0}
            ],
            lr=lr_tensor if cuda else float(lr_tensor),
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=cuda,
            capturable=cuda
        )

        static_ids = torch.empty(
            batch_size, dtype=torch.long, device=d
        )
        targets = F.one_hot(y, num_classes=35).float()
        smooth = 0.025
        targets.mul_(1.0 - smooth).add_(smooth / 35.0)

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            audio = x.index_select(0, static_ids)
            labels = targets.index_select(0, static_ids)
            features = front.training_features(audio, noise_bank)

            partner = torch.roll(features, shifts=1, dims=0)
            partner_labels = torch.roll(labels, shifts=1, dims=0)
            mixing = torch.rand(batch_size, 1, device=d)
            mixing = mixing * 0.45 * (
                torch.rand(batch_size, 1, device=d) < 0.32
            )
            features = torch.lerp(
                features, partner, mixing[:, :, None, None]
            )
            labels = torch.lerp(labels, partner_labels, mixing)
            features = features.contiguous(
                memory_format=torch.channels_last
            )

            with torch.autocast(
                device_type=d.type,
                dtype=torch.bfloat16,
                enabled=cuda
            ):
                logits = model(features)

            loss = -(
                labels * F.log_softmax(logits.float(), dim=1)
            ).sum(dim=1).mean()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                torch._foreach_lerp_(
                    avg_tensors, live_tensors, 0.008
                )
            return loss.detach()

        graph = None
        graph_loss = None
        completed = 0
        epoch_seconds = None
        planned_epochs = max_epochs
        last_loss = None
        warmup_epochs = 5

        for epoch in range(max_epochs):
            if epoch >= planned_epochs or time.perf_counter() >= deadline:
                break

            start = time.perf_counter()
            order = torch.randperm(len(x), device=d)
            if epoch < warmup_epochs:
                lr = max_lr * (
                    0.08 + 0.92 * (epoch + 1) / warmup_epochs
                )
            else:
                fraction = (
                    (epoch - warmup_epochs)
                    / max(1, planned_epochs - warmup_epochs - 1)
                )
                fraction = min(1.0, max(0.0, fraction))
                lr = max_lr * (
                    0.012 + 0.988 * 0.5
                    * (1.0 + math.cos(math.pi * fraction))
                )

            if cuda:
                lr_tensor.fill_(lr)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = lr

            for j in range(steps):
                static_ids.copy_(
                    order[j * batch_size:(j + 1) * batch_size]
                )

                if cuda and graph is None and completed >= 8:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph, stream=torch.cuda.current_stream()
                    ):
                        graph_loss = train_step()

                if graph is None:
                    last_loss = train_step()
                else:
                    graph.replay()
                    last_loss = graph_loss

                completed += 1

                if completed == 24:
                    with torch.no_grad():
                        torch._foreach_copy_(
                            avg_tensors, live_tensors
                        )

                if (j + 1) % 48 == 0:
                    if cuda:
                        torch.cuda.current_stream().synchronize()
                    if time.perf_counter() >= deadline:
                        break

            if cuda:
                torch.cuda.current_stream().synchronize()

            if last_loss is not None and not math.isfinite(
                float(last_loss)
            ):
                raise FloatingPointError("Non-finite training loss")

            elapsed = time.perf_counter() - start
            if epoch == 0:
                epoch_seconds = elapsed
            elif epoch == 1:
                epoch_seconds = elapsed
            else:
                epoch_seconds = 0.75 * epoch_seconds + 0.25 * elapsed

            if epoch >= 1:
                remaining = max(
                    0.0, deadline - time.perf_counter() - 3.0
                )
                affordable = int(
                    remaining / max(0.01, epoch_seconds * 1.025)
                )
                estimated = epoch + 1 + affordable
                if epoch < 5:
                    planned_epochs = min(max_epochs, estimated)
                else:
                    planned_epochs = min(planned_epochs, estimated)

            if time.perf_counter() >= deadline:
                break

        if completed < 24:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        self.models.append(ema)
        self.frontends.append(front)

        del graph
        del optimizer
        del model
        return epoch_seconds

    def fit(self, X_train, y_train, seed):
        start = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self._inference_graph = None
        self.models = []
        self.frontends = []
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        d = self.device

        if d.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        x = torch.as_tensor(
            np.asarray(X_train), device=d
        ).float().mul_(1.0 / 32768.0)
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=d
        )
        noise_bank = self._make_noise_bank(x)

        final_deadline = start + 4070.0

        if d.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                now = time.perf_counter()
                first_deadline = now + (
                    final_deadline - now
                ) * 0.49

                epoch_time = self._train_model(
                    x, y, noise_bank, 0, first_deadline, 125
                )
                stream.synchronize()

                remaining = final_deadline - time.perf_counter()
                if (
                    epoch_time is not None
                    and remaining > max(60.0, 18.0 * epoch_time)
                ):
                    self._train_model(
                        x, y, noise_bank, 1, final_deadline, 125
                    )
                    stream.synchronize()

            torch.cuda.current_stream().wait_stream(stream)
        else:
            self._train_model(
                x, y, noise_bank, 0, final_deadline, 100
            )

        del x, y, noise_bank

        if d.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self._prepare_inference()
        return self

    @torch.no_grad()
    def _infer_one(self, raw):
        x = raw.float().mul(1.0 / 32768.0)
        original = x.expand(5, -1)
        views = self.frontends[0].resample(
            original, self._view_speeds, self._view_shifts
        )

        total = None
        for model, frontend in zip(
            self.models, self.frontends
        ):
            features = frontend.inference_features(views)
            features = features.contiguous(
                memory_format=torch.channels_last
            )
            logits = model(features).float()
            logits = (
                logits * self._view_weights
            ).sum(dim=0)
            if total is None:
                total = logits
            else:
                total = total + logits

        return total.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        d = self.device
        self._view_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.95, 1.05],
            dtype=torch.float32, device=d
        )[:, None]
        self._view_shifts = torch.tensor(
            [0.0, -400.0, 400.0, 0.0, 0.0],
            dtype=torch.float32, device=d
        )[:, None]
        self._view_weights = torch.tensor(
            [0.40, 0.15, 0.15, 0.15, 0.15],
            dtype=torch.float32, device=d
        )[:, None]

        self._static_input = torch.zeros(
            (1, 16000), dtype=torch.int16, device=d
        )
        self._inference_graph = None

        if d.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._infer_one(self._static_input)
                stream.synchronize()
                self._inference_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    self._inference_graph, stream=stream
                ):
                    self._static_prediction = self._infer_one(
                        self._static_input
                    )
                self._inference_graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        d = self.device
        results = torch.empty(
            len(X), dtype=torch.long, device=d
        )
        for offset in range(0, len(X), 512):
            batch = torch.as_tensor(
                np.ascontiguousarray(X[offset:offset + 512]),
                dtype=torch.int16,
                device=d
            )
            for i in range(len(batch)):
                if self._inference_graph is not None:
                    self._static_input.copy_(batch[i:i + 1])
                    self._inference_graph.replay()
                    results[offset + i].copy_(
                        self._static_prediction
                    )
                else:
                    results[offset + i].copy_(
                        self._infer_one(batch[i:i + 1])
                    )

        return results.cpu().numpy()
