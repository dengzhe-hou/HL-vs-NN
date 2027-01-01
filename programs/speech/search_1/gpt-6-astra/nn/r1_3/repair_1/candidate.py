import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = torch.sigmoid(self.expand(F.silu(self.reduce(s))))
        return x * s


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1), drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = _SE(cout)
        self.drop = drop
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.se(self.bn2(self.conv2(z)))
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep)
            z = z * mask / keep
        return F.silu(residual + z)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, (2, 1), 2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _Block(24, 24),
            _Block(24, 40, (2, 2), 0.015),
            _Block(40, 40, drop=0.025),
            _Block(40, 64, (2, 2), 0.035),
            _Block(64, 64, drop=0.045),
            _Block(64, 96, (2, 2), 0.055),
            _Block(96, 96, drop=0.065),
        )
        self.head = nn.Sequential(
            nn.Linear(96 * 4 * 2, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(192, classes),
        )

    def forward(self, x):
        x = self.blocks(self.stem(x))
        mean = x.mean(dim=3)
        std = (x.float().var(dim=3, unbiased=False) + 1e-5).sqrt()
        x = torch.cat((mean.float(), std), dim=1).flatten(1)
        return self.head(x)


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_features(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(20.0 / 700.0),
                math.log1p(7600.0 / 700.0),
                66,
                device=d,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        left = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        self.filters = torch.minimum(left, right).clamp_min_(0)
        self.filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
        self.freq_positions = torch.arange(64, device=d)[None, :, None]
        self.time_positions = torch.arange(101, device=d)[None, None, :]

    @torch.no_grad()
    def _features(self, pcm):
        x = torch.as_tensor(pcm, device=self.device).float() / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        spectrum = torch.stft(
            x,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        z = torch.matmul(self.filters, power).clamp_min_(1e-10).log_()
        peak = z.amax((1, 2), keepdim=True)
        z = torch.maximum(z, peak - 18.42068074)
        mean = z.mean((1, 2), keepdim=True)
        std = z.std((1, 2), keepdim=True, unbiased=False).clamp_min_(0.5)
        return ((z - mean) / std).unsqueeze(1)

    @torch.no_grad()
    def _augment(self, x, strength):
        n = x.shape[0]
        d = x.device
        x = x.float()
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0] = torch.empty(n, device=d).uniform_(0.85, 1.15)
        theta[:, 1, 1] = torch.empty(n, device=d).uniform_(0.94, 1.06)
        theta[:, 0, 2] = torch.empty(n, device=d).uniform_(-0.16, 0.16)
        theta[:, 1, 2] = torch.empty(n, device=d).uniform_(-0.035, 0.035)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

        mask = torch.zeros(n, 64, 101, device=d, dtype=torch.bool)
        for _ in range(2):
            fw = torch.randint(0, 8, (n, 1, 1), device=d)
            fs = (torch.rand(n, 1, 1, device=d) * (65 - fw)).long()
            tw = torch.randint(0, 13, (n, 1, 1), device=d)
            ts = (torch.rand(n, 1, 1, device=d) * (102 - tw)).long()
            mask |= (
                (self.freq_positions >= fs) & (self.freq_positions < fs + fw)
            )
            mask |= (
                (self.time_positions >= ts) & (self.time_positions < ts + tw)
            )
        x.masked_fill_(mask[:, None], 0.0)
        noise = torch.rand(n, 1, 1, 1, device=d) * (0.035 * strength)
        x.add_(torch.randn_like(x) * noise)
        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        training_deadline = started + 4100.0
        final_deadline = started + 4170.0

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda"

        if self.use_amp:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            usable = min(total, 40 * 1024**3) - 4 * 1024**3
            torch.cuda.set_per_process_memory_fraction(usable / total, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_features()
        n = len(y_train)
        if n == 0:
            raise ValueError("Training data must not be empty.")

        self.classes = np.unique(np.asarray(y_train, dtype=np.int64))
        encoded = np.searchsorted(self.classes, np.asarray(y_train))
        y = torch.as_tensor(encoded, device=self.device, dtype=torch.long)

        features = torch.empty(
            (n, 1, 64, 101), dtype=torch.float16, device=self.device
        )
        for i in range(0, n, 256):
            features[i:i + 256].copy_(self._features(X_train[i:i + 256]))

        model = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_params = []
        other_params = []
        for parameter in model.parameters():
            (decay_params if parameter.ndim > 1 else other_params).append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.015},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=0.002,
            betas=(0.9, 0.98),
            eps=1e-8,
            foreach=self.use_amp,
        )

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        batch_size = 192 if self.use_amp else 64
        steps_per_epoch = math.ceil(n / batch_size)
        max_epochs = 120
        max_steps = max_epochs * steps_per_epoch
        training_started = time.monotonic()
        time_available = max(1.0, training_deadline - training_started)
        step = 0
        ema_updates = 0
        stop = False
        recent_step_time = 0.2
        last_sync = time.monotonic()
        last_sync_step = 0

        model.train()
        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch_size):
                now = time.monotonic()
                if now + max(3.0, 4.0 * recent_step_time) >= training_deadline:
                    stop = True
                    break

                elapsed_fraction = (now - training_started) / time_available
                progress = min(1.0, max(step / max_steps, elapsed_fraction))
                warmup = min(1.0, (step + 1) / (2 * steps_per_epoch))
                lr = 0.002 * warmup * (
                    0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(features[idx], 1.0 - 0.3 * progress)
                targets = y[idx]
                do_mix = rng.random() < (0.65 if progress < 0.85 else 0.35)
                if do_mix:
                    lam = float(rng.beta(0.3, 0.3))
                    lam = max(lam, 1.0 - lam)
                    permutation = torch.randperm(len(idx), device=self.device)
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_amp,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits, targets, label_smoothing=0.035
                    )
                    if do_mix:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits,
                            targets[permutation],
                            label_smoothing=0.035,
                        )

                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=self.use_amp)
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    ema_updates += 1
                    decay = min(0.99, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_parameters, decay)
                        torch._foreach_add_(
                            ema_parameters, parameters, alpha=1.0 - decay
                        )

                if step % 20 == 0:
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise FloatingPointError("Non-finite training loss.")
                    if self.use_amp:
                        torch.cuda.synchronize()
                    current = time.monotonic()
                    recent_step_time = (
                        (current - last_sync) / max(1, step - last_sync_step)
                    )
                    last_sync = current
                    last_sync_step = step

            if stop:
                break

        if self.use_amp:
            torch.cuda.synchronize()

        if ema_updates == 0:
            ema.load_state_dict(model.state_dict())
        else:
            with torch.no_grad():
                for target_buffer, source_buffer in zip(
                    ema.buffers(), model.buffers()
                ):
                    target_buffer.copy_(source_buffer)

        self.model = ema
        self.model.eval()
        del optimizer, model, parameters, ema_parameters, decay_params, other_params

        bn_layers = [
            module for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() + 5.0 < final_deadline:
            saved_stats = [
                (
                    module.running_mean.clone(),
                    module.running_var.clone(),
                    module.num_batches_tracked.clone(),
                )
                for module in bn_layers
            ]
            for module in bn_layers:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            calibration_order = torch.randperm(n, device=self.device)
            calibrated = 0
            with torch.no_grad():
                for idx in calibration_order[:min(n, 12288)].split(batch_size):
                    if time.monotonic() + 2.0 >= final_deadline:
                        break
                    x = features[idx].float().contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.use_amp,
                    ):
                        self.model(x)
                    calibrated += 1
                    if self.use_amp and calibrated % 8 == 0:
                        torch.cuda.synchronize()

            if calibrated == 0:
                for module, values in zip(bn_layers, saved_stats):
                    module.running_mean.copy_(values[0])
                    module.running_var.copy_(values[1])
                    module.num_batches_tracked.copy_(values[2])

        self.model.eval()
        del features, y
        if self.use_amp:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warm = np.zeros((1, 16000), dtype=np.int16)
            self.model(
                self._features(warm).contiguous(memory_format=torch.channels_last)
            )
        if self.use_amp:
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for i in range(n):
            x = self._features(X[i:i + 1]).contiguous(
                memory_format=torch.channels_last
            )
            label = int(self.model(x).argmax(dim=1).item())
            result[i] = self.classes[label]
        return result
