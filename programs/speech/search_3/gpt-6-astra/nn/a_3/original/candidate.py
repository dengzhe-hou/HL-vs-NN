import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        hidden = max(8, cout // 8)
        self.se1 = nn.Conv2d(cout, hidden, 1)
        self.se2 = nn.Conv2d(hidden, cout, 1)
        self.skip = (
            nn.Identity()
            if cin == cout and stride == (1, 1)
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        )

    def forward(self, x):
        residual = self.skip(x)
        z = F.relu(self.bn1(self.conv1(x)), inplace=True)
        z = self.bn2(self.conv2(z))
        gate = z.mean((2, 3), keepdim=True)
        gate = torch.sigmoid(self.se2(F.relu(self.se1(gate), inplace=True)))
        return F.relu(residual + z * gate, inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, (2, 1), 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _Block(32, 32),
            _Block(32, 32),
            _Block(32, 48, (2, 2)),
            _Block(48, 48),
            _Block(48, 80, (2, 2)),
            _Block(80, 80),
            _Block(80, 128, (2, 1)),
            _Block(128, 128),
        )
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(1024, classes)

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
            if isinstance(module, _Block):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        z = self.blocks(self.stem(x)).float()
        mean = z.mean(dim=-1)
        std = (z.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        pooled = torch.cat((mean.flatten(1), std.flatten(1)), dim=1)
        return self.head(self.dropout(pooled))


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        lo = math.log1p(20.0 / 700.0)
        hi = math.log1p(7600.0 / 700.0)
        edges = 700.0 * (torch.linspace(lo, hi, 66, device=d).exp() - 1)
        hz = torch.arange(257, device=d) * 31.25
        left = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        self.mel = torch.minimum(left, right).clamp_min_(0)
        self.mel /= self.mel.sum(1, keepdim=True).clamp_min(1e-8)
        self.freq_positions = torch.arange(64, device=d)[None, :, None]
        self.time_positions = torch.arange(101, device=d)[None, None, :]

    @torch.no_grad()
    def _features(self, raw):
        x = raw.float().mul_(1.0 / 32768.0)
        x = x - x.mean(1, keepdim=True)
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
        z = (self.mel @ power).clamp_min_(1e-10).log_()
        z = torch.maximum(z, z.amax((1, 2), keepdim=True) - 18.420680744)
        mean = z.mean((1, 2), keepdim=True)
        variance = z.var((1, 2), unbiased=False, keepdim=True)
        return (z - mean) * torch.rsqrt(variance + 1e-5)

    @torch.no_grad()
    def _augment(self, features, strength):
        n = features.shape[0]
        d = features.device
        z = features.float()
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0].uniform_(1 - 0.15 * strength, 1 + 0.15 * strength)
        theta[:, 1, 1].uniform_(1 - 0.055 * strength, 1 + 0.055 * strength)
        theta[:, 0, 2].uniform_(-0.18 * strength, 0.18 * strength)
        theta[:, 1, 2].uniform_(-0.025 * strength, 0.025 * strength)
        grid = F.affine_grid(theta, (n, 1, 64, 101), align_corners=False)
        floor = z.amin((1, 2), keepdim=True)
        z = F.grid_sample(
            (z - floor)[:, None],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[:, 0] + floor

        z.mul_(torch.empty(n, 1, 1, device=d).uniform_(0.9, 1.1))
        z.add_(torch.empty(n, 1, 1, device=d).uniform_(-0.1, 0.1))

        max_f = max(3, round(8 * strength))
        max_t = max(5, round(12 * strength))
        for _ in range(2):
            width = torch.randint(0, max_f + 1, (n, 1, 1), device=d)
            start = (torch.rand(n, 1, 1, device=d) * (65 - width)).floor()
            mask = (self.freq_positions >= start) & (
                self.freq_positions < start + width
            )
            z.masked_fill_(mask, 0)
            width = torch.randint(0, max_t + 1, (n, 1, 1), device=d)
            start = (torch.rand(n, 1, 1, device=d) * (102 - width)).floor()
            mask = (self.time_positions >= start) & (
                self.time_positions < start + width
            )
            z.masked_fill_(mask, 0)
        return z[:, None]

    @staticmethod
    def _fuse(model):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        model.stem[0] = fuse(model.stem[0], model.stem[1])
        model.stem[1] = nn.Identity()
        for block in model.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.skip, nn.Sequential):
                block.skip[0] = fuse(block.skip[0], block.skip[1])
                block.skip[1] = nn.Identity()
        return model

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self._setup_frontend()
        n = len(X_train)
        labels = torch.as_tensor(
            np.array(y_train, dtype=np.int64, order="C", copy=True),
            device=self.device,
        )
        classes = int(labels.max().item()) + 1
        feature_dtype = torch.float16 if use_cuda else torch.float32
        features = torch.empty(
            (n, 64, 101), dtype=feature_dtype, device=self.device
        )
        with torch.no_grad():
            for start in range(0, n, 256):
                raw = torch.as_tensor(
                    np.array(X_train[start:start + 256], order="C", copy=True),
                    device=self.device,
                )
                features[start:start + len(raw)].copy_(self._features(raw))

        model = _Network(classes).to(self.device)
        ema = _Network(classes).to(self.device)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False).eval()
        if use_cuda:
            model.to(memory_format=torch.channels_last)
            ema.to(memory_format=torch.channels_last)

        decay = [p for p in model.parameters() if p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.006},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.0024,
            betas=(0.9, 0.98),
            eps=1e-8,
            foreach=True,
        )
        counts = torch.bincount(labels, minlength=classes).float()
        weights = counts.clamp_min(1).pow(-0.35)
        weights /= (weights * counts).sum() / n

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())

        batch_size = 256 if use_cuda else 32
        max_epochs = 180 if use_cuda else 30
        steps_per_epoch = math.ceil(n / batch_size)
        total_steps = max_epochs * steps_per_epoch
        warmup_steps = 2 * steps_per_epoch
        if use_cuda:
            torch.cuda.synchronize()
        train_started = time.monotonic()
        deadline = started + 4040.0
        available = max(1.0, deadline - train_started)
        checked_time = train_started
        step = 0
        finished = False
        model.train()

        for epoch in range(max_epochs):
            permutation = torch.randperm(n, device=self.device)
            for indices in permutation.split(batch_size):
                if step % 8 == 0:
                    if use_cuda:
                        torch.cuda.synchronize()
                    checked_time = time.monotonic()
                    if checked_time >= deadline:
                        finished = True
                        break

                progress = min(
                    1.0,
                    max(
                        step / max(1, total_steps - 1),
                        (checked_time - train_started) / available,
                    ),
                )
                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                lr = (
                    0.000015
                    + 0.002385 * 0.5 * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 - 0.45 * max(0.0, (progress - 0.75) / 0.25)
                z = self._augment(features[indices], strength)
                target = labels[indices]
                mix_probability = 0.6 if progress < 0.8 else 0.15
                lam = 1.0
                second_target = target
                if len(indices) > 1 and rng.random() < mix_probability:
                    lam = float(rng.beta(0.2, 0.2))
                    lam = max(lam, 1.0 - lam)
                    order = torch.randperm(len(indices), device=self.device)
                    z = z.mul(lam).add_(z[order], alpha=1.0 - lam)
                    second_target = target[order]

                if use_cuda:
                    z = z.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(z).float()
                    first_loss = F.cross_entropy(
                        logits, target, reduction="none", label_smoothing=0.025
                    )
                    loss = lam * weights[target] * first_loss
                    if lam < 1.0:
                        second_loss = F.cross_entropy(
                            logits,
                            second_target,
                            reduction="none",
                            label_smoothing=0.025,
                        )
                        loss = loss + (
                            (1.0 - lam) * weights[second_target] * second_loss
                        )
                    loss = loss.mean()

                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
                optimizer.step()

                if step % 4 == 0:
                    with torch.no_grad():
                        ema_decay = min(0.98, (step + 1.0) / (step + 20.0))
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - ema_decay
                        )
                        for dst, src in zip(ema_buffers, buffers):
                            dst.copy_(src)
                if step % 128 == 0 and not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss")
                step += 1
            if finished:
                break

        del optimizer, model
        ema.float().eval()

        # Re-estimate normalization statistics for the averaged parameters
        # using clean training inputs rather than masked, mixed inputs.
        bn_layers = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in bn_layers:
            module.train()
            module.momentum = None

        calibration_order = torch.randperm(n, device=self.device)
        calibration_deadline = min(started + 4150.0, time.monotonic() + 65.0)
        with torch.no_grad():
            for j, indices in enumerate(calibration_order.split(batch_size)):
                if j >= 160 or time.monotonic() >= calibration_deadline:
                    break
                if j == 0:
                    for module in bn_layers:
                        module.reset_running_stats()
                z = features[indices].float()[:, None]
                if use_cuda:
                    z = z.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    ema(z)
                if use_cuda and j % 4 == 0:
                    torch.cuda.synchronize()

        ema.eval()
        self.model = self._fuse(ema)
        if use_cuda:
            self.model.to(memory_format=torch.channels_last)
        del features, labels, calibration_order

        # Warm the exact singleton inference path before returning.
        with torch.inference_mode():
            raw = torch.zeros((1, 16000), dtype=torch.int16, device=self.device)
            z = self._features(raw).to(feature_dtype).float()[:, None]
            if use_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            self.model(z)
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.feature_dtype = feature_dtype
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        predictions = torch.empty(n, dtype=torch.int64, device=self.device)
        use_cuda = self.device.type == "cuda"

        # Every example follows the same shape and numerical execution path.
        for i in range(n):
            raw = torch.as_tensor(
                np.array(X[i:i + 1], order="C", copy=True),
                device=self.device,
            )
            z = self._features(raw).to(self.feature_dtype).float()[:, None]
            if use_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            predictions[i] = self.model(z).argmax(dim=1)[0]
        return predictions.cpu().numpy()
