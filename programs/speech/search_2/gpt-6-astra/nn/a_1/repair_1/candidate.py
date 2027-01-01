import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        hidden = max(8, out_channels // 8)
        self.se1 = nn.Conv2d(out_channels, hidden, 1)
        self.se2 = nn.Conv2d(hidden, out_channels, 1)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels or stride != (1, 1)
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.bn2(self.conv2(z))
        gate = z.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid(self.se2(F.silu(self.se1(gate))))
        return F.silu(residual + z * gate)

    def fuse(self):
        self.conv1 = nn.utils.fusion.fuse_conv_bn_eval(
            self.conv1, self.bn1
        )
        self.conv2 = nn.utils.fusion.fuse_conv_bn_eval(
            self.conv2, self.bn2
        )
        self.bn1 = nn.Identity()
        self.bn2 = nn.Identity()
        if isinstance(self.shortcut, nn.Sequential):
            self.shortcut = nn.utils.fusion.fuse_conv_bn_eval(
                self.shortcut[0], self.shortcut[1]
            )


class _SpeechNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, 24, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(24, 32),
            _ResidualBlock(32, 32),
            _ResidualBlock(32, 48, (2, 2)),
            _ResidualBlock(48, 48),
            _ResidualBlock(48, 80, (2, 2)),
            _ResidualBlock(80, 80),
            _ResidualBlock(80, 128, (2, 1)),
            _ResidualBlock(128, 128),
        )
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(1024, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.1)

    def forward(self, x):
        x = self.blocks(self.stem(x)).float()
        mean = x.mean(dim=3)
        deviation = (x.var(dim=3, unbiased=False) + 1e-5).sqrt()
        pooled = torch.cat((mean, deviation), dim=1).flatten(1)
        return self.head(self.dropout(pooled))

    def fuse(self):
        self.stem = nn.Sequential(
            nn.utils.fusion.fuse_conv_bn_eval(
                self.stem[0], self.stem[1]
            ),
            nn.SiLU(),
        )
        for block in self.blocks:
            block.fuse()


class Classifier:
    def __init__(self):
        self.model = None
        self._graph = None

    def _setup_frontend(self):
        self.window = torch.hann_window(400, device=self.device)
        low = math.log1p(20.0 / 700.0)
        high = math.log1p(7600.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(low, high, 66, device=self.device).exp() - 1.0
        )
        frequencies = torch.arange(257, device=self.device) * 31.25
        left = (
            (frequencies[None] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        right = (
            (edges[2:, None] - frequencies[None])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        self.filters = torch.minimum(left, right).clamp_min_(0.0)
        self.filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
        self.frequency_positions = torch.arange(
            64, device=self.device
        ).view(1, 1, 64, 1)
        self.time_positions = torch.arange(
            101, device=self.device
        ).view(1, 1, 1, 101)

    @torch.no_grad()
    def _frontend(self, pcm):
        x = pcm.to(device=self.device, dtype=torch.float32) / 32768.0
        x = torch.cat(
            (x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1
        )
        spectrum = torch.stft(
            x, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        return (self.filters @ power).clamp_min_(1e-10).log_()

    def _normalize(self, x):
        variance, mean = torch.var_mean(
            x, dim=(2, 3), unbiased=False, keepdim=True
        )
        normalized = (x - mean) * torch.rsqrt(variance + 1e-5)
        centered = normalized - normalized.mean(dim=3, keepdim=True)
        return torch.cat((normalized, centered), dim=1)

    @torch.no_grad()
    def _augment(self, features, strength, acoustic_noise):
        x = features.float().unsqueeze(1)
        batch = len(x)

        if acoustic_noise:
            permutation = torch.randperm(batch, device=self.device)
            noise = x[permutation]
            signal_level = torch.logsumexp(
                x.flatten(1), dim=1
            ).view(batch, 1, 1, 1)
            noise_level = torch.logsumexp(
                noise.flatten(1), dim=1
            ).view(batch, 1, 1, 1)
            snr = torch.empty(
                batch, 1, 1, 1, device=self.device
            ).uniform_(18.0, 38.0)
            noise = noise + signal_level - noise_level
            noise = noise - snr * (math.log(10.0) / 10.0)
            x = torch.logaddexp(x, noise)

        theta = torch.zeros(batch, 2, 3, device=self.device)
        theta[:, 0, 0] = torch.empty(
            batch, device=self.device
        ).uniform_(1.0 - 0.18 * strength, 1.0 + 0.18 * strength)
        theta[:, 1, 1] = torch.empty(
            batch, device=self.device
        ).uniform_(1.0 - 0.09 * strength, 1.0 + 0.09 * strength)
        theta[:, 0, 2] = torch.empty(
            batch, device=self.device
        ).uniform_(-0.22 * strength, 0.22 * strength)
        theta[:, 1, 2] = torch.empty(
            batch, device=self.device
        ).uniform_(-0.025 * strength, 0.025 * strength)

        grid = F.affine_grid(theta, x.shape, align_corners=False)
        floor = x.amin(dim=(2, 3), keepdim=True)
        x = F.grid_sample(
            x - floor, grid, mode="bilinear",
            padding_mode="zeros", align_corners=False,
        ) + floor

        x += torch.randn(
            batch, 1, 64, 1, device=self.device
        ) * (0.12 * strength)
        x = self._normalize(x)

        for _ in range(2):
            widths = torch.randint(
                0, max(2, int(8 * strength) + 1),
                (batch, 1, 1, 1), device=self.device,
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (65 - widths)
            ).floor()
            mask = (
                (self.frequency_positions >= starts)
                & (self.frequency_positions < starts + widths)
            )
            x.masked_fill_(mask, 0.0)

            widths = torch.randint(
                0, max(2, int(12 * strength) + 1),
                (batch, 1, 1, 1), device=self.device,
            )
            starts = (
                torch.rand(batch, 1, 1, 1, device=self.device)
                * (102 - widths)
            ).floor()
            mask = (
                (self.time_positions >= starts)
                & (self.time_positions < starts + widths)
            )
            x.masked_fill_(mask, 0.0)

        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        self._graph = None
        self.model = None
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"

        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            limit = min(36 * 1024**3, total - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                limit / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 4
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_frontend()
        labels = np.asarray(y_train, dtype=np.int64)
        count = len(labels)
        classes = int(labels.max()) + 1
        y = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        features = torch.empty(
            count, 64, 101, dtype=torch.float16, device=self.device
        )

        with torch.no_grad():
            for first in range(0, count, 512):
                last = min(count, first + 512)
                pcm = torch.as_tensor(np.asarray(X_train[first:last]))
                features[first:last].copy_(self._frontend(pcm))

        model = _SpeechNet(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _SpeechNet(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        source_float_buffers = []
        ema_float_buffers = []
        source_integer_buffers = []
        ema_integer_buffers = []
        for source, destination in zip(model.buffers(), ema.buffers()):
            if source.is_floating_point():
                source_float_buffers.append(source)
                ema_float_buffers.append(destination)
            else:
                source_integer_buffers.append(source)
                ema_integer_buffers.append(destination)

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in parameters if p.ndim > 1],
                    "weight_decay": 0.008,
                },
                {
                    "params": [p for p in parameters if p.ndim <= 1],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.003,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=use_cuda,
        )
        frequencies = torch.bincount(
            y, minlength=classes
        ).float().clamp_min_(1)
        class_weights = (frequencies.mean() / frequencies).pow(0.25)
        class_weights /= class_weights.mean()

        batch_size = 256 if use_cuda else 64
        steps_per_epoch = (count + batch_size - 1) // batch_size
        maximum_epochs = 180
        planned_epochs = 100
        deadline = started + 4050.0
        epoch_durations = []
        global_step = 0
        stop = False
        anneal_started = None
        last_progress = 0.0

        for epoch in range(maximum_epochs):
            if epoch >= planned_epochs or time.perf_counter() >= deadline:
                break
            epoch_started = time.perf_counter()
            model.train()
            order = torch.randperm(count, device=self.device)

            for batch_number, indices in enumerate(order.split(batch_size)):
                now = time.perf_counter()
                if now >= deadline:
                    stop = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                if fractional_epoch >= 3.0 and anneal_started is None:
                    anneal_started = now

                epoch_progress = max(
                    0.0,
                    (fractional_epoch - 3.0)
                    / max(1.0, planned_epochs - 3.0),
                )
                time_progress = (
                    max(
                        0.0,
                        (now - anneal_started)
                        / max(1.0, deadline - anneal_started),
                    )
                    if anneal_started is not None else 0.0
                )
                progress = min(
                    1.0, max(last_progress, epoch_progress, time_progress)
                )
                last_progress = progress
                warmup = min(1.0, (fractional_epoch + 0.1) / 3.0)
                lr = warmup * (
                    0.000015
                    + 0.002985 * 0.5
                    * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = (
                    1.0 if progress < 0.75
                    else 1.0 - 0.55 * min(1.0, (progress - 0.75) / 0.20)
                )
                acoustic_noise = progress < 0.90 and rng.random() < 0.25
                x = self._augment(
                    features[indices], strength, acoustic_noise
                )
                target = y[indices]
                mix = progress < 0.85 and rng.random() < 0.45

                if mix:
                    coefficient = float(rng.beta(0.15, 0.15))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    permutation = torch.randperm(
                        len(indices), device=self.device
                    )
                    x = coefficient * x + (1.0 - coefficient) * x[permutation]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(x).float()
                    loss = F.cross_entropy(
                        logits, target, weight=class_weights,
                        label_smoothing=0.02,
                    )
                    if mix:
                        second = F.cross_entropy(
                            logits, target[permutation],
                            weight=class_weights, label_smoothing=0.02,
                        )
                        loss = coefficient * loss + (1.0 - coefficient) * second

                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0:
                    decay = min(
                        0.985, (1.0 + global_step) / (20.0 + global_step)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_copy_(
                            ema_float_buffers, source_float_buffers
                        )
                        for destination, source in zip(
                            ema_integer_buffers, source_integer_buffers
                        ):
                            destination.copy_(source)

            if use_cuda:
                torch.cuda.synchronize()
            if global_step and not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss")
            if stop:
                break

            epoch_durations.append(time.perf_counter() - epoch_started)
            if epoch in (1, 3):
                duration = float(np.mean(epoch_durations[-2:]))
                remaining = max(0.0, deadline - time.perf_counter())
                additional = int(0.97 * remaining / max(duration, 1e-6))
                planned_epochs = min(
                    maximum_epochs, max(epoch + 2, epoch + 1 + additional)
                )

        if global_step < 4:
            ema.load_state_dict(model.state_dict())

        self.model = ema
        self.model.eval()

        del optimizer, model, parameters, ema_parameters
        del source_float_buffers, ema_float_buffers
        del source_integer_buffers, ema_integer_buffers

        calibration_deadline = started + 4155.0
        batch_norms = [
            module for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.perf_counter() < calibration_deadline - 5.0:
            for module in batch_norms:
                module.train()
                module.momentum = 0.1

            with torch.no_grad():
                calibration_order = torch.randperm(
                    count, device=self.device
                )[:min(count, 16384)]
                for indices in calibration_order.split(batch_size):
                    if time.perf_counter() >= calibration_deadline:
                        break
                    x = self._normalize(
                        features[indices].float().unsqueeze(1)
                    ).contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.model(x)
            if use_cuda:
                torch.cuda.synchronize()

        self.model.eval()
        self.model.fuse()
        self.model.requires_grad_(False)
        del features, y, batch_norms

        if use_cuda:
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()
            self._build_inference_graph()
        else:
            with torch.inference_mode():
                dummy = torch.zeros(
                    1, 16000, dtype=torch.int16, device=self.device
                )
                x = self._normalize(self._frontend(dummy).unsqueeze(1))
                self.model(x.contiguous(memory_format=torch.channels_last))
        return self

    def _build_inference_graph(self):
        self._graph_input = torch.zeros(
            1, 2, 64, 101, device=self.device, dtype=torch.float32
        ).contiguous(memory_format=torch.channels_last)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(stream):
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                for _ in range(4):
                    self.model(self._graph_input)

        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            with torch.cuda.graph(self._graph, stream=stream):
                self._graph_output = self.model(
                    self._graph_input
                ).argmax(dim=1)

        with torch.inference_mode():
            dummy = torch.zeros(
                1, 16000, dtype=torch.int16, device=self.device
            )
            x = self._normalize(self._frontend(dummy).unsqueeze(1))
            self._graph_input.copy_(x)
            self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict")
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        predictions = torch.empty(
            count, dtype=torch.long, device=self.device
        )
        for index in range(count):
            pcm = torch.as_tensor(np.asarray(X[index:index + 1]))
            x = self._normalize(self._frontend(pcm).unsqueeze(1))
            if self._graph is not None:
                self._graph_input.copy_(x)
                self._graph.replay()
                predictions[index:index + 1].copy_(self._graph_output)
            else:
                x = x.contiguous(memory_format=torch.channels_last)
                predictions[index] = self.model(x).argmax(dim=1)[0]

        return predictions.cpu().numpy()
