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
    def __init__(self, inputs, outputs, stride, drop, use_se):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(
            outputs, outputs, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(outputs)
        self.se = SqueezeExcite(outputs) if use_se else nn.Identity()
        self.drop = drop

        if inputs != outputs or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.se(y)

        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (x.shape[0], 1, 1, 1), device=x.device
            ) < keep
            y = y * mask.to(y.dtype) / keep

        return F.silu(self.shortcut(x) + y)


class SpeechNet(nn.Module):
    def __init__(self, classes, mel_bins, variant):
        super().__init__()

        if variant == 0:
            widths = (48, 80, 128, 192)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 1), (2, 2))
        elif variant == 1:
            widths = (40, 72, 120, 192)
            depths = (2, 2, 4, 2)
            strides = ((1, 1), (2, 1), (2, 2), (2, 2))
        else:
            widths = (48, 80, 144, 224)
            depths = (2, 3, 3, 2)
            strides = ((1, 1), (2, 2), (2, 2), (2, 1))

        self.stem = nn.Sequential(
            nn.Conv2d(1, widths[0], 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        self.freq_bias = nn.Parameter(
            torch.zeros(1, widths[0], (mel_bins + 1) // 2, 1)
        )

        stages = []
        channels = widths[0]
        block_index = 0
        total_blocks = sum(depths)

        for stage, (width, depth, stride) in enumerate(
            zip(widths, depths, strides)
        ):
            blocks = []
            for i in range(depth):
                blocks.append(
                    ResidualBlock(
                        channels,
                        width,
                        stride if i == 0 else (1, 1),
                        0.075 * block_index / (total_blocks - 1),
                        stage >= 1,
                    )
                )
                channels = width
                block_index += 1
            stages.append(nn.Sequential(*blocks))

        self.stages = nn.Sequential(*stages)
        self.projection = nn.Sequential(
            nn.Conv2d(channels, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(),
        )
        self.attentive = variant == 1

        if self.attentive:
            self.attention = nn.Sequential(
                nn.Conv2d(256, 64, 1),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )

        self.head = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(0.25),
            nn.Linear(512, classes),
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.5)
            elif isinstance(module, SqueezeExcite):
                nn.init.zeros_(module.expand.weight)
                nn.init.constant_(module.expand.bias, 1.0)

        if self.attentive:
            nn.init.zeros_(self.attention[-1].weight)
            nn.init.zeros_(self.attention[-1].bias)

    def forward(self, x):
        x = self.stem(x)
        x = x + self.freq_bias.to(x.dtype)
        x = self.stages(x)
        x = self.projection(x)

        if self.attentive:
            weights = self.attention(x).float().flatten(2).softmax(-1)
            x = x.float().flatten(2)
            mean = (x * weights).sum(-1)
            second = (x.square() * weights).sum(-1)
        else:
            x = x.float()
            mean = x.mean((2, 3))
            second = x.square().mean((2, 3))

        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class AcousticFeatures:
    def __init__(self, device, variant):
        self.device = device
        self.variant = variant

        if variant == 0:
            self.bins = 80
            self.window_length = 400
            self.hop = 160
            self.preemphasis = 0.97
            self.mean_removal = 0.35
            low = 40.0
            high = 7800.0
        elif variant == 1:
            self.bins = 96
            self.window_length = 480
            self.hop = 160
            self.preemphasis = 0.95
            self.mean_removal = 0.65
            low = 25.0
            high = 8000.0
        else:
            self.bins = 80
            self.window_length = 400
            self.hop = 128
            self.preemphasis = 0.97
            self.mean_removal = 0.15
            low = 50.0
            high = 7600.0

        self.nfft = 512
        self.window = torch.hann_window(
            self.window_length, device=device
        )
        mel_min = math.log1p(low / 700.0)
        mel_max = math.log1p(high / 700.0)
        edges = 700.0 * (
            torch.linspace(
                mel_min, mel_max, self.bins + 2, device=device
            ).exp() - 1.0
        )
        frequencies = torch.arange(
            self.nfft // 2 + 1, device=device, dtype=torch.float32
        ) * (16000.0 / self.nfft)

        slopes = (
            frequencies[None, :] - edges[:-1, None]
        ) / (edges[1:] - edges[:-1])[:, None]

        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:])
        filters = filters.clamp_min(0.0)
        self.filters = (
            filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        ).contiguous()

        self.samples = torch.arange(
            16000, dtype=torch.float32, device=device
        )[None, :]
        self.centered_samples = self.samples - 7999.5
        self.ir_samples = torch.arange(
            4096, dtype=torch.float32, device=device
        )[None, :]
        self.freq_positions = torch.arange(
            self.bins, device=device
        )[None, None, :]
        self.frames = 16000 // self.hop
        self.time_positions = torch.arange(
            self.frames, device=device
        )[None, None, :]

    def resample(self, x, speed, shift):
        positions = self.centered_samples * speed + 7999.5 + shift
        left = positions.floor()
        fraction = positions - left
        valid = (positions >= 0.0) & (positions <= 15999.0)
        indices = left.long().clamp_(0, 15998)
        a = x.gather(1, indices)
        b = x.gather(1, indices + 1)
        return (a + fraction * (b - a)) * valid

    def reverberate(self, x, strength):
        count = x.shape[0] // 3
        if count == 0:
            return x

        d = self.device
        tau = torch.empty(count, 1, device=d).uniform_(250.0, 1350.0)
        delay = torch.empty(count, 1, device=d).uniform_(25.0, 150.0)
        ir = torch.randn(count, 4096, device=d)
        ir *= torch.exp(-self.ir_samples / tau)
        ir *= self.ir_samples >= delay
        ir /= ir.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-6)
        ir *= torch.empty(count, 1, device=d).uniform_(0.08, 0.42) * strength
        ir[:, 0] = 1.0

        size = 20480
        response = torch.fft.rfft(ir, n=size)
        signal = torch.fft.rfft(x[:count], n=size)
        wet = torch.fft.irfft(signal * response, n=size)[:, :16000]
        return torch.cat((wet, x[count:]), dim=0)

    def augment_waveform(self, x, strength):
        n = x.shape[0]
        d = self.device
        speed_range = 0.15 if self.variant != 1 else 0.13

        speed = (
            1.0
            + torch.empty(n, 1, device=d).uniform_(
                -speed_range, speed_range
            ) * strength
        )
        speed = torch.where(
            torch.rand(n, 1, device=d) < 0.15,
            torch.ones_like(speed),
            speed,
        )
        shift = torch.empty(n, 1, device=d).uniform_(
            -1650.0, 1650.0
        ) * strength
        x = self.resample(x, speed, shift)

        if strength >= 0.5:
            x = self.reverberate(x, strength)

        rms = x.square().mean(1, keepdim=True).clamp_min_(1e-9).sqrt_()
        snr = torch.empty(n, 1, device=d).uniform_(15.0, 43.0)
        noise_scale = rms * torch.exp(-snr * (math.log(10.0) / 20.0))
        noise_scale *= (
            torch.rand(n, 1, device=d) < 0.72
        ).float() * strength

        noise = torch.randn_like(x)
        colored_count = n // 3
        if colored_count:
            colored = F.avg_pool1d(
                noise[:colored_count, None, :],
                kernel_size=9,
                stride=1,
                padding=4,
            ).squeeze(1)
            noise[:colored_count] = colored * 3.0

        x = x + noise * noise_scale

        gain = torch.empty(n, 1, device=d).uniform_(-0.6, 0.6).exp_()
        return x * gain

    def log_mel(self, x):
        if self.preemphasis:
            x = torch.cat(
                (x[:, :1], x[:, 1:] - self.preemphasis * x[:, :-1]),
                dim=1,
            )

        padding = (self.nfft - self.hop) // 2
        x = F.pad(x, (padding, padding))
        spectrum = torch.stft(
            x,
            n_fft=self.nfft,
            hop_length=self.hop,
            win_length=self.window_length,
            window=self.window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(self.filters, power)
        peak = mel.amax((1, 2), keepdim=True).clamp_min_(1e-8)
        z = (mel + peak * 1e-8 + 1e-12).log_()
        return z

    def normalize(self, z):
        global_mean = z.mean((1, 2), keepdim=True)
        z = z - global_mean
        z = z - self.mean_removal * z.mean(2, keepdim=True)
        scale = z.square().mean((1, 2), keepdim=True).clamp_min_(0.04).sqrt_()
        return z / scale

    def mask(self, positions, n, count, size, max_width):
        d = self.device
        widths = torch.randint(
            0, max_width + 1, (n, count, 1), device=d
        )
        starts = (
            torch.rand(n, count, 1, device=d) * (size - widths + 1)
        ).floor_()
        return (
            (positions >= starts) & (positions < starts + widths)
        ).any(1)

    def augment_features(self, z, strength):
        n = z.size(0)
        d = self.device

        equalizer = torch.randn(n, 1, 6, device=d)
        equalizer = F.interpolate(
            equalizer, size=self.bins, mode="linear", align_corners=True
        ).transpose(1, 2)
        z = z + equalizer * (0.55 * strength)
        z = self.normalize(z)

        max_time = max(1, int(self.frames * 0.145 * strength))
        max_freq = max(1, int(self.bins * 0.125 * strength))

        time_mask = self.mask(
            self.time_positions, n, 2, self.frames, max_time
        )
        freq_mask = self.mask(
            self.freq_positions, n, 2, self.bins, max_freq
        )

        mask = time_mask[:, None, :] | freq_mask[:, :, None]
        z = z.masked_fill(mask, 0.0)
        return z

    def training_features(self, x, strength):
        x = self.augment_waveform(x, strength)
        z = self.log_mel(x)
        z = self.augment_features(z, strength)
        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)

    def evaluation_features(self, x):
        z = self.normalize(self.log_mel(x))
        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.inference_batch = 8

    def _make_optimizer(self, model):
        decay = []
        no_decay = []
        for name, parameter in model.named_parameters():
            if parameter.ndim <= 1 or name.endswith("freq_bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.035},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.0025,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device == "cuda",
        )

    def _make_model(self, bins, variant):
        return SpeechNet(self.classes, bins, variant).to(
            device=self.device, memory_format=torch.channels_last
        )

    def _ema_tensors(self, model):
        return [
            tensor.detach()
            for tensor in itertools_chain(
                model.parameters(), model.buffers()
            )
            if tensor.is_floating_point()
        ]

    def _train_one(
        self,
        x,
        y,
        variant,
        seed,
        target_epochs,
        deadline,
        initial_epoch_estimate,
    ):
        torch.manual_seed(seed)
        d = self.device
        cuda = d == "cuda"
        features = AcousticFeatures(d, variant)
        model = self._make_model(features.bins, variant)
        ema = self._make_model(features.bins, variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        source_tensors = self._ema_tensors(model)
        ema_tensors = self._ema_tensors(ema)
        optimizer = self._make_optimizer(model)

        batch_size = 256 if cuda else 64
        batches = len(x) // batch_size
        if batches == 0:
            batch_size = len(x)
            batches = 1

        total_samples = batches * batch_size
        peak_lr = (0.0028, 0.0025, 0.0026)[variant]
        warm_epochs = 5
        epoch_times = []
        estimated_epoch = initial_epoch_estimate
        planned_epochs = target_epochs
        actual_epochs = 0
        steps = 0
        interrupted = False
        start = time.perf_counter()

        for epoch in range(target_epochs):
            now = time.perf_counter()
            remaining = deadline - now
            if remaining <= 3.0:
                break

            if epoch >= 2 and estimated_epoch is not None:
                affordable = max(
                    0, int((remaining - 3.0) / (estimated_epoch * 1.055))
                )
                planned_epochs = min(
                    planned_epochs, epoch + affordable
                )

            if epoch >= planned_epochs:
                break

            epoch_start = time.perf_counter()
            permutation = torch.randperm(len(x), device=d)[:total_samples]
            permutation = permutation.reshape(batches, batch_size)
            losses = torch.zeros((), device=d)
            model.train()

            progress = epoch / max(1, planned_epochs - 1)
            strength = 1.0 - 0.55 * max(
                0.0, (progress - 0.82) / 0.18
            )
            mix_probability = (0.55 if variant != 1 else 0.45)
            mix_probability *= min(1.0, max(0.0, (1.0 - progress) / 0.15))

            for j, indices in enumerate(permutation):
                fractional_epoch = epoch + j / batches

                if fractional_epoch < warm_epochs:
                    lr = peak_lr * (
                        0.08 + 0.92 * fractional_epoch / warm_epochs
                    )
                else:
                    phase = (
                        (fractional_epoch - warm_epochs)
                        / max(1, planned_epochs - warm_epochs)
                    )
                    phase = min(1.0, max(0.0, phase))
                    lr = peak_lr * (
                        0.012 + 0.988 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                wave = x.index_select(0, indices).float().mul_(1.0 / 32768.0)
                labels = y.index_select(0, indices)
                z = features.training_features(wave, strength)

                if mix_probability > 0.0:
                    partner = torch.randperm(batch_size, device=d)
                    mix = 0.5 * torch.rand(batch_size, device=d).pow_(2.5)
                    mix *= (
                        torch.rand(batch_size, device=d) < mix_probability
                    ).float()
                    z = torch.lerp(
                        z,
                        z.index_select(0, partner),
                        mix[:, None, None, None],
                    )
                    partner_labels = labels.index_select(0, partner)
                else:
                    mix = None

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=d,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = model(z)

                logits = logits.float()
                loss_a = F.cross_entropy(
                    logits,
                    labels,
                    reduction="none",
                    label_smoothing=0.035,
                )

                if mix is not None:
                    loss_b = F.cross_entropy(
                        logits,
                        partner_labels,
                        reduction="none",
                        label_smoothing=0.035,
                    )
                    loss = torch.lerp(loss_a, loss_b, mix).mean()
                else:
                    loss = loss_a.mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0, foreach=True
                )
                optimizer.step()

                steps += 1
                losses += loss.detach()

                if steps % 2 == 0:
                    with torch.no_grad():
                        ema_rate = max(
                            0.012, min(1.0, 8.0 / (steps + 8.0))
                        )
                        torch._foreach_lerp_(
                            ema_tensors, source_tensors, ema_rate
                        )

                if (j + 1) % 64 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.perf_counter() >= deadline - 3.0:
                        interrupted = True
                        break

            if cuda:
                torch.cuda.synchronize()

            epoch_time = time.perf_counter() - epoch_start
            epoch_times.append(epoch_time)
            actual_epochs = epoch + 1

            if not math.isfinite(float(losses)):
                raise FloatingPointError("Non-finite training loss")

            if interrupted:
                break

            if len(epoch_times) >= 2:
                recent = epoch_times[max(1, len(epoch_times) - 5):]
                estimated_epoch = sum(recent) / len(recent)
            elif estimated_epoch is None:
                estimated_epoch = epoch_time

        elapsed = time.perf_counter() - start

        if steps < 100:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        ema.requires_grad_(False)
        del optimizer, model, source_tensors, ema_tensors

        if cuda:
            torch.cuda.empty_cache()

        return ema, features, actual_epochs, elapsed, estimated_epoch

    def fit(self, X_train, y_train, seed):
        start = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cuda = self.device == "cuda"

        if cuda:
            torch.cuda.set_per_process_memory_fraction(0.87)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.models = []
        self.classes = int(np.max(y_train)) + 1

        x = torch.as_tensor(
            np.asarray(X_train, dtype=np.int16),
            device=self.device,
            dtype=torch.int16,
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        )

        deadline = start + 4100.0
        estimated_epoch = None
        targets = (150, 135, 125)

        for variant, target in enumerate(targets):
            now = time.perf_counter()
            remaining = deadline - now

            if variant > 0:
                cost_factor = 1.35 if variant == 1 else 1.15
                expected = estimated_epoch * cost_factor
                affordable = int((remaining - 15.0) / (expected * 1.08))
                if affordable < 58:
                    break
                target = min(target, affordable)
                initial_estimate = expected
            else:
                initial_estimate = None

            trained, frontend, epochs, elapsed, measured = self._train_one(
                x,
                y,
                variant,
                int(seed) + 1009 * variant,
                target,
                deadline,
                initial_estimate,
            )

            if not self.models or epochs >= 35:
                weight = min(1.0, max(0.45, epochs / 105.0))
                self.models.append((trained, frontend, weight))

            if measured is not None:
                estimated_epoch = measured
            else:
                estimated_epoch = elapsed / max(1, epochs)

            if time.perf_counter() >= deadline - 10.0:
                break

        del x, y

        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.view_speeds = torch.tensor(
            [1.0, 1.0, 1.0, 0.955, 1.045],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_shifts = torch.tensor(
            [0.0, -320.0, 320.0, 0.0, 0.0],
            device=self.device,
            dtype=torch.float32,
        )
        self.view_weights = torch.tensor(
            [0.40, 0.15, 0.15, 0.15, 0.15],
            device=self.device,
            dtype=torch.float32,
        )

        with torch.inference_mode():
            warm = torch.zeros(
                self.inference_batch,
                16000,
                dtype=torch.float32,
                device=self.device,
            )
            self._predict_batch(warm)
            if cuda:
                torch.cuda.synchronize()

        return self

    def _predict_batch(self, x):
        n = x.shape[0]
        views = self.view_speeds.numel()
        expanded = x[:, None, :].expand(
            n, views, 16000
        ).reshape(n * views, 16000)

        speed = self.view_speeds.repeat(n).reshape(-1, 1)
        shift = self.view_shifts.repeat(n).reshape(-1, 1)
        wave = self.models[0][1].resample(expanded, speed, shift)

        combined = None
        for model, frontend, weight in self.models:
            features = frontend.evaluation_features(wave)
            logits = model(features).float().reshape(n, views, self.classes)
            logits = (
                logits * self.view_weights[None, :, None]
            ).sum(1)
            logits = logits * weight
            combined = logits if combined is None else combined + logits

        return combined.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        batch_size = self.inference_batch
        predictions = []

        for start in range(0, count, batch_size):
            end = min(start + batch_size, count)
            valid = end - start
            wave = torch.as_tensor(
                np.ascontiguousarray(X[start:end], dtype=np.int16),
                device=self.device,
            ).float().mul_(1.0 / 32768.0)

            if valid < batch_size:
                wave = torch.cat(
                    (
                        wave,
                        wave[:1].expand(batch_size - valid, -1),
                    ),
                    dim=0,
                )

            predictions.append(self._predict_batch(wave)[:valid])

        return torch.cat(predictions).cpu().numpy().astype(
            np.int64, copy=False
        )


from itertools import chain as itertools_chain
