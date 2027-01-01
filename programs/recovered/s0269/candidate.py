import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        return z + residual


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4):
        super().__init__()
        channels = [16, 16 * width, 32 * width, 64 * width]
        self.stem = nn.Conv2d(3, channels[0], 3, 1, 1, bias=False)
        layers = []
        for stage in range(3):
            for j in range(blocks):
                cin = channels[stage] if j == 0 else channels[stage + 1]
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(_WideBlock(cin, channels[stage + 1], stride))
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(channels[-1])
        self.head = nn.Linear(channels[-1], classes)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean(dim=(2, 3)))


class _Augment:
    def __init__(self, images, device, batch, mean, std):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()
        self.images = F.pad(
            images.permute(0, 3, 1, 2).float(),
            (4, 4, 4, 4),
            mode="reflect"
        ).byte().permute(0, 2, 3, 1).contiguous()

        axis = torch.arange(32, device=device)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.xf = self.x.float() - 15.5
        self.yf = self.y.float() - 15.5
        self.batch_ids = torch.arange(batch, device=device)
        self.hist_bins = torch.arange(
            256, device=device, dtype=torch.int32
        ).view(1, 1, 256)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

    def _equalize(self, x):
        n = x.shape[0]
        values = x.reshape(n, 1024, 3).transpose(1, 2).long()
        hist = torch.zeros(
            (n, 3, 256), device=self.device, dtype=torch.int32
        )
        hist.scatter_add_(
            2, values, torch.ones_like(values, dtype=torch.int32)
        )
        highest = torch.where(
            hist > 0, self.hist_bins, 0
        ).amax(dim=2, keepdim=True).long()
        step = (1024 - hist.gather(2, highest)) // 255
        cumulative = torch.cumsum(hist, dim=2, dtype=torch.int32) - hist
        lut = ((cumulative + step // 2) // step.clamp_min(1)).clamp_(0, 255)
        lut = torch.where(step > 0, lut, self.hist_bins)
        return lut.gather(2, values).transpose(1, 2).reshape(
            n, 32, 32, 3
        ).float()

    def __call__(self, ids, labels, progress, variant):
        n = ids.numel()
        device = self.device
        randoms = torch.rand((15, n, 1, 1), device=device)
        finish = min(1.0, max(0.0, (progress - 0.86) / 0.14))

        op = (randoms[0] * 15).long()
        op = torch.where(randoms[1] < 1.0 - 0.35 * finish, op, 0)
        mag = randoms[2]
        signed = torch.where(randoms[3] < 0.5, -mag, mag)

        if variant % 2 == 0:
            angle_limit = math.pi / 4
            shear_limit = 0.45
            shift_limit = 10.0
            color_limit = 0.9
        else:
            angle_limit = math.pi / 6
            shear_limit = 0.35
            shift_limit = 12.0
            color_limit = 0.85

        angle = (op == 1) * signed * angle_limit
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        sx = (op == 2) * signed * shear_limit
        sy = (op == 3) * signed * shear_limit
        tx = (op == 4) * signed * shift_limit
        ty = (op == 5) * signed * shift_limit

        xx = torch.where(randoms[4] < 0.5, -self.xf, self.xf)
        yy = self.yf
        ox = (randoms[5] * 9).floor()
        oy = (randoms[6] * 9).floor()

        cols = (
            cosine * xx + (sx - sine) * yy + tx + 15.5 + ox
        ).round().long()
        rows = (
            (sy + sine) * xx + cosine * yy + ty + 15.5 + oy
        ).round().long()

        valid = (
            (rows >= 0) & (rows < 40) & (cols >= 0) & (cols < 40)
        )
        pixels = self.images[
            ids[:, None, None], rows.clamp_(0, 39), cols.clamp_(0, 39)
        ]
        x = pixels.float()
        x = torch.where(valid.unsqueeze(-1), x, self.mean)

        op = op.unsqueeze(-1)
        signed = signed.unsqueeze(-1)
        mag = mag.unsqueeze(-1)
        factor = 1.0 + color_limit * signed

        gray = (x * self.gray_weights).sum(dim=3, keepdim=True)
        color = gray + factor * (x - gray)
        x = torch.where(op == 6, color, x)

        graymean = gray.mean(dim=(1, 2), keepdim=True)
        x = torch.where(op == 7, graymean + factor * (x - graymean), x)
        x = torch.where(op == 8, x * factor, x)

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False
        ).permute(0, 2, 3, 1)
        smooth = (9.0 * smooth + 4.0 * x) / 13.0
        x = torch.where(op == 9, smooth + factor * (x - smooth), x)

        low = x.amin(dim=(1, 2), keepdim=True)
        high = x.amax(dim=(1, 2), keepdim=True)
        auto = (x - low) * (255.0 / (high - low).clamp_min(1.0))
        x = torch.where((op == 10) & (high > low), auto, x)

        threshold = 256.0 * (1.0 - mag)
        x = torch.where((op == 11) & (x >= threshold), 255.0 - x, x)

        scale = torch.exp2((mag * 5.0).round())
        x = torch.where(op == 12, (x / scale).floor() * scale, x)
        x = torch.where(op == 13, 255.0 - x, x)
        x = x.clamp_(0, 255)

        equalized = self._equalize(x)
        x = torch.where(op == 14, equalized, x)
        x = (x - self.mean) * self.invstd

        cutmix_prob = (0.42 if variant % 2 == 0 else 0.30) * (
            1.0 - finish
        )
        mix = randoms[7] < cutmix_prob
        mix_side = (32.0 * randoms[8].sqrt()).round().long()
        cutout_side = int(round(16.0 - 4.0 * finish))
        side = torch.where(mix, mix_side, cutout_side)

        center_x = (32 * randoms[9]).long()
        center_y = (32 * randoms[10]).long()
        x0 = center_x - side // 2
        y0 = center_y - side // 2
        mask = (
            (self.x >= x0) & (self.x < x0 + side)
            & (self.y >= y0) & (self.y < y0 + side)
        )

        partner = torch.roll(self.batch_ids[:n], shifts=n // 2)
        replacement = torch.where(mix.unsqueeze(-1), x[partner], 0.0)
        x = torch.where(mask.unsqueeze(-1), replacement, x)

        fraction = mask.float().mean(dim=(1, 2)) * mix.reshape(n)
        target = labels[ids]
        target = target + fraction[:, None] * (target[partner] - target)

        return x.permute(0, 3, 1, 2), target


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._graph = None
        self._static_input = None
        self._static_output = None

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _new_model(self):
        return _WideResNet(
            len(self.classes), width=8, blocks=4
        ).to(device=self.device, memory_format=torch.channels_last)

    @staticmethod
    @torch.no_grad()
    def _update_ema(averages, current, decay):
        torch._foreach_lerp_(averages, current, 1.0 - decay)

    def _train_model(
        self, augment, labels, n, batch, variant, global_deadline,
        model_count, epoch_estimate
    ):
        device = self.device
        cuda = device.type == "cuda"
        model = self._new_model().train()
        ema = self._new_model().eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

        current = [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
        ]
        averages = [
            t for t in ema.state_dict().values()
            if t.is_floating_point()
        ]

        decay_params = []
        other_params = []
        for p in model.parameters():
            if p.ndim > 1:
                decay_params.append(p)
            else:
                other_params.append(p)

        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0}
            ],
            lr=0.02,
            momentum=0.9,
            nesterov=True,
            fused=cuda
        )

        base_lr = 0.1 * batch / 128.0
        steps = n // batch
        epoch = 0
        updates = 0
        progress = 0.0
        durations = []
        self._synchronize()
        beginning = time.monotonic()

        if model_count is None:
            deadline = global_deadline
        else:
            deadline = beginning + (
                global_deadline - beginning
            ) / max(1, model_count - variant)

        while epoch < 500:
            now = time.monotonic()
            if epoch > 0 and now >= deadline:
                break

            if epoch_estimate is None:
                expected_epochs = 300.0
            else:
                remaining = max(0.0, deadline - now)
                expected_epochs = min(
                    500.0, epoch + remaining / max(epoch_estimate, 0.001)
                )

            if epoch >= 4:
                remaining_epochs = max(1.0, expected_epochs - epoch)
                increment = (1.0 - progress) / remaining_epochs
            else:
                increment = 1.0 / max(10.0, expected_epochs)

            order = torch.randperm(n, device=device)[:steps * batch]
            order = order.view(steps, batch)
            epoch_start = time.monotonic()
            interrupted = False

            for step, ids in enumerate(order.unbind(0)):
                phase = min(1.0, progress + increment * step / steps)
                warmup = min(1.0, (epoch + (step + 1) / steps) / 5.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * phase))
                lr = base_lr * (0.01 + 0.99 * warmup) * (
                    0.002 + 0.998 * cosine
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, targets = augment(ids, labels, phase, variant)
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                    cache_enabled=False
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits.float(), targets)

                loss.backward()
                optimizer.step()
                updates += 1

                if updates % 4 == 0:
                    decay = min(
                        0.998 ** 4,
                        (1.0 + updates / 4.0) / (10.0 + updates / 4.0)
                    )
                    self._update_ema(averages, current, decay)

                if (step + 1) % 32 == 0:
                    if time.monotonic() >= global_deadline - 2.0:
                        self._synchronize()
                        interrupted = True
                        break

            self._synchronize()
            elapsed = time.monotonic() - epoch_start
            epoch += 1

            if interrupted:
                break

            durations.append(elapsed)
            if len(durations) >= 2:
                recent = durations[max(1, len(durations) - 8):]
                measured = float(np.median(recent))
                if epoch_estimate is None or epoch <= 4:
                    epoch_estimate = measured
                else:
                    epoch_estimate = 0.8 * epoch_estimate + 0.2 * measured

            if epoch == 4 and model_count is None:
                available_epochs = (
                    (global_deadline - time.monotonic())
                    / max(epoch_estimate, 0.001)
                )
                if available_epochs >= 750:
                    model_count = 3
                elif available_epochs >= 440:
                    model_count = 2
                else:
                    model_count = 1

                deadline = beginning + (
                    global_deadline - beginning
                ) / model_count
                planned_epochs = min(
                    500.0,
                    (deadline - beginning) / max(epoch_estimate, 0.001)
                )
                progress = min(0.20, epoch / max(1.0, planned_epochs))
            else:
                progress = min(1.0, progress + increment)

            now = time.monotonic()
            if epoch_estimate is not None:
                if now + 1.03 * epoch_estimate >= deadline:
                    break
            if progress >= 0.99999:
                break

        if model_count is None:
            model_count = 1

        if updates < 4:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        if cuda:
            ema.half()
        self.models.append(ema)
        return model_count, epoch_estimate

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        global_deadline = start + 4130.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))

        self.models = []
        self._graph = None
        self._static_input = None
        self._static_output = None

        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device
        )
        n = images.shape[0]
        batch = min(256 if cuda else 64, n)

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465],
            device=self.device, dtype=torch.float32
        ).view(1, 1, 1, 3) * 255.0
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616],
            device=self.device, dtype=torch.float32
        ).view(1, 1, 1, 3) * 255.0

        encoded = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        labels = F.one_hot(encoded, len(self.classes)).float()
        labels = labels * 0.95 + 0.05 / len(self.classes)

        augment = _Augment(
            images, self.device, batch, self.mean, self.std
        )
        del images

        model_count = None
        epoch_estimate = None
        variant = 0

        while model_count is None or variant < model_count:
            if variant > 0:
                remaining = global_deadline - time.monotonic()
                if remaining < max(30.0, 100.0 * epoch_estimate):
                    break
                torch.manual_seed(int(seed) + 1009 * variant)

            model_count, epoch_estimate = self._train_model(
                augment, labels, n, batch, variant,
                global_deadline, model_count, epoch_estimate
            )
            variant += 1

        del augment, labels, encoded
        self._synchronize()

        self._invstd = self.std.reciprocal()
        self._prepare_inference()
        return self

    def _forward_views(self, images):
        n = images.shape[0]
        x = (images.float() - self.mean) * self._invstd
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.stack(
            [
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34]
            ],
            dim=1
        )
        views = torch.cat((views, views.flip(4)), dim=1)
        views = views.reshape(n * 10, 3, 32, 32)
        views = views.contiguous(memory_format=torch.channels_last)

        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model in self.models:
            logits = model(views).float().reshape(n, 10, -1)
            center = (logits[:, 0] + logits[:, 5]) * 0.5
            shifted = (
                logits[:, 1:5].sum(dim=1)
                + logits[:, 6:10].sum(dim=1)
            ) * 0.125
            scores = center * 0.55 + shifted * 0.45
            total = scores if total is None else total + scores

        return total.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return

        self._static_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._forward_views(self._static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._static_output = self._forward_views(self._static_input)

        self._graph.replay()
        self._synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            if n == 1:
                self._static_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X))
                )
                self._graph.replay()
                return self.classes[self._static_output.cpu().numpy()]

            results = []
            for start in range(0, n, 512):
                images = torch.as_tensor(
                    np.ascontiguousarray(X[start:start + 512]),
                    device=self.device, dtype=torch.uint8
                )
                indices = torch.empty(
                    len(images), device=self.device, dtype=torch.long
                )
                for j in range(len(images)):
                    self._static_input.copy_(images[j:j + 1])
                    self._graph.replay()
                    indices[j:j + 1].copy_(self._static_output)
                results.append(indices.cpu().numpy())
            return self.classes[np.concatenate(results)]

        results = []
        for start in range(0, n, 32):
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 32]),
                device=self.device, dtype=torch.uint8
            )
            results.append(self._forward_views(images).cpu().numpy())
        return self.classes[np.concatenate(results)]
