import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, se):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = _SE(cout) if se else nn.Identity()
        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.silu(self.bn1(self.conv1(x)))
        x = self.se(self.bn2(self.conv2(x)))
        return F.silu(x + residual)


class _ResNet(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        if variant % 2 == 0:
            widths = (64, 128, 256, 512)
            depths = (2, 3, 3, 2)
        else:
            widths = (64, 160, 320, 512)
            depths = (2, 2, 3, 2)

        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )
        layers = []
        cin = widths[0]
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                se = stage >= 2 and (j == depth - 1 or variant % 2 == 1)
                layers.append(_Block(cin, width, stride, se))
                cin = width
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, _Block):
                nn.init.constant_(m.bn2.weight, 0.7)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, batch, mean, std, variant):
        self.device = device
        self.batch = batch
        self.mean = mean
        self.std = std
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32) - 15.5
        self.y = axis.view(1, 32, 1) - 15.5
        self.pixel_x = axis.view(1, 1, 32)
        self.pixel_y = axis.view(1, 32, 1)
        self.gray = torch.tensor(
            (0.299, 0.587, 0.114), device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.strength = torch.ones((), device=device)
        self.mix_prob = torch.full((), 0.35, device=device)
        self.cut_size = torch.full((), 16.0, device=device)

    def __call__(self, images, targets):
        b = self.batch
        r = torch.rand((23, b, 1, 1), device=self.device)
        strength = self.strength

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0

        geom = r[3]
        signed = 2.0 * r[4] - 1.0
        angle = signed * (0.36 * strength) * (geom < 0.19)
        shear_x = signed * (0.27 * strength) * (
            (geom >= 0.19) & (geom < 0.27)
        )
        shear_y = signed * (0.27 * strength) * (
            (geom >= 0.27) & (geom < 0.35)
        )
        dx = dx + signed * (5.0 * strength) * (
            (geom >= 0.35) & (geom < 0.42)
        )
        dy = dy + signed * (5.0 * strength) * (
            (geom >= 0.42) & (geom < 0.49)
        )

        c = torch.cos(angle)
        s = torch.sin(angle)
        xx = self.x * flip
        yy = self.y
        gx = (c * xx + (shear_x - s) * yy + dx) / 16.0
        gy = ((s + shear_y) * xx + c * yy + dy) / 16.0
        grid = torch.stack((gx, gy), dim=-1)

        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )

        op = r[5].unsqueeze(1)
        magnitude = (r[6].unsqueeze(1) * 2.0 - 1.0) * strength
        gray = (x * self.gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        color = x + 0.85 * magnitude * (x - gray)
        contrast = x + 0.80 * magnitude * (x - avg)
        brightness = x * (1.0 + 0.65 * magnitude)
        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        solar = torch.where(
            x > (0.35 + 0.5 * r[7].unsqueeze(1)), 1.0 - x, x
        )
        poster = torch.round(x * 31.0) * (1.0 / 31.0)

        out = torch.where(op < 0.155, color, x)
        out = torch.where((op >= 0.155) & (op < 0.29), contrast, out)
        out = torch.where((op >= 0.29) & (op < 0.42), brightness, out)
        out = torch.where((op >= 0.42) & (op < 0.535), auto, out)
        out = torch.where((op >= 0.535) & (op < 0.59), solar, out)
        out = torch.where((op >= 0.59) & (op < 0.625), poster, out)
        out = torch.where((op >= 0.625) & (op < 0.645), 1.0 - x, out)
        out = torch.where((op >= 0.645) & (op < 0.68), gray, out)

        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        sharp = x + (1.2 * magnitude) * (x - blur)
        out = torch.where((op >= 0.68) & (op < 0.79), sharp, out)
        out = torch.where(r[8].unsqueeze(1) < strength, out, x)
        out = out.clamp_(0.0, 1.0)
        out = (out - self.mean) / self.std

        use_mix = r[9] < self.mix_prob
        side = torch.sqrt(r[10]) * 32.0
        cx = torch.floor(r[11] * 32.0)
        cy = torch.floor(r[12] * 32.0)
        mix_mask = (
            (torch.abs(self.pixel_x - cx) < side * 0.5)
            & (torch.abs(self.pixel_y - cy) < side * 0.5)
            & use_mix
        )

        cut_cx = torch.floor(r[13] * 32.0)
        cut_cy = torch.floor(r[14] * 32.0)
        cut_side = self.cut_size * (0.8 + 0.4 * r[15])
        cut_mask = (
            (torch.abs(self.pixel_x - cut_cx) < cut_side * 0.5)
            & (torch.abs(self.pixel_y - cut_cy) < cut_side * 0.5)
            & (~use_mix)
            & (r[16] < 0.95)
        )

        other = torch.roll(out, shifts=b // 2, dims=0)
        out = torch.where(mix_mask.unsqueeze(1), other, out)
        out = out.masked_fill(cut_mask.unsqueeze(1), 0.0)
        fraction = mix_mask.float().mean((1, 2)).unsqueeze(1)
        targets = targets + fraction * (
            torch.roll(targets, shifts=b // 2, dims=0) - targets
        )

        return out.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        self.weights = []
        self._graph = None
        self._input = None
        self._output = None

    def _make_model(self, variant):
        return _ResNet(len(self.classes), variant).to(
            device=self.device, memory_format=torch.channels_last
        )

    def _train_one(self, images, targets, variant, deadline, desired_epochs):
        device = self.device
        cuda = device.type == "cuda"
        batch = 256 if cuda else 128
        n = len(images)
        steps = (n + batch - 1) // batch
        total_examples = steps * batch
        model = self._make_model(variant)
        model.train()
        ema = self._make_model(variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        peak_lr = 0.16 if cuda else 0.10
        if variant % 2:
            peak_lr *= 0.9
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr / 10.0,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        aug = _Augment(device, batch, self.mean, self.std, variant)
        model_values = [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
        ]
        ema_values = [
            t.detach() for t in ema.state_dict().values()
            if t.is_floating_point()
        ]

        static_indices = torch.empty(batch, dtype=torch.long, device=device)
        graph = None
        completed = 0
        epoch = 0
        progress = 0.0
        epoch_seconds = None
        previous_time = time.monotonic()
        begin = previous_time
        smoothing = 0.055 if variant % 2 == 0 else 0.04
        base_mix = 0.34 if variant % 2 == 0 else 0.45

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = aug(
                images.index_select(0, static_indices),
                targets.index_select(0, static_indices),
            )
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=cuda
            ):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=smoothing)
            loss.backward()
            return loss

        while epoch < desired_epochs and progress < 1.0:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 1.0:
                break

            if epoch_seconds is None:
                increment = 1.0 / desired_epochs
            else:
                if remaining < epoch_seconds * 1.08:
                    break
                affordable = max(1, int(remaining / (epoch_seconds * 1.025)))
                epochs_left = min(desired_epochs - epoch, affordable)
                increment = (1.0 - progress) / max(1, epochs_left)

            midpoint = min(1.0, progress + 0.5 * increment)
            warm = min(1.0, (epoch + 1) / 7.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * midpoint))
            lr = peak_lr * (0.004 + 0.996 * cosine) * warm
            for group in optimizer.param_groups:
                group["lr"] = lr

            tail = max(0.0, min(1.0, (1.0 - midpoint) / 0.13))
            aug.strength.fill_(0.55 + 0.45 * tail)
            aug.mix_prob.fill_(base_mix * tail)
            aug.cut_size.fill_(8.0 + 8.0 * tail)

            order = torch.randperm(n, device=device)
            if total_examples != n:
                extra = total_examples - n
                if extra <= n:
                    order = torch.cat((order, order[:extra]))
                else:
                    order = order.repeat((total_examples + n - 1) // n)
                    order = order[:total_examples]
            order = order.view(steps, batch)

            interrupted = False
            for k in range(steps):
                static_indices.copy_(order[k])
                if cuda and completed == 8:
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.graph(graph):
                        captured_loss = forward_backward()

                if graph is None:
                    loss = forward_backward()
                else:
                    graph.replay()
                    loss = captured_loss

                optimizer.step()
                completed += 1

                if completed % 4 == 0:
                    with torch.no_grad():
                        if completed <= 200:
                            rate = 0.12
                        else:
                            rate = max(0.012, 4.0 / (completed + 1.0))
                        torch._foreach_lerp_(ema_values, model_values, rate)

                if k % 40 == 39 and (
                    epoch_seconds is None or deadline - time.monotonic() < 45.0
                ):
                    if cuda:
                        torch.cuda.synchronize(device)
                    if time.monotonic() >= deadline - 1.0:
                        interrupted = True
                        break

            if cuda:
                torch.cuda.synchronize(device)
            end = time.monotonic()
            duration = end - previous_time
            previous_time = end

            if interrupted:
                break

            if epoch == 0:
                epoch_seconds = duration
            elif epoch == 1:
                epoch_seconds = duration
            else:
                epoch_seconds = 0.8 * epoch_seconds + 0.2 * duration

            epoch += 1
            progress = min(1.0, progress + increment)

            if epoch % 10 == 0 or epoch == 1:
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise FloatingPointError("Non-finite training loss")
                print(
                    "model", variant + 1,
                    "epoch", epoch,
                    "progress", round(progress, 4),
                    "loss", round(loss_value, 4),
                    "elapsed", round(end - self._start, 1),
                    flush=True,
                )

        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - begin
        del graph, optimizer, model, model_values, ema_values
        ema.eval()
        return ema, epoch, progress, elapsed, epoch_seconds

    def fit(self, X_train, y_train, seed):
        self._start = time.monotonic()
        deadline = self._start + 4090.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        targets = F.one_hot(labels, num_classes=len(self.classes)).float()
        self.mean = torch.tensor(
            (0.4914, 0.4822, 0.4465),
            device=self.device, dtype=torch.float32,
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            (0.2470, 0.2435, 0.2616),
            device=self.device, dtype=torch.float32,
        ).view(1, 3, 1, 1)

        self.models = []
        self.weights = []
        self._graph = None
        self._input = None
        self._output = None

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
        else:
            stream = None

        def train_models():
            reference_seconds = None
            for variant in range(4):
                remaining = deadline - time.monotonic()
                if variant == 0:
                    epochs = 300
                else:
                    estimate = reference_seconds * (
                        1.3 if variant % 2 else 1.0
                    )
                    affordable = int((remaining - 12.0) / (estimate * 1.05))
                    if affordable < 150:
                        break
                    epochs = min(300, affordable)

                torch.manual_seed(int(seed) + 104729 * variant)
                net, done, progress, elapsed, epoch_time = self._train_one(
                    images, targets, variant, deadline, epochs
                )
                if variant == 0 or (done >= 120 and progress > 0.9):
                    self.models.append(net)
                    self.weights.append(
                        1.0 if variant == 0 else min(1.0, done / 240.0)
                    )
                else:
                    del net
                    break

                if variant == 0:
                    reference_seconds = (
                        epoch_time if epoch_time is not None
                        else elapsed / max(done, 1)
                    )
                if progress < 0.99 or time.monotonic() >= deadline - 15.0:
                    break

        if cuda:
            with torch.cuda.stream(stream):
                train_models()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
        else:
            train_models()

        del images, labels, targets
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]

        for model in self.models:
            model.eval()
            model.requires_grad_(False)
            if cuda:
                model.to(dtype=torch.float16)

        self._prepare_inference()
        return self

    def _infer(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        if self.device.type == "cuda":
            views = views.half()
        views = views.contiguous(memory_format=torch.channels_last)

        result = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float()
            logits = logits.view(2, 5, len(images), -1).mean(0)
            logits = logits[0] * 0.5 + logits[1:].mean(0) * 0.5
            if result is None:
                result = logits * weight
            else:
                result = result + logits * weight
        return result.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._output = self._infer(self._input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._output = self._infer(self._input)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            if len(X) == 1:
                self._input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
                self._graph.replay()
                index = int(self._output.item())
                return self.classes[index:index + 1].copy()

            images = torch.as_tensor(
                np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
            )
            indices = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self._input.copy_(images[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._output)
            return self.classes[indices.cpu().numpy()]

        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        indices = torch.cat(
            [self._infer(images[i:i + 1]) for i in range(len(images))]
        )
        return self.classes[indices.cpu().numpy()]
