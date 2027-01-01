import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = F.silu(self.reduce(s), inplace=True)
        s = self.expand(s).sigmoid()
        return x * (2.0 * s[:, :, None, None])


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, se=False, drop=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if se else None
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        if self.se is not None:
            z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, variant=0):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        use_se = variant in (1, 3)
        max_drop = (0.0, 0.035, 0.055, 0.025)[variant % 4]

        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                depth = (stage * blocks + j + 1) / (3 * blocks)
                drop = max_drop * depth if j > 0 else 0.0
                layers.append(
                    _WideBlock(
                        cin, cout, stride,
                        se=use_se and stage >= 1,
                        drop=drop,
                    )
                )
                cin = cout

        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SE):
                nn.init.kaiming_normal_(
                    module.reduce.weight, mode="fan_in", nonlinearity="relu"
                )
                nn.init.zeros_(module.expand.weight)
                nn.init.zeros_(module.expand.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114], device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def _geometry(self, images, ops, strengths, variant):
        n = images.shape[0]
        r = torch.rand((5, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        angle = torch.zeros_like(dx)
        shear_x = torch.zeros_like(dx)
        shear_y = torch.zeros_like(dx)
        scale = torch.ones_like(dx)

        for k in range(2):
            op = ops[k]
            s = strengths[k]
            angle = angle + (op == 0) * s * (math.pi / 6.0)
            shear_x = shear_x + (op == 1) * s * 0.30
            shear_y = shear_y + (op == 2) * s * 0.30
            dx = dx + (op == 3) * s * 0.60
            dy = dy + (op == 4) * s * 0.60
            scale = scale + (op == 12) * s * 0.32

        if variant in (1, 2):
            scale = scale * torch.where(
                r[3] < 0.18, 0.88 + 0.20 * r[4], 1.0
            )

        c = torch.cos(angle) * scale
        s = torch.sin(angle) * scale
        xx = self.x * flip
        yy = self.y
        gx = c * xx + (shear_x - s) * yy + dx
        gy = (shear_y + s) * xx + c * yy + dy
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )

    def _color(self, x, op, strength):
        op = op.unsqueeze(1)
        strength = strength.unsqueeze(1)
        magnitude = strength.abs()
        factor = 1.0 + 0.90 * strength

        gray = (x * self.rgb).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)

        x = torch.where(op == 5, x * factor, x)
        x = torch.where(op == 6, center + factor * (x - center), x)
        x = torch.where(op == 7, gray + factor * (x - gray), x)

        threshold = 1.0 - magnitude
        x = torch.where((op == 8) & (x >= threshold), 1.0 - x, x)

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(x * (255.0 / 256.0) * levels) * (
            (256.0 / 255.0) / levels
        )
        x = torch.where(op == 9, posterized, x)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        ac = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        x = torch.where((op == 10) & (high > low), ac, x)

        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(op == 11, x + strength * (x - smooth), x)
        return x.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, images, targets, progress, variant):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        fade = ((1.0 - progress) / 0.13).clamp(0.0, 1.0)
        magnitude = (0.32, 0.36, 0.34, 0.39)[variant % 4]
        magnitude = magnitude * (0.74 + 0.26 * fade)

        ops = torch.randint(0, 16, (2, n, 1, 1), device=self.device)
        rand = torch.rand((4, n, 1, 1), device=self.device)
        strength = (0.55 + 0.90 * rand[:2]) * magnitude
        strength = strength * torch.where(rand[2:] < 0.5, -1.0, 1.0)

        x = self._geometry(x, ops, strength, variant)
        x = self._color(x, ops[0], strength[0])
        x = self._color(x, ops[1], strength[1])

        if variant in (1, 3):
            jitter = torch.randn(
                (n, 3, 1, 1), device=self.device
            ) * 0.018
            x = (x + jitter).clamp_(0.0, 1.0)

        x = (x - self.mean) * self.inv_std

        cutmix_probability = (0.55, 0.60, 0.48, 0.63)[variant % 4] * fade
        mixup_probability = (0.0, 0.055, 0.08, 0.035)[variant % 4] * fade
        cutout_size = (16.0, 14.0, 16.0, 15.0)[variant % 4]

        r = torch.rand((7, n, 1, 1), device=self.device)
        mix = r[0] < cutmix_probability
        mixup = (
            (r[0] >= cutmix_probability)
            & (r[0] < cutmix_probability + mixup_probability)
        )

        size = torch.floor(32.0 * torch.sqrt(r[1]))
        size = torch.where(
            mix, size, cutout_size * (0.62 + 0.38 * fade)
        ).round()
        cx = torch.floor(32.0 * r[2])
        cy = torch.floor(32.0 * r[3])
        left = cx - torch.floor(size * 0.5)
        top = cy - torch.floor(size * 0.5)

        mask = (
            (self.col >= left) & (self.col < left + size)
            & (self.row >= top) & (self.row < top + size)
        )
        mask = mask & (mix | ((r[4] < 0.90) & ~mixup))

        partner = x.roll(n // 2, dims=0)
        partner_y = targets.roll(n // 2, dims=0)
        replacement = partner * mix.unsqueeze(1)
        x = torch.where(mask.unsqueeze(1), replacement, x)

        area = mask.float().mean((1, 2)) * mix.reshape(n)
        if variant != 0:
            alpha = 0.5 * r[5].square() * mixup
            x = x + alpha.unsqueeze(1) * (partner - x)
            area = area + alpha.reshape(n)

        y = targets + area.unsqueeze(1) * (partner_y - targets)
        return x.contiguous(memory_format=torch.channels_last), y


class _EMA:
    def __init__(self, model, classes, width, blocks, variant, device):
        self.model = _WideResNet(classes, width, blocks, variant).to(
            device=device, memory_format=torch.channels_last
        )
        self.model.load_state_dict(model.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()

        self.src = [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
        ]
        self.dst = [
            t.detach() for t in self.model.state_dict().values()
            if t.is_floating_point()
        ]
        self.updates = 0

    @torch.no_grad()
    def update(self, progress):
        self.updates += 1
        weight = max(0.010, 2.0 / (self.updates + 2.0))
        if progress > 0.92:
            weight = max(weight, 0.018)
        torch._foreach_lerp_(self.dst, self.src, weight)


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_model(
        self, images, labels, augment, seed, variant, width, blocks,
        deadline, planned_epochs, first_model
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        batch = min(256 if cuda else 64, len(images))
        nclasses = len(self.classes)

        model = _WideResNet(nclasses, width, blocks, variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        ema = _EMA(
            model, nclasses, width, blocks, variant, self.device
        )

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = 0.1 * batch / 128.0
        weight_decay = (5e-4, 4.5e-4, 5e-4, 4.5e-4)[variant % 4]
        smooth = (0.045, 0.035, 0.04, 0.03)[variant % 4]

        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        nsteps = max(1, len(images) // batch)
        static_idx = torch.empty(
            batch, device=self.device, dtype=torch.long
        )
        progress_tensor = torch.zeros(
            (), device=self.device, dtype=torch.float32
        )

        def forward_backward():
            x, y = augment(
                images[static_idx], labels[static_idx],
                progress_tensor, variant
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float(), y, label_smoothing=smooth
            )
            loss.backward()
            return loss.detach()

        graph = None
        graph_loss = None
        step = 0
        epoch = 0
        epoch_times = []
        target_epochs = planned_epochs
        own_deadline = deadline
        remaining_models = 0
        schedule_progress = 0.0
        progress = 0.0
        warm_epochs = min(5.0, max(1.0, planned_epochs * 0.05))
        typical = 1.0

        while epoch < target_epochs:
            self._synchronize()
            t0 = time.monotonic()
            if t0 >= own_deadline - 3.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:nsteps * batch].view(nsteps, batch)
            finished = True

            for j in range(nsteps):
                if j % 32 == 0:
                    if time.monotonic() >= own_deadline - 3.0:
                        finished = False
                        break

                pos = epoch + j / nsteps
                progress = min(1.0, pos / max(1, target_epochs))
                if pos < warm_epochs:
                    lr = base_lr * (0.05 + 0.95 * pos / warm_epochs)
                else:
                    q = (pos - warm_epochs) / max(
                        1.0, target_epochs - warm_epochs
                    )
                    schedule_progress = max(
                        schedule_progress, min(1.0, q)
                    )
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5
                        * (1.0 + math.cos(math.pi * schedule_progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])
                progress_tensor.fill_(progress)

                if cuda and step == 8:
                    self._synchronize()
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    stream = torch.cuda.current_stream(self.device)
                    with torch.cuda.graph(graph, stream=stream):
                        graph_loss = forward_backward()
                    graph.replay()
                elif graph is not None:
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    graph_loss = forward_backward()

                optimizer.step()
                step += 1
                if step % 4 == 0:
                    ema.update(progress)

            self._synchronize()
            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1

            if not finished:
                break

            if graph_loss is not None and epoch % 10 == 0:
                if not math.isfinite(float(graph_loss.item())):
                    raise FloatingPointError("Non-finite training loss")

            if epoch >= 3:
                typical = float(np.median(epoch_times[-5:]))

            if first_model and epoch == 5:
                typical = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 10.0)
                affordable = int(
                    available / max(0.001, typical * 1.035)
                ) + epoch

                if affordable >= 1110:
                    remaining_models = 3
                elif affordable >= 755:
                    remaining_models = 2
                elif affordable >= 445:
                    remaining_models = 1
                elif affordable >= 365:
                    remaining_models = 1
                else:
                    remaining_models = 0

                if affordable < 445 and remaining_models == 1:
                    share = 0.60
                elif remaining_models == 0:
                    share = 1.0
                else:
                    share = 1.0 / (remaining_models + 1)

                target_epochs = min(
                    460, max(epoch + 1, int(affordable * share))
                )
                own_deadline = min(
                    deadline,
                    now + max(
                        0.0,
                        (available + epoch * typical) * share
                        - epoch * typical
                    ) + 5.0
                )

            if epoch >= 6 and epoch % 4 == 2:
                typical = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 3.0)
                feasible = epoch + int(
                    remaining / max(0.001, typical * 1.02)
                )
                if feasible < target_epochs:
                    target_epochs = max(epoch, feasible)
                elif (
                    epoch < target_epochs * 0.70
                    and feasible > target_epochs + 8
                ):
                    target_epochs = min(460, feasible)

        if step > 0 and step % 4:
            ema.update(progress)

        self._synchronize()
        result = ema.model.eval()
        if cuda:
            result.half()

        if epoch_times:
            typical = float(np.median(epoch_times[-5:]))

        del graph, graph_loss, optimizer, model, ema
        return result, remaining_models, typical, epoch

    def _fit_models(self, images, labels, augment, seed, deadline):
        cuda = self.device.type == "cuda"
        width = 8 if cuda else 2
        blocks = 4 if cuda else 2

        model, remaining, seconds, trained = self._train_model(
            images, labels, augment, seed, 0, width, blocks,
            deadline, 360 if cuda else 8, cuda
        )
        self.models.append(model)
        self._weights.append(1.0)

        if not cuda:
            return

        reference_seconds = seconds
        for k in range(remaining):
            now = time.monotonic()
            slots = remaining - k
            available = deadline - now - 8.0
            if available < max(20.0, 90.0 * reference_seconds):
                break

            allocation = available / slots
            variant = (k + 1) % 4
            width = 8
            blocks = 4
            estimate = reference_seconds

            if allocation / reference_seconds < 190:
                width = 6
                estimate *= 0.72
            if variant in (1, 3):
                estimate *= 1.065

            epochs = min(
                460, max(1, int(allocation / (estimate * 1.035)))
            )

            model, _, measured, completed = self._train_model(
                images, labels, augment,
                int(seed) + 1009 * (k + 1),
                variant, width, blocks,
                min(deadline, now + allocation),
                epochs, False
            )

            if completed >= 70:
                self.models.append(model)
                weight = 1.0 if width == 8 else 0.87
                if completed < 150:
                    weight *= 0.85
                self._weights.append(weight)

            if width == 8:
                reference_seconds = (
                    0.5 * reference_seconds
                    + 0.5 * measured / (1.065 if variant in (1, 3) else 1.0)
                )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self._weights = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        labels = F.one_hot(indices, len(self.classes)).float()

        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for chunk in images.split(1024):
            values = chunk.float().mul_(1.0 / 255.0)
            sums += values.sum((0, 1, 2)).double()
            squares += values.square().sum((0, 1, 2)).double()

        count = len(images) * 32 * 32
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)
        self.inv_std = self.std.reciprocal()
        augment = _Augment(self.device, self.mean, self.std)

        del chunk, values, sums, squares

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._fit_models(
                    images, labels, augment, int(seed), deadline
                )
            stream.synchronize()
        else:
            self._fit_models(images, labels, augment, int(seed), deadline)

        del images, labels, indices, augment

        if cuda:
            torch.cuda.empty_cache()

        self._prepare_inference()
        return self

    def _inference(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.inv_std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")

        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
                padded[:, :, 0:32, 0:32],
                padded[:, :, 0:32, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 2:34],
                F.interpolate(
                    x[:, :, 1:31, 1:31],
                    size=(32, 32),
                    mode="bilinear",
                    align_corners=False,
                ),
            ),
            dim=0
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model, weight in zip(self.models, self._weights):
            logits = model(views).float()
            paired = 0.5 * (logits[:10] + logits[10:])
            score = (
                0.54 * paired[0]
                + 0.075 * paired[1:5].sum(0)
                + 0.025 * paired[5:9].sum(0)
                + 0.06 * paired[9]
            )
            score = score - score.mean()
            scale = score.square().mean().clamp_min(0.25).sqrt()
            score = weight * score / scale.pow(0.35)
            total = score if total is None else total + score

        return total.argmax(dim=0)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return

        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference(self._graph_input)
        stream.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._inference(self._graph_input)

        self._graph.replay()
        self._synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]

        result = np.empty(len(images), dtype=np.int64)

        for i, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self._cache.get(key)

            if cached is not None:
                result[i] = cached
                continue

            tensor = torch.from_numpy(image).unsqueeze(0)
            if self._graph is not None:
                self._graph_input.copy_(tensor)
                self._graph.replay()
                index = int(self._graph_output.item())
            else:
                index = int(self._inference(tensor.to(self.device)).item())

            label = int(self.classes[index])
            result[i] = label

            if len(self._cache) < 32768:
                self._cache[key] = label

        return result
