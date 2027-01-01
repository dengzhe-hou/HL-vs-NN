import math
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        z = x.mean((2, 3))
        z = self.fc2(F.silu(self.fc1(z)))
        return x * (2.0 * torch.sigmoid(z))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout)
        self.drop = drop
        if stride != 1:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif cin != cout:
            self.shortcut = nn.Conv2d(cin, cout, 1, bias=False)
        else:
            self.shortcut = None

    def forward(self, x):
        z = F.relu(self.bn1(x), inplace=True)
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.relu(self.bn2(z), inplace=True))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return skip + z


class _Network(nn.Module):
    def __init__(self, nclasses, wide=False):
        super().__init__()
        widths = (96, 192, 384, 768)
        depths = (3, 3, 4, 2) if not wide else (3, 4, 4, 2)
        self.stem = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        blocks = []
        cin = widths[0]
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.10 * len(blocks) / (total - 1)
                blocks.append(_Block(cin, cout, stride, drop))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, nclasses)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.relu(self.bn(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, batch):
        self.device = device
        self.batch = batch
        axis = torch.arange(32, dtype=torch.float32, device=device)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.cx = self.x - 15.5
        self.cy = self.y - 15.5
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=device
        ).view(1, 3, 1, 1)
        self.strength = torch.ones((), device=device)
        self.mix_strength = torch.ones((), device=device)

    def __call__(self, images, labels):
        n = self.batch
        r = torch.rand((30, n, 1, 1), device=self.device)
        strength = self.strength

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9.0).floor() - 4.0
        dy = (r[2] * 9.0).floor() - 4.0
        op = (r[3] * 8.0).floor()
        mag = (0.25 + 0.75 * r[4]) * strength
        signed = torch.where(r[5] < 0.5, -mag, mag)
        angle = (op == 0) * signed * 0.39
        shear_x = (op == 1) * signed * 0.25
        shear_y = (op == 2) * signed * 0.25
        dx = dx + (op == 3) * signed * 5.0
        dy = dy + (op == 4) * signed * 5.0
        scale = 1.0 + (op == 5) * signed * 0.15
        c = torch.cos(angle) * scale
        s = torch.sin(angle) * scale
        gx = (c * self.cx + (shear_x - s) * self.cy) * flip + dx
        gy = (s + shear_y) * self.cx + c * self.cy + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 16.0)
        x = F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

        op = (r[6] * 11.0).floor().unsqueeze(1)
        mag = ((0.25 + 0.75 * r[7]) * strength).unsqueeze(1)
        signed = torch.where(r[8].unsqueeze(1) < 0.5, -mag, mag)
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        center = gray.mean((2, 3), keepdim=True)
        x = torch.where(op == 0, x * (1.0 + signed * 0.65), x)
        x = torch.where(op == 1, x + (x - center) * signed * 0.75, x)
        x = torch.where(op == 2, x + (x - gray) * signed * 0.90, x)
        blurred = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(op == 3, x + (x - blurred) * signed * 1.6, x)
        threshold = 1.0 - 0.48 * mag
        solarized = torch.where(x >= threshold, 1.0 - x, x)
        x = torch.where(op == 4, solarized, x)
        levels = torch.exp2(8.0 - torch.round(4.0 * mag))
        posterized = torch.floor(x * 255.0 * (levels / 256.0))
        posterized = posterized * (256.0 / 255.0) / levels
        x = torch.where(op == 5, posterized, x)
        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.05)
        x = torch.where(op == 6, x + (auto - x) * mag, x)
        x = torch.where(op == 7, x + signed * 0.18, x)

        jitter = (r[9].unsqueeze(1) - 0.5) * 0.18 * strength
        x = (x + jitter).clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std

        mix = self.mix_strength
        choice = r[10]
        use_cutmix = choice < 0.52 * mix
        use_mixup = (choice >= 0.52 * mix) & (choice < 0.66 * mix)
        side = torch.sqrt(r[11]) * 32.0
        center_x = (r[12] * 32.0).floor()
        center_y = (r[13] * 32.0).floor()
        left = (center_x - side * 0.5).round()
        top = (center_y - side * 0.5).round()
        right = (center_x + side * 0.5).round()
        bottom = (center_y + side * 0.5).round()
        cut = (
            (self.x >= left)
            & (self.x < right)
            & (self.y >= top)
            & (self.y < bottom)
            & use_cutmix
        )
        mix_lam = 0.5 * r[14].square()
        mix_lam = torch.where(use_mixup, mix_lam, 0.0)
        amount = torch.where(cut, 1.0, mix_lam)
        other = torch.roll(x, shifts=n // 2, dims=0)
        x = torch.lerp(x, other, amount.unsqueeze(1))
        weight = amount.mean((1, 2)).unsqueeze(1)
        labels = torch.lerp(
            labels, torch.roll(labels, shifts=n // 2, dims=0), weight
        )

        erase_side = (8.0 + 9.0 * r[15]) * (0.55 + 0.45 * strength)
        ex = (r[16] * 32.0).floor()
        ey = (r[17] * 32.0).floor()
        erase_prob = torch.where(use_cutmix | use_mixup, 0.12, 0.82)
        erase = (
            ((self.x - ex).abs() < erase_side * 0.5)
            & ((self.y - ey).abs() < erase_side * 0.5)
            & (r[18] < erase_prob * strength)
        )
        x = x.masked_fill(erase.unsqueeze(1), 0.0)
        return x.contiguous(memory_format=torch.channels_last), labels


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.models = []
        self.batch = 320
        self._infer_graph = None

    def _train_one(self, images, targets, deadline, first, max_epochs):
        device = self.device
        cuda = device.type == "cuda"
        batch = self.batch
        n = images.shape[0]
        steps = (n + batch - 1) // batch
        net = _Network(len(self.classes), wide=not first)
        net = net.to(device=device, memory_format=torch.channels_last)
        net.train()
        ema = _Network(len(self.classes), wide=not first)
        ema = ema.to(device=device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay = []
        no_decay = []
        for p in net.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)
        base_lr = 0.20 * batch / 320.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr * 0.03,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )
        ema_params = list(ema.parameters())
        live_params = [p.detach() for p in net.parameters()]
        ema_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]
        live_buffers = [
            b.detach() for b in net.buffers() if b.is_floating_point()
        ]
        aug = _Augment(device, batch)
        static_indices = torch.arange(batch, device=device) % n
        use_bf16 = cuda and torch.cuda.is_bf16_supported()
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x = torch.index_select(images, 0, static_indices)
            t = torch.index_select(targets, 0, static_indices)
            x, t = aug(x, t)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits = net(x)
                loss = -(t * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()

        if cuda:
            for _ in range(5):
                static_indices.copy_(
                    torch.randint(n, (batch,), device=device)
                )
                forward_backward()
                optimizer.step()
            torch.cuda.synchronize(device)
            optimizer.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=torch.cuda.current_stream(device)
            ):
                forward_backward()
            torch.cuda.synchronize(device)
            ema.load_state_dict(net.state_dict())

        start = time.monotonic()
        epoch_times = []
        estimated_epoch = None
        target_epochs = max_epochs
        epoch = 0
        updates = 0
        last_progress = 0.0
        allocated_deadline = deadline
        split_decided = not first
        while epoch < target_epochs:
            now = time.monotonic()
            if now >= allocated_deadline:
                break
            if estimated_epoch is not None:
                remaining = allocated_deadline - now
                if remaining < max(1.0, estimated_epoch * 1.08):
                    break
                possible = epoch + max(
                    1, int(remaining / (estimated_epoch * 1.015))
                )
                target_epochs = min(max_epochs, possible)
                if epoch >= 8 and not split_decided:
                    split_decided = True
                    if possible >= 620:
                        allocated_deadline = start + (deadline - start) * 0.49
                        target_epochs = min(
                            max_epochs,
                            epoch + max(
                                1,
                                int(
                                    (allocated_deadline - now)
                                    / (estimated_epoch * 1.015)
                                ),
                            ),
                        )
            progress = max(
                last_progress,
                epoch / max(1, target_epochs - 1),
            )
            progress = min(progress, 1.0)
            last_progress = progress
            warmup = min(8, max(1, int(target_epochs * 0.06)))
            if epoch < warmup:
                lr = base_lr * (0.06 + 0.94 * (epoch + 1) / warmup)
            else:
                p = (progress - warmup / max(1, target_epochs)) / max(
                    1e-6, 1.0 - warmup / max(1, target_epochs)
                )
                p = min(1.0, max(0.0, p))
                lr = base_lr * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * p))
                )
            for group in optimizer.param_groups:
                group["lr"] = lr

            fade = max(0.0, min(1.0, (1.0 - progress) / 0.12))
            aug.strength.fill_(0.55 + 0.45 * fade)
            aug.mix_strength.fill_(fade)
            order = torch.randperm(n, device=device)
            needed = steps * batch - n
            if needed:
                order = torch.cat(
                    (
                        order,
                        torch.randint(n, (needed,), device=device),
                    )
                )
            order = order.view(steps, batch)
            epoch_start = time.monotonic()
            interrupted = False
            for step in range(steps):
                static_indices.copy_(order[step])
                if graph is None:
                    forward_backward()
                else:
                    graph.replay()
                optimizer.step()
                updates += 1
                if updates % 4 == 0:
                    ema_rate = min(
                        0.9965,
                        (1.0 + updates) / (12.0 + updates),
                    )
                    alpha = 1.0 - ema_rate ** 4
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, live_params, alpha)
                        torch._foreach_lerp_(ema_buffers, live_buffers, alpha)
                if step % 32 == 31:
                    if cuda:
                        torch.cuda.current_stream(device).synchronize()
                    if time.monotonic() >= allocated_deadline:
                        interrupted = True
                        break
            if cuda:
                torch.cuda.current_stream(device).synchronize()
            elapsed = time.monotonic() - epoch_start
            if interrupted:
                break
            epoch += 1
            epoch_times.append(elapsed)
            if len(epoch_times) > 12:
                epoch_times.pop(0)
            if len(epoch_times) >= 2:
                recent = sorted(epoch_times[-8:])
                middle = recent[len(recent) // 2]
                estimated_epoch = 0.65 * middle + 0.35 * (
                    sum(recent) / len(recent)
                )
            if epoch >= max_epochs:
                break

        if updates < 4:
            ema.load_state_dict(net.state_dict())
        ema.eval()
        if cuda:
            torch.cuda.synchronize(device)
        del graph, optimizer, net, live_params, live_buffers
        return ema, epoch, estimated_epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4135.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.set_device(self.device if self.device.index is not None else 0)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.models = []
        self._infer_graph = None
        nclasses = len(self.classes)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous()
        label_tensor = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        targets = F.one_hot(label_tensor, nclasses).float()
        targets = targets.mul_(0.96).add_(0.04 / nclasses)

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                model, epochs, epoch_time = self._train_one(
                    images, targets, deadline, True, 480
                )
                self.models.append(model)
                remaining = deadline - time.monotonic()
                if (
                    epoch_time is not None
                    and epochs >= 200
                    and remaining > epoch_time * 225.0
                ):
                    torch.manual_seed(int(seed) + 104729)
                    model2, epochs2, _ = self._train_one(
                        images, targets, deadline, False, 480
                    )
                    if epochs2 >= 100:
                        self.models.append(model2)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
        else:
            model, _, _ = self._train_one(
                images, targets, deadline, True, 200
            )
            self.models.append(model)

        del images, targets, label_tensor
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self._weights = torch.tensor(
            [0.30, 0.30, 0.05, 0.05, 0.05, 0.05,
             0.05, 0.05, 0.05, 0.05],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 10, 1)
        self._half = cuda
        for model in self.models:
            model.eval()
            model.requires_grad_(False)
            if cuda:
                model.half()
        if cuda:
            self._prepare_inference()
        return self

    def _evaluate(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [
            x,
            pad[:, :, 0:32, 2:34],
            pad[:, :, 4:36, 2:34],
            pad[:, :, 2:34, 0:32],
            pad[:, :, 2:34, 4:36],
        ]
        v = torch.stack(views, dim=1)
        v = torch.stack((v, v.flip(-1)), dim=2)
        v = v.reshape(n * 10, 3, 32, 32)
        v = v.contiguous(memory_format=torch.channels_last)
        if self._half:
            v = v.half()
        result = None
        for model in self.models:
            logits = model(v).float().reshape(n, 10, -1)
            logits = (logits * self._weights).sum(dim=1)
            result = logits if result is None else result + logits
        return result.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._infer_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._evaluate(self._infer_input)
            stream.synchronize()
            self._infer_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._infer_graph, stream=stream):
                self._infer_output = self._evaluate(self._infer_input)
            self._infer_graph.replay()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._infer_graph is not None:
            if n == 1:
                self._infer_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X)),
                    non_blocking=True,
                )
                self._infer_graph.replay()
                index = self._infer_output.item()
                return self.classes[index:index + 1].copy()
            indices = torch.empty(
                n, device=self.device, dtype=torch.long
            )
            for start in range(0, n, 512):
                part = torch.as_tensor(
                    np.ascontiguousarray(X[start:start + 512]),
                    device=self.device,
                )
                for j in range(len(part)):
                    self._infer_input.copy_(part[j:j + 1])
                    self._infer_graph.replay()
                    indices[start + j:start + j + 1].copy_(self._infer_output)
            return self.classes[indices.cpu().numpy()]
        outputs = []
        for start in range(0, n, 32):
            part = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 32]),
                device=self.device,
            )
            outputs.append(self._evaluate(part).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
