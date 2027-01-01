import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep)
            z = z * (mask / keep)
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        blocks = []
        cin = 32
        for stage, cout in enumerate((128, 256, 512)):
            for j in range(4):
                stride = 2 if stage > 0 and j == 0 else 1
                blocks.append(_Block(cin, cout, stride, 0.08 * len(blocks) / 11))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean((2, 3)))


class _Augment:
    policies = (
        (("invert", 0.1, 0), ("contrast", 0.2, 6)),
        (("rotate", 0.7, 2), ("tx", 0.3, 9)),
        (("sharp", 0.8, 1), ("sharp", 0.9, 3)),
        (("sy", 0.5, 8), ("ty", 0.7, 9)),
        (("auto", 0.5, 0), ("equal", 0.9, 0)),
        (("sy", 0.2, 7), ("poster", 0.3, 7)),
        (("color", 0.4, 3), ("bright", 0.6, 7)),
        (("sharp", 0.3, 9), ("bright", 0.7, 9)),
        (("equal", 0.6, 0), ("equal", 0.5, 0)),
        (("contrast", 0.6, 7), ("sharp", 0.6, 5)),
        (("color", 0.7, 7), ("tx", 0.5, 8)),
        (("equal", 0.3, 0), ("auto", 0.4, 0)),
        (("ty", 0.4, 3), ("sharp", 0.2, 6)),
        (("bright", 0.9, 6), ("color", 0.2, 8)),
        (("solar", 0.5, 2), ("invert", 0.0, 0)),
        (("equal", 0.2, 0), ("auto", 0.6, 0)),
        (("equal", 0.2, 0), ("equal", 0.6, 0)),
        (("color", 0.9, 9), ("equal", 0.6, 0)),
        (("auto", 0.8, 0), ("solar", 0.2, 8)),
        (("bright", 0.1, 3), ("color", 0.7, 0)),
        (("solar", 0.4, 5), ("auto", 0.9, 0)),
        (("ty", 0.9, 9), ("ty", 0.7, 9)),
        (("auto", 0.9, 0), ("equal", 0.8, 0)),
        (("sharp", 0.9, 6), ("invert", 0.8, 0)),
        (("equal", 0.7, 0), ("auto", 0.1, 0)),
    )

    def __init__(self, images, mean, std):
        self.device = images.device
        self.mean = mean
        self.std = std
        self.axis = torch.arange(32, device=self.device)
        axis = (self.axis.float() + 0.5) / 16.0 - 1.0
        self.gy, self.gx = torch.meshgrid(axis, axis, indexing="ij")
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 1, 1, 3)
        self.images = F.pad(
            images.permute(0, 3, 1, 2).float(),
            (4, 4, 4, 4),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous().to(torch.uint8)

    def _crop(self, ids):
        n = ids.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = self.axis.view(1, 32, 1) + offsets[0]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = torch.where(flip, 31 - self.axis, self.axis) + offsets[1]
        return self.images[ids[:, None, None], rows, cols].float()

    def _equalize(self, x):
        n = x.shape[0]
        v = x.round().long().reshape(n, 1024, 3).transpose(1, 2)
        hist = torch.zeros((n, 3, 256), device=x.device, dtype=torch.int32)
        hist.scatter_add_(2, v, torch.ones_like(v, dtype=torch.int32))
        rev = hist.flip(2).ne(0).int().argmax(2, keepdim=True)
        last = hist.gather(2, 255 - rev)
        step = (1024 - last) // 255
        cdf = hist.cumsum(2, dtype=torch.int32) - hist
        lut = ((cdf + step // 2) // step.clamp_min(1)).clamp_(0, 255)
        out = lut.gather(2, v)
        out = torch.where(step > 0, out, v)
        return out.transpose(1, 2).reshape_as(x).float()

    def _geometry(self, x, op, magnitude):
        a = magnitude.view(-1, 1, 1)
        gx = self.gx
        gy = self.gy
        if op == "rotate":
            angle = a * (math.pi / 6.0)
            c, s = angle.cos(), angle.sin()
            xx = c * gx + s * gy
            yy = c * gy - s * gx
        elif op == "sy":
            xx = gx.expand(x.shape[0], -1, -1)
            yy = gy + 0.3 * a * gx
        elif op == "tx":
            xx = gx + a * (2.0 * 150.0 / 331.0)
            yy = gy.expand_as(xx)
        else:
            yy = gy + a * (2.0 * 150.0 / 331.0)
            xx = gx.expand_as(yy)
        grid = torch.stack((xx, yy), dim=-1)
        z = F.grid_sample(
            (x - 127.0).permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return z.permute(0, 2, 3, 1) + 127.0

    def _apply(self, x, op, probability, level):
        if probability == 0:
            return x
        n = x.shape[0]
        apply = torch.rand((n, 1, 1, 1), device=self.device) < probability
        if op == "invert":
            z = 255.0 - x
        elif op == "auto":
            lo = x.amin((1, 2), keepdim=True)
            hi = x.amax((1, 2), keepdim=True)
            z = torch.where(hi > lo, (x - lo) * (255.0 / (hi - lo).clamp_min(1)), x)
        elif op == "equal":
            z = self._equalize(x)
        elif op == "solar":
            z = torch.where(x >= 255.0 * (1.0 - level / 9.0), 255.0 - x, x)
        elif op == "poster":
            shift = int(round(4 * level / 9))
            z = (x.round().int() >> shift << shift).float()
        else:
            sign = torch.randint(2, (n, 1, 1, 1), device=self.device).float()
            magnitude = (2.0 * sign - 1.0) * (level / 9.0)
            if op in ("rotate", "sy", "tx", "ty"):
                z = self._geometry(x, op, magnitude)
            elif op == "bright":
                z = x * (1.0 + 0.9 * magnitude)
            elif op == "color":
                gray = (x * self.gray_weights).sum(-1, keepdim=True)
                z = x + (x - gray) * (0.9 * magnitude)
            elif op == "contrast":
                gray = (x.mean((1, 2), keepdim=True) * self.gray_weights).sum(
                    -1, keepdim=True
                )
                z = x + (x - gray) * (0.9 * magnitude)
            else:
                smooth = F.avg_pool2d(
                    x.permute(0, 3, 1, 2),
                    3,
                    stride=1,
                    padding=1,
                    count_include_pad=False,
                ).permute(0, 2, 3, 1)
                z = x + (x - smooth) * ((9.0 / 13.0) * 0.9 * magnitude)
        return torch.where(apply, z.clamp_(0, 255), x)

    @torch.no_grad()
    def epoch(self, n, dtype, strength):
        order = torch.randperm(n, device=self.device)
        output = torch.empty((n, 32, 32, 3), dtype=dtype, device=self.device)
        start = 0
        for ids, policy in zip(torch.tensor_split(order, len(self.policies)), self.policies):
            if ids.numel() == 0:
                continue
            x = self._crop(ids)
            for op, prob, level in policy:
                x = self._apply(x, op, prob * strength, level)
            end = start + ids.numel()
            output[start:end] = (x * (1.0 / 255.0) - self.mean) / self.std
            start = end
        return output, order


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 256

    @staticmethod
    def _schedule(progress, warmup):
        if progress < warmup:
            return 0.08 + 0.92 * progress / warmup
        phase = min(1.0, (progress - warmup) / (1.0 - warmup))
        return 0.0005 + 0.9995 * 0.5 * (1.0 + math.cos(math.pi * phase))

    @torch.no_grad()
    def _update_ema(self, dst, src, decay):
        torch._foreach_lerp_(dst, src, 1.0 - decay)

    @torch.no_grad()
    def _mix(self, x, labels, rng, strength):
        n = x.shape[0]
        r = rng.random()
        if r < 0.35 * strength:
            lam = rng.beta(1.0, 1.0)
            side = int(round(32 * math.sqrt(1.0 - lam)))
            cx, cy = rng.integers(0, 32, size=2)
            x1 = max(0, int(cx) - side // 2)
            x2 = min(32, int(cx) + (side + 1) // 2)
            y1 = max(0, int(cy) - side // 2)
            y2 = min(32, int(cy) + (side + 1) // 2)
            perm = torch.randperm(n, device=x.device)
            x[:, y1:y2, x1:x2] = x[perm, y1:y2, x1:x2]
            lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
            labels = labels.lerp(labels[perm], 1.0 - lam)
        elif r < 0.45 * strength:
            lam = float(rng.beta(0.35, 0.35))
            perm = torch.randperm(n, device=x.device)
            x.lerp_(x[perm], 1.0 - lam)
            labels = labels.lerp(labels[perm], 1.0 - lam)
        else:
            side = max(1, int(round(16 * strength)))
            centers = torch.randint(32, (2, n, 1, 1), device=x.device)
            row = self.axis.view(1, 32, 1) - centers[0]
            col = self.axis.view(1, 1, 32) - centers[1]
            mask = (
                (row >= -(side // 2))
                & (row < (side + 1) // 2)
                & (col >= -(side // 2))
                & (col < (side + 1) // 2)
            )
            x.masked_fill_(mask.unsqueeze(-1), 0.0)
        return x, labels

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(inverse)
        nc = len(self.classes)
        self.net = None
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 1, 1, 3)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 1, 1, 3)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        targets = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        targets = F.one_hot(targets, nc).float()
        targets.mul_(0.96).add_(0.04 / nc)

        augment = _Augment(images, self.mean, self.std)
        del images
        model = _WideResNet(nc).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _WideResNet(nc).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        src = [p.detach() for p in model.parameters()]
        dst = [p.detach() for p in ema.parameters()]
        src_stats = [b for b in model.buffers() if b.is_floating_point()]
        dst_stats = [b for b in ema.buffers() if b.is_floating_point()]

        decay_params = []
        other_params = []
        for param in model.parameters():
            if param.ndim > 1:
                decay_params.append(param)
            else:
                other_params.append(param)
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            fused=gpu,
        )
        dtype = torch.bfloat16 if gpu else torch.float32
        batch = min(self.batch, n)
        steps = max(1, n // batch)
        base_lr = 0.1 * batch / 128.0
        model.train()

        max_epochs = 400
        planned = 260.0
        epoch = 0
        global_step = 0
        progress = 0.0
        epoch_times = []
        stop = False

        while epoch < max_epochs and progress < 1.0:
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining < 5.0:
                break
            if epoch_times:
                recent = epoch_times[-8:]
                expected = float(np.median(recent))
                if epoch >= 3:
                    affordable = max(0.0, (remaining - 5.0) / max(expected, 0.01))
                    planned = min(float(max_epochs), epoch + affordable * 0.985)
                    if remaining < expected * 1.04:
                        break
            if epoch < 3:
                epoch_increment = 1.0 / planned
            else:
                epoch_increment = (1.0 - progress) / max(1.0, planned - epoch)
            epoch_increment = min(1.0 - progress, epoch_increment)

            fade = min(1.0, max(0.0, (1.0 - progress) / 0.09))
            mix_strength = 0.3 + 0.7 * fade
            aug_strength = 0.7 + 0.3 * fade
            xs, source_order = augment.epoch(n, dtype, aug_strength)
            ys = targets[source_order]
            order = torch.randperm(n, device=self.device)[:steps * batch]
            order = order.view(steps, batch)
            warmup = min(0.08, 5.0 / max(planned, 10.0))

            for step in range(steps):
                p = progress + epoch_increment * step / steps
                lr = base_lr * self._schedule(p, warmup)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.param_groups[1]["lr"] = lr
                ids = order[step]
                x = xs[ids]
                y = ys[ids]
                x, y = self._mix(x, y, rng, mix_strength)
                x = x.permute(0, 3, 1, 2)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type, dtype=dtype, enabled=gpu
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0 or step + 1 == steps:
                    ema_decay = min(0.995, (1.0 + global_step) / (10.0 + global_step))
                    self._update_ema(dst, src, ema_decay ** 4)
                    self._update_ema(dst_stats, src_stats, 0.94)

                if step % 32 == 31:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline - 3.0:
                        stop = True
                        break

            if gpu:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            if epoch > 0 or not epoch_times:
                epoch_times.append(elapsed)
            if epoch == 1:
                epoch_times = [elapsed]
            epoch += 1
            progress = min(1.0, progress + epoch_increment)
            del xs, ys, order
            if stop:
                break

        self.net = ema.eval()
        self.infer_dtype = torch.float16 if gpu else torch.float32
        if gpu:
            self.net.half()
        self.net.requires_grad_(False)
        self._prepare_views()
        if gpu:
            with torch.inference_mode():
                example = torch.zeros(
                    (1, 32, 32, 3), device=self.device, dtype=torch.uint8
                )
                self._infer(example)
                torch.cuda.synchronize()
            torch.backends.cudnn.benchmark = False
        return self

    def _prepare_views(self):
        shifts = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
        rows = []
        cols = []
        weights = []
        for dy, dx in shifts:
            for flip in (False, True):
                row = self.axis + dy
                col = (31 - self.axis if flip else self.axis) + dx
                row = torch.where(row < 0, -row, row)
                row = torch.where(row > 31, 62 - row, row)
                col = torch.where(col < 0, -col, col)
                col = torch.where(col > 31, 62 - col, col)
                rows.append(row)
                cols.append(col)
                weights.append(0.25 if dx == 0 and dy == 0 else 0.0625)
        self.view_rows = torch.stack(rows).view(1, -1, 32, 1)
        self.view_cols = torch.stack(cols).view(1, -1, 1, 32)
        self.view_weights = torch.tensor(
            weights, device=self.device, dtype=torch.float32
        ).view(1, -1, 1)
        self.view_batch = torch.arange(64, device=self.device).view(-1, 1, 1, 1)

    def _infer(self, x):
        n = x.shape[0]
        x = x[self.view_batch[:n], self.view_rows, self.view_cols]
        x = x.reshape(-1, 32, 32, 3).float()
        x = ((x * (1.0 / 255.0) - self.mean) / self.std).to(self.infer_dtype)
        logits = self.net(x.permute(0, 3, 1, 2)).float()
        logits = logits.view(n, -1, len(self.classes))
        return (logits * self.view_weights).sum(1).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for start in range(0, len(X), 64):
            x = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 64]),
                device=self.device,
                dtype=torch.uint8,
            )
            outputs.append(self._infer(x))
        indices = torch.cat(outputs).cpu().numpy()
        return self.classes[indices]
