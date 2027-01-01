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
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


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
        self.se = _SE(cout)
        self.drop = drop

    def forward(self, x):
        h = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.bn2(h)))
        h = self.se(h)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (h.shape[0], 1, 1, 1), device=h.device, dtype=h.dtype
            ).bernoulli_(keep)
            h = h * (mask / keep)
        return residual + h


class _WideResNet(nn.Module):
    def __init__(self, nclasses, width=8, blocks=4, drop=0.08):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop * (stage * blocks + j) / (3 * blocks - 1)
                layers.append(_Block(cin, cout, stride, rate))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, nclasses)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device):
        self.device = device
        axis = torch.arange(32, device=device)
        self.row = axis[None, :, None]
        self.col = axis[None, None, :]
        self.y = self.row.float() - 15.5
        self.x = self.col.float() - 15.5
        self.levels = torch.arange(256, device=device, dtype=torch.float32)[
            None, None, :
        ]
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=device
        ).view(1, 1, 1, 3) * 255.0
        self.invstd = 1.0 / (
            torch.tensor(
                [0.2470, 0.2435, 0.2616], device=device
            ).view(1, 1, 1, 3) * 255.0
        )

        policies = [
            ((1, 0.1, 7), (2, 0.2, 6)),
            ((3, 0.7, 2), (4, 0.3, 9)),
            ((5, 0.8, 1), (5, 0.9, 3)),
            ((6, 0.5, 8), (7, 0.7, 9)),
            ((8, 0.5, 0), (9, 0.9, 0)),
            ((6, 0.2, 7), (10, 0.3, 7)),
            ((11, 0.4, 3), (12, 0.6, 7)),
            ((5, 0.3, 9), (12, 0.7, 9)),
            ((9, 0.6, 0), (9, 0.5, 0)),
            ((2, 0.6, 7), (5, 0.6, 5)),
            ((11, 0.7, 7), (4, 0.5, 8)),
            ((9, 0.3, 0), (8, 0.4, 0)),
            ((7, 0.4, 3), (5, 0.2, 6)),
            ((12, 0.9, 6), (11, 0.2, 8)),
            ((13, 0.5, 2), (1, 0.0, 0)),
            ((9, 0.2, 0), (8, 0.6, 0)),
            ((9, 0.2, 0), (9, 0.6, 0)),
            ((11, 0.9, 9), (9, 0.6, 0)),
            ((8, 0.8, 0), (13, 0.2, 8)),
            ((12, 0.1, 3), (11, 0.7, 0)),
            ((13, 0.4, 5), (8, 0.9, 0)),
            ((7, 0.9, 9), (7, 0.7, 9)),
            ((8, 0.9, 0), (13, 0.8, 3)),
            ((9, 0.8, 0), (1, 0.1, 0)),
            ((7, 0.7, 9), (8, 0.9, 0)),
        ]
        self.policies = torch.tensor(
            policies, device=device, dtype=torch.float32
        )

    def crop(self, padded, indices):
        n = indices.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = self.row + offsets[0]
        cols = torch.where(flip, 31 - self.col, self.col) + offsets[1]
        return padded[indices[:, None, None], rows, cols].float()

    def _operation(self, images, policy, strength):
        n = images.shape[0]
        randoms = torch.rand((2, n), device=self.device)
        op = torch.where(
            randoms[0] < policy[:, 1] * strength,
            policy[:, 0],
            0.0,
        ).view(n, 1, 1)
        magnitude = policy[:, 2].view(n, 1, 1) / 9.0
        sign = torch.where(randoms[1] < 0.5, -1.0, 1.0).view(n, 1, 1)
        signed = magnitude * sign

        angle = (op == 3) * signed * (math.pi / 6.0)
        sine = angle.sin()
        cosine = angle.cos()
        sx = (
            self.x * cosine
            + self.y * sine
            + (op == 4) * signed * 14.0
            + 15.5
        ).round().long()
        sy = (
            self.y * cosine
            - self.x * sine
            + (op == 6) * signed * 0.3 * self.x
            + (op == 7) * signed * 14.0
            + 15.5
        ).round().long()
        valid = (sx >= 0) & (sx < 32) & (sy >= 0) & (sy < 32)
        index = torch.arange(n, device=self.device)[:, None, None]
        images = images[index, sy.clamp(0, 31), sx.clamp(0, 31)]
        images = torch.where(valid[..., None], images, self.mean)

        pixels = images.reshape(n, 1024, 3).transpose(1, 2)
        integer_pixels = pixels.round().long().clamp_(0, 255)
        histogram = torch.zeros(
            (n, 3, 256), device=self.device, dtype=torch.float32
        )
        histogram.scatter_add_(
            2, integer_pixels, torch.ones_like(pixels)
        )
        cdf = histogram.cumsum(2)
        last = 255 - (histogram.flip(2) > 0).int().argmax(2, keepdim=True)
        last_count = histogram.gather(2, last)
        step = ((1024.0 - last_count) / 255.0).floor()
        equalized = (
            (cdf - histogram + (step * 0.5).floor())
            / step.clamp_min(1.0)
        ).floor().clamp_(0, 255)
        equalized = torch.where(step > 0, equalized, self.levels)

        low = (histogram > 0).int().argmax(2, keepdim=True).float()
        high = last.float()
        stretched = (
            (self.levels - low) * (255.0 / (high - low).clamp_min(1.0))
        ).clamp_(0, 255)
        stretched = torch.where(high > low, stretched, self.levels)

        lut = torch.where(op == 9, equalized, self.levels)
        lut = torch.where(op == 8, stretched, lut)
        lut = torch.where(op == 1, 255.0 - self.levels, lut)
        threshold = 255.0 * (1.0 - magnitude)
        lut = torch.where(
            (op == 13) & (self.levels >= threshold),
            255.0 - self.levels,
            lut,
        )
        quantum = torch.pow(2.0, (magnitude * 4.0).round())
        lut = torch.where(
            op == 10, (self.levels / quantum).floor() * quantum, lut
        )
        images = lut.gather(2, integer_pixels).transpose(1, 2).reshape(
            n, 32, 32, 3
        )

        gray = (images * self.gray).sum(3, keepdim=True)
        contrast_center = gray.mean((1, 2), keepdim=True)
        blurred = F.avg_pool2d(
            images.permute(0, 3, 1, 2),
            3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        blurred = (9.0 * blurred + 4.0 * images) / 13.0
        op4 = op[..., None]
        amount = (signed * 0.9)[..., None]
        base = torch.where(op4 == 11, gray, images)
        base = torch.where(op4 == 2, contrast_center, base)
        base = torch.where(op4 == 5, blurred, base)
        base = torch.where(op4 == 12, 0.0, base)
        return (images + amount * (images - base)).clamp_(0, 255)

    def transform(self, padded, indices, strength):
        images = self.crop(padded, indices)
        n = indices.shape[0]
        selected = torch.randint(
            self.policies.shape[0], (n,), device=self.device
        )
        policy = self.policies[selected]
        images = self._operation(images, policy[:, 0], strength)
        images = self._operation(images, policy[:, 1], strength)
        return (images - self.mean) * self.invstd

    def cutout(self, x, probability, size):
        n = x.shape[0]
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        active = torch.rand((n, 1, 1), device=self.device) < probability
        top = centers[0] - size // 2
        left = centers[1] - size // 2
        mask = (
            active
            & (self.row >= top)
            & (self.row < top + size)
            & (self.col >= left)
            & (self.col < left + size)
        )
        return x.masked_fill_(mask[..., None], 0.0)

    def cutmix(self, x, target):
        n = x.shape[0]
        permutation = torch.randperm(n, device=self.device)
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        size = (32.0 * torch.rand(
            (n, 1, 1), device=self.device
        ).sqrt()).round().long()
        top = centers[0] - size // 2
        left = centers[1] - size // 2
        mask = (
            (self.row >= top)
            & (self.row < top + size)
            & (self.col >= left)
            & (self.col < left + size)
        )
        fraction = mask.float().mean((1, 2))[:, None]
        x = torch.where(mask[..., None], x[permutation], x)
        target = target + fraction * (target[permutation] - target)
        return x, target


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_model(self, width, blocks, drop):
        return _WideResNet(
            len(self.classes), width, blocks, drop
        ).to(device=self.device, memory_format=torch.channels_last)

    def _train_model(
        self,
        padded,
        targets,
        augmentation,
        rng,
        deadline,
        width,
        blocks,
        max_epochs,
        second,
    ):
        cuda = self.device.type == "cuda"
        drop = 0.10 if second else 0.08
        net = self._make_model(width, blocks, drop)
        ema = self._make_model(width, blocks, drop)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        decay = []
        no_decay = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        batch = 256 if cuda else 128
        base_lr = 0.18 if cuda else 0.1
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        current_state = [
            value for value in net.state_dict().values()
            if value.is_floating_point()
        ]
        average_state = [
            value for value in ema.state_dict().values()
            if value.is_floating_point()
        ]

        n = targets.shape[0]
        steps = (n + batch - 1) // batch
        epoch_times = []
        planned_epochs = max_epochs
        progress = 0.0
        updates = 0
        epoch = 0
        model_start = time.monotonic()
        use_bf16 = cuda and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler(
            "cuda", enabled=cuda and not use_bf16
        )
        finished = False

        while epoch < max_epochs and not finished:
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining < 8.0:
                break

            if epoch_times:
                recent = epoch_times[-12:]
                seconds_per_epoch = sum(recent) / len(recent)
                if len(recent) >= 4:
                    seconds_per_epoch = max(
                        seconds_per_epoch,
                        sum(recent[-3:]) / len(recent[-3:]),
                    )
                affordable = max(
                    1, int((remaining - 8.0) / (seconds_per_epoch * 1.025))
                )
                if epoch >= 3:
                    planned_epochs = min(max_epochs, epoch + affordable)
                if remaining < seconds_per_epoch * 0.4 + 5.0:
                    break
            else:
                seconds_per_epoch = 0.0

            left = max(1, planned_epochs - epoch)
            progress_step = (1.0 - progress) / left
            order = torch.randperm(n, device=self.device)
            strength = 1.0
            if progress > 0.92:
                strength = max(0.35, 1.0 - 0.65 * (progress - 0.92) / 0.08)
            mix_probability = 0.45 if second else 0.35
            if progress > 0.85:
                mix_probability *= max(0.0, (0.97 - progress) / 0.12)

            for step, index in enumerate(order.split(batch)):
                if step % 24 == 0:
                    if cuda and step:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline - 5.0:
                        finished = True
                        break

                p = min(1.0, progress + progress_step * step / steps)
                warmup = min(1.0, (epoch + (step + 1) / steps) / 5.0)
                lr = base_lr * (0.003 + 0.997 * 0.5 * (
                    1.0 + math.cos(math.pi * p)
                ))
                lr *= 0.08 + 0.92 * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                with torch.no_grad():
                    x = augmentation.transform(padded, index, strength)
                    target = targets[index]
                    if rng.random() < mix_probability:
                        x, target = augmentation.cutmix(x, target)
                    else:
                        x = augmentation.cutout(
                            x,
                            0.85 * strength,
                            16 if not second else 14,
                        )
                    x = x.permute(0, 3, 1, 2).contiguous(
                        memory_format=torch.channels_last
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(
                        logits, target, label_smoothing=0.05
                    )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if step % 4 == 3 or step + 1 == steps:
                    updates += 1
                    ema_decay = min(0.98, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            average_state, current_state, 1.0 - ema_decay
                        )

            if cuda:
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_start
            if not finished:
                epoch_times.append(duration)
                if len(epoch_times) == 4:
                    epoch_times = epoch_times[1:]
                epoch += 1
                progress = min(1.0, progress + progress_step)
                if progress >= 1.0 - 1e-8:
                    break

        if updates == 0:
            ema.load_state_dict(net.state_dict())
        del optimizer, net, current_state, average_state, scaler
        ema.eval()
        if cuda:
            ema.half()
        elapsed = time.monotonic() - model_start
        return ema, epoch, elapsed

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4160.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device,
            dtype=torch.uint8
        )
        padded = F.pad(
            images.permute(0, 3, 1, 2),
            (4, 4, 4, 4),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous()
        del images
        targets = F.one_hot(
            torch.as_tensor(labels, device=self.device, dtype=torch.long),
            num_classes=len(self.classes),
        ).float()
        augmentation = _Augmentation(self.device)
        self._mean = augmentation.mean.clone()
        self._invstd = augmentation.invstd.clone()

        model, epochs, elapsed = self._train_model(
            padded,
            targets,
            augmentation,
            rng,
            deadline,
            width=8,
            blocks=4,
            max_epochs=340,
            second=False,
        )
        self.models.append(model)

        remaining = deadline - time.monotonic()
        if (
            cuda
            and epochs >= 325
            and remaining > 135.0 * elapsed / max(epochs, 1)
        ):
            model, _, _ = self._train_model(
                padded,
                targets,
                augmentation,
                rng,
                deadline,
                width=6,
                blocks=4,
                max_epochs=320,
                second=True,
            )
            self.models.append(model)

        del padded, targets, augmentation
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _single_logits(self, image):
        image = (image.float() - self._mean) * self._invstd
        image = image.permute(0, 3, 1, 2)
        padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
        views = torch.cat(
            (
                image,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model in self.models:
            scores = model(views).float()
            scores = (scores[:5] + scores[5:]) * 0.5
            scores = 0.6 * scores[0] + 0.1 * scores[1:].sum(0)
            total = scores if total is None else total + scores
        return total

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._single_logits(self._graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._single_logits(
                self._graph_input
            ).argmax()
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if self._graph is not None:
            if n == 1:
                self._graph_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(images)),
                    non_blocking=True,
                )
                self._graph.replay()
                index = self._graph_output.item()
                return self.classes[index:index + 1].copy()

            result = np.empty(n, dtype=np.int64)
            for begin in range(0, n, 256):
                end = min(n, begin + 256)
                batch = torch.as_tensor(
                    np.ascontiguousarray(images[begin:end]),
                    device=self.device,
                )
                indices = torch.empty(
                    end - begin, device=self.device, dtype=torch.long
                )
                for j in range(end - begin):
                    self._graph_input.copy_(batch[j:j + 1])
                    self._graph.replay()
                    indices[j].copy_(self._graph_output)
                result[begin:end] = self.classes[indices.cpu().numpy()]
            return result

        batch = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        )
        indices = torch.stack(
            [self._single_logits(batch[j:j + 1]).argmax() for j in range(n)]
        )
        return self.classes[indices.cpu().numpy()]
