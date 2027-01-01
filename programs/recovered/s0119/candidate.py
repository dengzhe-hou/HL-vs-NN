import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s))).sigmoid()
        return x * s[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = _SE(cout)
        self.drop = drop

        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            layers = []
            if stride != 1:
                layers.append(nn.AvgPool2d(stride, stride))
            layers.extend([
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            ])
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.se(self.bn2(self.conv2(h)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (h.shape[0], 1, 1, 1), device=h.device
            ) < keep
            h = h * mask.to(h.dtype) / keep
        return F.silu(h + self.shortcut(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes, width=96, blocks=4, drop=0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        layers = []
        cin = width
        for stage in range(3):
            cout = width * (2 ** stage)
            for k in range(blocks):
                stride = 2 if stage and k == 0 else 1
                p = drop * len(layers) / (3 * blocks - 1)
                layers.append(_Block(cin, cout, stride, p))
                cin = cout
        self.layers = nn.Sequential(*layers)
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
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _Block):
                nn.init.constant_(module.bn2.weight, 0.8)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(x.mean((2, 3)))


class _Augment:
    policies = (
        (("invert", .1, 0), ("contrast", .2, 6)),
        (("rotate", .7, 2), ("tx", .3, 9)),
        (("sharp", .8, 1), ("sharp", .9, 3)),
        (("sy", .5, 8), ("ty", .7, 9)),
        (("auto", .5, 0), ("equal", .9, 0)),
        (("sy", .2, 7), ("poster", .3, 7)),
        (("color", .4, 3), ("bright", .6, 7)),
        (("sharp", .3, 9), ("bright", .7, 9)),
        (("equal", .6, 0), ("equal", .5, 0)),
        (("contrast", .6, 7), ("sharp", .6, 5)),
        (("color", .7, 7), ("tx", .5, 8)),
        (("equal", .3, 0), ("auto", .4, 0)),
        (("ty", .4, 3), ("sharp", .2, 6)),
        (("bright", .9, 6), ("color", .2, 8)),
        (("solar", .5, 2), ("invert", .0, 0)),
        (("equal", .2, 0), ("auto", .6, 0)),
        (("equal", .2, 0), ("equal", .6, 0)),
        (("color", .9, 9), ("equal", .6, 0)),
        (("auto", .8, 0), ("solar", .2, 8)),
        (("bright", .1, 3), ("color", .7, 0)),
        (("solar", .4, 5), ("auto", .9, 0)),
        (("ty", .9, 9), ("ty", .7, 9)),
        (("auto", .9, 0), ("equal", .8, 0)),
        (("sharp", .9, 4), ("solar", .3, 6)),
        (("equal", .7, 0), ("invert", .1, 0)),
    )

    rand_ops = (
        "auto", "equal", "rotate", "solar", "color",
        "poster", "contrast", "bright", "sharp",
        "sx", "sy", "tx", "ty",
    )

    def __init__(self, device, rng, mean, std, mode):
        self.device = device
        self.rng = rng
        self.mean = mean
        self.std = std
        self.mode = mode
        axis = torch.arange(32, device=device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        self.x = self.cols.float() - 15.5
        self.y = self.rows.float() - 15.5
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)
        self.bins = torch.arange(256, device=device).view(1, 1, 256)
        self.index = torch.arange(1024, device=device)[:, None, None]

    def crop(self, padded, ids):
        n = len(ids)
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < .5
        rows = self.rows + offset[0]
        cols = torch.where(flip, 31 - self.cols, self.cols) + offset[1]
        return padded[ids[:, None, None], rows, cols].float()

    def equalize(self, x):
        n = x.shape[0]
        pixels = x.round().long().view(n, 1024, 3).transpose(1, 2)
        hist = torch.zeros(
            (n, 3, 256), dtype=torch.int32, device=self.device
        )
        hist.scatter_add_(2, pixels, torch.ones_like(pixels, dtype=torch.int32))
        last = torch.where(hist > 0, self.bins, 0).amax(2, keepdim=True)
        step = (1024 - hist.gather(2, last)) // 255
        cumulative = hist.cumsum(2, dtype=torch.int32) - hist
        lut = (cumulative + step // 2) // step.clamp_min(1)
        lut = torch.where(step > 0, lut.clamp(0, 255), self.bins)
        return lut.gather(2, pixels).transpose(1, 2).reshape(
            n, 32, 32, 3
        ).float()

    def geometric(self, x, op, sign, magnitude):
        n = x.shape[0]
        amount = sign.view(n, 1, 1) * magnitude
        xx, yy = self.x, self.y
        if op == "rotate":
            angle = amount * (math.pi / 6)
            c, s = angle.cos(), angle.sin()
            u = c * xx + s * yy
            v = -s * xx + c * yy
        elif op == "sx":
            u, v = xx + amount * .3 * yy, yy
        elif op == "sy":
            u, v = xx, yy + amount * .3 * xx
        elif op == "tx":
            u, v = xx + (amount * 10).round(), yy
        else:
            u, v = xx, yy + (amount * 10).round()

        u = (u + 15.5).round().long()
        v = (v + 15.5).round().long()
        valid = (u >= 0) & (u < 32) & (v >= 0) & (v < 32)
        z = x[self.index[:n], v.clamp(0, 31), u.clamp(0, 31)]
        return torch.where(valid[..., None], z, self.mean)

    def operation(self, x, op, probability, level):
        if probability <= 0:
            return x
        n = x.shape[0]
        magnitude = level / 9.0
        shape = (n, 1, 1, 1)
        sign = torch.randint(
            0, 2, shape, device=self.device
        ).float().mul_(2).sub_(1)

        if op in ("rotate", "sx", "sy", "tx", "ty"):
            z = self.geometric(x, op, sign, magnitude)
        elif op == "invert":
            z = 255.0 - x
        elif op == "auto":
            low = x.amin((1, 2), keepdim=True)
            high = x.amax((1, 2), keepdim=True)
            z = torch.where(
                high > low,
                (x - low) * (255.0 / (high - low).clamp_min(1)),
                x,
            )
        elif op == "equal":
            z = self.equalize(x)
        elif op == "solar":
            threshold = 255 * (1 - magnitude)
            z = torch.where(x >= threshold, 255.0 - x, x)
        elif op == "poster":
            quantum = float(2 ** int(round(4 * magnitude)))
            z = (x / quantum).floor() * quantum
        elif op == "bright":
            z = x * (1 + .9 * sign * magnitude)
        elif op == "color":
            gray = (x * self.gray).sum(3, keepdim=True)
            z = x + (x - gray) * (.9 * sign * magnitude)
        elif op == "contrast":
            gray = (x.mean((1, 2), keepdim=True) * self.gray).sum(
                3, keepdim=True
            )
            z = x + (x - gray) * (.9 * sign * magnitude)
        else:
            blur = F.avg_pool2d(
                x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
            ).permute(0, 2, 3, 1)
            z = x + (x - blur) * (.9 * sign * magnitude)

        z = z.clamp_(0, 255)
        if probability >= 1:
            return z
        use = torch.rand(shape, device=self.device) < probability
        return torch.where(use, z, x)

    def policy(self, x):
        if self.mode == 0:
            policy = self.policies[self.rng.integers(len(self.policies))]
            for op, probability, level in policy:
                x = self.operation(x, op, probability, level)
        else:
            for _ in range(2):
                op = self.rand_ops[self.rng.integers(len(self.rand_ops))]
                level = min(9, max(0, self.rng.normal(5.0, 1.7)))
                x = self.operation(x, op, .78, level)
        return x

    def rectangle(self, n, size):
        center = torch.randint(32, (2, n, 1, 1), device=self.device)
        lower = size // 2
        upper = size - lower
        return (
            (self.rows >= center[0] - lower)
            & (self.rows < center[0] + upper)
            & (self.cols >= center[1] - lower)
            & (self.cols < center[1] + upper)
        )

    def __call__(self, padded, labels, ids, progress):
        n = len(ids)
        x = self.crop(padded, ids)
        y = labels[ids]

        if n >= 128:
            x = torch.cat([self.policy(part) for part in x.chunk(2)], 0)
        else:
            x = self.policy(x)

        x = (x - self.mean) / self.std
        strength = min(1.0, max(0.0, (1.0 - progress) / .12))
        r = self.rng.random()

        if r < .40 * strength:
            perm = torch.randperm(n, device=self.device)
            lam = self.rng.beta(1.0, 1.0)
            size = max(1, int(32 * math.sqrt(1 - lam)))
            mask = self.rectangle(n, size)
            fraction = mask.float().mean((1, 2))[:, None]
            x = torch.where(mask[..., None], x[perm], x)
            y = y + (y[perm] - y) * fraction
        elif r < .52 * strength:
            perm = torch.randperm(n, device=self.device)
            lam = float(self.rng.beta(.2, .2))
            x = torch.lerp(x, x[perm], lam)
            y = torch.lerp(y, y[perm], lam)
            if self.rng.random() < .5:
                x.masked_fill_(self.rectangle(n, 12)[..., None], 0)
        else:
            size = 16 if progress < .94 else 12
            x.masked_fill_(self.rectangle(n, size)[..., None], 0)

        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self.graph = None

    def _make_model(self, width, blocks, drop):
        return _Network(
            len(self.classes), width, blocks, drop
        ).to(device=self.device, memory_format=torch.channels_last)

    @staticmethod
    def _optimizer(net, lr):
        decay, no_decay = [], []
        for name, p in net.named_parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)
        return torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            momentum=.9,
            nesterov=True,
            foreach=True,
        )

    @staticmethod
    def _ema_tensors(model):
        return [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
        ]

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4080.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.graph = None
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(inverse)
        num_classes = len(self.classes)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        )
        targets = torch.as_tensor(
            inverse.astype(np.int64), device=self.device
        )
        labels = F.one_hot(targets, num_classes).float()
        labels.mul_(.95).add_(.05 / num_classes)

        self.mean = torch.tensor(
            [125.307, 122.961, 113.857], device=self.device
        ).view(1, 1, 1, 3)
        self.std = torch.tensor(
            [62.993, 62.089, 66.705], device=self.device
        ).view(1, 1, 1, 3)

        padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()
        del images, targets

        batch = 256 if cuda else 64
        batch = min(batch, n)
        steps = max(1, n // batch)
        peak_lr = .2 * batch / 256
        plan = 1
        member = 0
        epoch_estimate = None

        while member < plan:
            if member and deadline - time.monotonic() < 120:
                break

            width = 96 if cuda else 32
            blocks = 4 if cuda else 2
            drop = (.12, .15, .10)[member % 3]
            net = self._make_model(width, blocks, drop)
            ema = self._make_model(width, blocks, drop)
            ema.load_state_dict(net.state_dict())
            ema.requires_grad_(False).eval()
            source = self._ema_tensors(net)
            averaged = self._ema_tensors(ema)
            optimizer = self._optimizer(net, peak_lr)
            augment = _Augment(
                self.device, rng, self.mean, self.std, member % 2
            )
            net.train()
            self._sync()
            member_start = time.monotonic()
            durations = []
            epoch = 0
            progress = 0.0
            total_steps = 0
            planned_epochs = 360 if cuda else 100
            member_deadline = member_start + (
                deadline - member_start
            ) / (plan - member)

            if epoch_estimate is not None:
                planned_epochs = max(
                    1,
                    min(360, int(
                        .985 * (member_deadline - member_start)
                        / epoch_estimate
                    )),
                )

            while epoch < planned_epochs:
                epoch_start = time.monotonic()
                remaining = member_deadline - epoch_start

                if epoch and remaining < max(
                    2.0, 1.15 * (epoch_estimate or durations[-1])
                ):
                    break

                order = torch.randperm(n, device=self.device)[:steps * batch]
                batches = order.view(steps, batch)

                if epoch_estimate is not None:
                    possible = max(1, int(.985 * remaining / epoch_estimate))
                    epochs_left = min(planned_epochs - epoch, possible)
                else:
                    epochs_left = planned_epochs - epoch

                next_progress = min(
                    1.0, progress + (1.0 - progress) / max(1, epochs_left)
                )
                warmup_epochs = min(7, max(1, planned_epochs // 12))
                aborted = False

                for step, ids in enumerate(batches):
                    fraction = step / steps
                    p = progress + (next_progress - progress) * fraction
                    age = epoch + fraction
                    if age < warmup_epochs:
                        lr = peak_lr * (.05 + .95 * age / warmup_epochs)
                    else:
                        warm_fraction = warmup_epochs / max(1, planned_epochs)
                        c = max(
                            0.0,
                            min(1.0, (p - warm_fraction)
                                / max(1e-6, 1.0 - warm_fraction)),
                        )
                        lr = peak_lr * (
                            .002 + .998 * .5 * (1 + math.cos(math.pi * c))
                        )

                    for group in optimizer.param_groups:
                        group["lr"] = lr

                    x, y = augment(padded, labels, ids, p)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=cuda,
                    ):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y)

                    loss.backward()
                    optimizer.step()
                    total_steps += 1

                    if total_steps % 4 == 0:
                        decay = min(.993, (1 + total_steps) / (20 + total_steps))
                        with torch.no_grad():
                            torch._foreach_lerp_(
                                averaged, source, 1.0 - decay ** 4
                            )

                    if step % 32 == 31:
                        if time.monotonic() >= member_deadline - 1.0:
                            self._sync()
                            aborted = True
                            break

                self._sync()
                now = time.monotonic()
                duration = now - epoch_start
                if aborted:
                    break

                durations.append(duration)
                epoch += 1
                progress = next_progress

                recent = durations[-8:]
                if len(durations) > 1:
                    recent = durations[max(1, len(durations) - 8):]
                epoch_estimate = float(np.median(recent))

                if member == 0 and epoch == 4:
                    capacity = (deadline - now) / max(epoch_estimate, .001)
                    if cuda and capacity >= 720:
                        plan = 3
                    elif cuda and capacity >= 440:
                        plan = 2
                    else:
                        plan = 1

                    member_deadline = now + (deadline - now) / plan
                    planned_epochs = max(
                        epoch + 1,
                        min(360 if cuda else 100,
                            epoch + int(
                                .98 * (member_deadline - now)
                                / max(epoch_estimate, .001)
                            )),
                    )
                    progress = epoch / planned_epochs

                if progress >= 1.0 or now >= member_deadline:
                    break

            if total_steps < 4:
                ema.load_state_dict(net.state_dict())
            if member == 0 or progress >= .75:
                ema.eval()
                if cuda:
                    ema.to(dtype=torch.bfloat16)
                self.models.append(ema)

            del optimizer, source, averaged, net, ema, augment
            member += 1
            if time.monotonic() >= deadline - 5:
                break

        del padded, labels
        self._sync()

        self.infer_dtype = torch.bfloat16 if cuda else torch.float32
        self._build_views()
        if cuda:
            self._prepare_graph()
        return self

    def _build_views(self):
        offsets = (
            (0, 0), (0, 0),
            (-2, 0), (-2, 0),
            (2, 0), (2, 0),
            (0, -2), (0, -2),
            (0, 2), (0, 2),
        )
        axis = torch.arange(32, device=self.device)
        rows = []
        cols = []
        for i, (dy, dx) in enumerate(offsets):
            r = axis + dy
            c = (31 - axis if i % 2 else axis) + dx
            r = torch.where(r < 0, -r, torch.where(r > 31, 62 - r, r))
            c = torch.where(c < 0, -c, torch.where(c > 31, 62 - c, c))
            rows.append(r)
            cols.append(c)
        self.view_rows = torch.stack(rows)[:, :, None]
        self.view_cols = torch.stack(cols)[:, None, :]
        self.view_weights = torch.tensor(
            [.30, .30, .05, .05, .05, .05, .05, .05, .05, .05],
            device=self.device,
        )[:, None]

    def _single(self, image):
        views = image[self.view_rows, self.view_cols]
        views = ((views.float() - self.mean) / self.std).to(
            self.infer_dtype
        ).permute(0, 3, 1, 2)
        scores = self.models[0](views).float()
        for model in self.models[1:]:
            scores = scores + model(views).float()
        scores = (scores * self.view_weights).sum(0)
        return scores.argmax()

    @torch.no_grad()
    def _prepare_graph(self):
        self.static_image = torch.zeros(
            (32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._single(self.static_image)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._sync()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_result = self._single(self.static_image)
        self.graph.replay()
        self._sync()

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        inputs = torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )

        if self.graph is not None:
            if n == 1:
                self.static_image.copy_(inputs[0])
                self.graph.replay()
                index = self.static_result.item()
                return self.classes[np.array([index], dtype=np.int64)]

            indices = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self.static_image.copy_(inputs[i])
                self.graph.replay()
                indices[i].copy_(self.static_result)
        else:
            indices = torch.stack([self._single(image) for image in inputs])

        return self.classes[indices.cpu().numpy()]
