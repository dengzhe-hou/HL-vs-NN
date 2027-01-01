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
        z = x.mean((2, 3))
        z = self.expand(F.silu(self.reduce(z)))
        return x * (2.0 * torch.sigmoid(z))[:, :, None, None]


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, use_se, gelu, pool_skip):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.gelu = gelu
        self.se = _SE(cout) if use_se else None

        if cin == cout and stride == 1:
            self.shortcut = None
        elif stride == 2 and pool_skip:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def activate(self, x):
        if self.gelu:
            return F.gelu(x, approximate="tanh")
        return F.silu(x, inplace=True)

    def forward(self, x, mask=None):
        z = self.activate(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(self.activate(self.bn2(z)))
        if self.se is not None:
            z = self.se(z)
        if mask is not None:
            z = z * mask
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, variant, cuda=True):
        super().__init__()
        kind = variant % 4

        if not cuda:
            widths = (32, 64, 128)
            depths = (2, 2, 2)
        elif kind == 0:
            widths = (112, 224, 448)
            depths = (4, 4, 4)
        elif kind == 1:
            widths = (128, 256, 512)
            depths = (3, 4, 4)
        elif kind == 2:
            widths = (96, 192, 384, 512)
            depths = (3, 4, 4, 2)
        else:
            widths = (96, 224, 448)
            depths = (4, 5, 5)

        self.gelu = kind == 2
        stem_width = 32 if cuda else 16
        self.stem = nn.Conv2d(3, stem_width, 3, 1, 1, bias=False)
        self.layers = nn.ModuleList()
        cin = stem_width

        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                use_se = (
                    (kind == 0 and stage >= 1)
                    or (kind == 2 and stage >= 2)
                    or (kind == 3 and stage >= 1 and j % 2 == 1)
                )
                self.layers.append(
                    _WideBlock(
                        cin, cout, stride, use_se, self.gelu,
                        pool_skip=kind in (0, 2),
                    )
                )
                cin = cout

        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        max_drop = (0.10, 0.06, 0.12, 0.10)[kind] if cuda else 0.0
        keep = 1.0 - torch.linspace(0.0, max_drop, len(self.layers))
        self.register_buffer(
            "keep", keep.view(-1, 1, 1, 1, 1), persistent=False
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, _SE):
                nn.init.kaiming_normal_(m.reduce.weight, mode="fan_in")
                nn.init.zeros_(m.expand.weight)
                nn.init.zeros_(m.expand.bias)

    def forward(self, x):
        x = self.stem(x)
        if self.training:
            masks = torch.rand(
                (len(self.layers), len(x), 1, 1, 1), device=x.device
            )
            masks = ((masks < self.keep) / self.keep).to(x.dtype)
            for block, mask in zip(self.layers, masks.unbind(0)):
                x = block(x, mask)
        else:
            for block in self.layers:
                x = block(x)

        x = self.bn(x)
        if self.gelu:
            x = F.gelu(x, approximate="tanh")
        else:
            x = F.silu(x, inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114], device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def _geometry(self, x, ops, strengths, randoms):
        flip = torch.where(randoms[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(randoms[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(randoms[2] * 9.0) - 4.0) / 16.0

        angle = torch.zeros_like(dx)
        shear_x = torch.zeros_like(dx)
        shear_y = torch.zeros_like(dx)

        for k in range(2):
            op = ops[k]
            strength = strengths[k]
            angle = angle + (op == 0) * strength * (math.pi / 6.0)
            shear_x = shear_x + (op == 1) * strength * 0.30
            shear_y = shear_y + (op == 2) * strength * 0.30
            dx = dx + (op == 3) * strength * 0.55
            dy = dy + (op == 4) * strength * 0.55

        c = angle.cos()
        s = angle.sin()
        xx = self.x * flip
        gx = c * xx + (shear_x - s) * self.y + dx
        gy = (shear_y + s) * xx + c * self.y + dy
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False,
        )

    def _color(self, x, op, strength):
        op = op.unsqueeze(1)
        strength = strength.unsqueeze(1)
        factor = 1.0 + 0.9 * strength
        magnitude = strength.abs()

        gray = (x * self.rgb).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)

        x = torch.where(op == 5, x * factor, x)
        x = torch.where(op == 6, center + factor * (x - center), x)
        x = torch.where(op == 7, gray + factor * (x - gray), x)
        x = torch.where(
            (op == 8) & (x >= 1.0 - magnitude), 1.0 - x, x
        )

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(x * (255.0 / 256.0) * levels)
        posterized = posterized * (256.0 / 255.0) / levels
        x = torch.where(op == 9, posterized, x)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        auto = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        x = torch.where((op == 10) & (high > low), auto, x)

        blurred = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            op == 11, x + 0.9 * strength * (x - blurred), x
        )
        return x.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, images, equalized, targets, control, variant):
        n = len(images)
        kind = variant % 4
        r = torch.rand((17, n, 1, 1), device=self.device)
        ops = torch.randint(0, 16, (2, n, 1, 1), device=self.device)

        fade = control[0]
        strength_scale = control[1]
        magnitude = (0.37, 0.32, 0.40, 0.35)[kind]
        strengths = magnitude * (0.45 + 1.1 * r[:2])
        strengths = strengths * torch.where(r[2:4] < 0.5, -1.0, 1.0)
        strengths = strengths * strength_scale

        if kind == 2:
            strengths = torch.where(
                r[4:6] < 0.20, strengths * 1.35, strengths
            )

        use_equalized = ((ops[0] == 12) | (ops[1] == 12)).unsqueeze(-1)
        x = torch.where(use_equalized, equalized, images)
        x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        invert = ((ops[0] == 13) & (r[6] < 0.24)).unsqueeze(1)
        x = torch.where(invert, 1.0 - x, x)

        x = self._geometry(x, ops, strengths, r[7:10])
        x = self._color(x, ops[0], strengths[0])
        x = self._color(x, ops[1], strengths[1])
        x = (x - self.mean) / self.std

        cutmix_prob = (0.52, 0.63, 0.46, 0.56)[kind] * fade
        mixup_prob = (0.05, 0.0, 0.12, 0.06)[kind] * fade
        cutmix = r[10] < cutmix_prob
        mixup = (r[10] >= cutmix_prob) & (
            r[10] < cutmix_prob + mixup_prob
        )

        cutout = (16.0, 14.0, 16.0, 16.0)[kind]
        cutout_size = cutout * (0.65 + 0.35 * fade)
        side = torch.where(
            cutmix, 32.0 * torch.sqrt(r[11]), cutout_size
        ).round()
        left = (32.0 * r[12]).floor() - (side * 0.5).floor()
        top = (32.0 * r[13]).floor() - (side * 0.5).floor()

        mask = (
            (self.col >= left)
            & (self.col < left + side)
            & (self.row >= top)
            & (self.row < top + side)
        )
        mask = mask & (cutmix | ((r[14] < 0.90) & ~mixup))

        partner = x.roll(n // 2, dims=0)
        partner_y = targets.roll(n // 2, dims=0)
        area = mask.float().mean((1, 2)) * cutmix.reshape(n)
        x = torch.where(
            mask.unsqueeze(1), partner * cutmix.unsqueeze(1), x
        )

        mix_weight = (
            0.5 * r[15].square() * mixup
        ).unsqueeze(1)
        x = x + mix_weight * (partner - x)
        area = area + mix_weight.reshape(n)
        y = targets + area[:, None] * (partner_y - targets)

        return x.contiguous(memory_format=torch.channels_last), y


class _EMA:
    def __init__(self, model, classes, variant, device):
        self.model = _WideResNet(
            classes, variant, device.type == "cuda"
        ).to(device=device, memory_format=torch.channels_last)
        self.model.load_state_dict(model.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()

        self.src = [p.detach() for p in model.parameters()]
        self.dst = [p.detach() for p in self.model.parameters()]
        self.src_bn = []
        self.dst_bn = []

        for a, b in zip(model.modules(), self.model.modules()):
            if isinstance(a, nn.BatchNorm2d):
                self.src_bn.extend([a.running_mean, a.running_var])
                self.dst_bn.extend([b.running_mean, b.running_var])

        self.updates = 0

    @torch.no_grad()
    def update(self, progress):
        self.updates += 1
        weight = max(
            2.0 / (self.updates + 2.0),
            0.009 + 0.025 * max(0.0, 1.0 - progress * 2.0),
        )
        torch._foreach_lerp_(self.dst, self.src, weight)
        torch._foreach_lerp_(
            self.dst_bn, self.src_bn, max(weight, 0.025)
        )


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

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _statistics(self, images):
        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for chunk in images.split(1024):
            x = chunk.float().mul_(1.0 / 255.0)
            sums += x.sum((0, 1, 2)).double()
            squares += x.square().sum((0, 1, 2)).double()
        count = len(images) * 1024
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)

    @torch.no_grad()
    def _equalize(self, images):
        result = torch.empty_like(images)
        for start in range(0, len(images), 512):
            batch = images[start:start + 512]
            flat = batch.permute(0, 3, 1, 2).reshape(-1, 1024).long()
            hist = torch.zeros(
                (len(flat), 256), dtype=torch.int32, device=self.device
            )
            hist.scatter_add_(
                1, flat, torch.ones_like(flat, dtype=torch.int32)
            )
            cdf = hist.cumsum(1, dtype=torch.int32)
            last = 255 - (hist.flip(1) > 0).int().argmax(1, keepdim=True)
            step = (1024 - hist.gather(1, last)) // 255
            lut = (cdf - hist + step // 2) // step.clamp_min(1)
            lut = lut.clamp_(0, 255)
            out = torch.where(step > 0, lut.gather(1, flat), flat)
            out = out.reshape(len(batch), 3, 32, 32).permute(0, 2, 3, 1)
            result[start:start + len(batch)].copy_(out)
        return result

    def _train_model(
        self, images, equalized, labels, augment, seed, variant,
        deadline, planned_epochs, first_model,
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        batch = min(256 if cuda else 64, len(images))
        nsteps = max(1, len(images) // batch)
        nclasses = len(self.classes)
        kind = variant % 4

        model = _WideResNet(nclasses, variant, cuda).to(
            device=self.device, memory_format=torch.channels_last
        ).train()
        ema = _EMA(model, nclasses, variant, self.device)

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = (0.19, 0.20, 0.17, 0.18)[kind] * batch / 256.0
        weight_decay = (5e-4, 5e-4, 4e-4, 5e-4)[kind]
        smooth = (0.025, 0.035, 0.020, 0.025)[kind]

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

        static_idx = torch.arange(
            batch, device=self.device, dtype=torch.long
        )
        control = torch.ones(2, device=self.device, dtype=torch.float32)
        graph = None
        graph_stream = torch.cuda.current_stream(self.device) if cuda else None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = augment(
                images.index_select(0, static_idx),
                equalized.index_select(0, static_idx),
                labels.index_select(0, static_idx),
                control,
                variant,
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

        target_epochs = planned_epochs
        own_deadline = deadline
        remaining_models = 0
        epoch_times = []
        step = 0
        epoch = 0
        schedule_progress = 0.0
        last_progress = 0.0
        warm_epochs = 6.0 if cuda else 2.0

        while epoch < target_epochs:
            self._sync()
            t0 = time.monotonic()
            if t0 >= own_deadline - 2.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:nsteps * batch].view(nsteps, batch)
            progress = max(last_progress, epoch / max(1, target_epochs))
            last_progress = progress
            fade = min(1.0, max(0.0, (1.0 - progress) / 0.14))
            strength_scale = 0.72 + 0.28 * fade
            control[0].fill_(fade)
            control[1].fill_(strength_scale)
            finished = True

            for j in range(nsteps):
                if j % 32 == 0 and time.monotonic() >= own_deadline - 2.0:
                    finished = False
                    break

                pos = epoch + j / nsteps
                warm = min(warm_epochs, max(1.0, target_epochs * 0.08))

                if pos < warm:
                    lr = base_lr * (0.04 + 0.96 * pos / warm)
                else:
                    q = (pos - warm) / max(1.0, target_epochs - warm)
                    schedule_progress = max(
                        schedule_progress, min(1.0, q)
                    )
                    lr = base_lr * (
                        0.001
                        + 0.999 * 0.5
                        * (1.0 + math.cos(math.pi * schedule_progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])

                if cuda and step == 8:
                    graph = torch.cuda.CUDAGraph()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.graph(graph, stream=graph_stream):
                        forward_backward()

                if graph is None:
                    forward_backward()
                else:
                    graph.replay()

                optimizer.step()
                step += 1

                if step % 4 == 0:
                    ema.update(progress)

            self._sync()
            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1

            if not finished:
                break

            if first_model and epoch == 5 and cuda:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 12.0)
                affordable = int(available / max(0.001, seconds * 1.045))

                if affordable >= 1500:
                    remaining_models = 4
                elif affordable >= 1130:
                    remaining_models = 3
                elif affordable >= 810:
                    remaining_models = 2
                elif affordable >= 490:
                    remaining_models = 1

                slots = remaining_models + 1
                target_epochs = min(
                    460, max(epoch + 1, (affordable + epoch) // slots)
                )
                own_deadline = min(
                    deadline,
                    now + available / slots + epoch * seconds * 0.5,
                )

            if epoch >= 6 and epoch % 4 == 2:
                seconds = float(np.median(epoch_times[-5:]))
                available = max(0.0, own_deadline - now - 3.0)
                feasible = epoch + int(
                    available / max(0.001, seconds * 1.025)
                )
                if feasible < target_epochs:
                    target_epochs = max(epoch, feasible)

        if step % 4:
            ema.update(last_progress)

        result = ema.model
        result.eval()
        if cuda:
            result.half()

        typical = (
            float(np.median(epoch_times[-5:])) if epoch_times else 1.0
        )

        del graph, optimizer, model, ema, static_idx, control
        return result, remaining_models, typical, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4135.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        if cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        indices = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        labels = F.one_hot(indices, len(self.classes)).float()

        self._statistics(images)
        equalized = self._equalize(images)
        augment = _Augment(self.device, self.mean, self.std)

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                model, remaining, seconds, epochs = self._train_model(
                    images, equalized, labels, augment, int(seed), 0,
                    deadline, 360, True,
                )
                self.models.append(model)
            stream.synchronize()

            for k in range(remaining):
                now = time.monotonic()
                slots = remaining - k
                available = deadline - now - 7.0
                if available < max(20.0, 115.0 * seconds):
                    break

                allocation = available / slots
                target_epochs = min(
                    460, max(1, int(allocation / (seconds * 1.035)))
                )
                variant = k + 1
                with torch.cuda.stream(stream):
                    model, _, measured, completed = self._train_model(
                        images, equalized, labels, augment,
                        int(seed) + 1009 * variant,
                        variant,
                        min(deadline, now + allocation),
                        target_epochs, False,
                    )
                    if completed >= max(40, int(0.60 * target_epochs)):
                        self.models.append(model)
                stream.synchronize()
                seconds = measured

            torch.cuda.current_stream(self.device).wait_stream(stream)
            del stream
        else:
            model, _, _, _ = self._train_model(
                images, equalized, labels, augment, int(seed), 0,
                deadline, 120, False,
            )
            self.models.append(model)

        del images, equalized, labels, indices, augment

        if cuda:
            self._sync()
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = False

        self._prepare_inference()
        return self

    def _inference(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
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
        views = views.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model in self.models:
            logits = model(views).float()
            logits = 0.5 * (logits[:5] + logits[5:])
            logits = logits[0] * 0.60 + logits[1:].sum(0) * 0.10
            total = logits if total is None else total + logits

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
        self._sync()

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
