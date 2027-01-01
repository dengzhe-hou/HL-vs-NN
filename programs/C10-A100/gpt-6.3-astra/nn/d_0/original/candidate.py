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
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop_path, use_se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if use_se else nn.Identity()
        self.drop_path = drop_path

    def forward(self, x):
        y = F.silu(self.bn1(x))
        skip = self.shortcut(y) if self.shortcut is not None else x
        y = self.conv1(y)
        y = self.conv2(F.silu(self.bn2(y)))
        y = self.se(y)
        if self.training and self.drop_path > 0:
            keep = 1.0 - self.drop_path
            mask = torch.rand(
                (y.shape[0], 1, 1, 1), device=y.device
            ) < keep
            y = y * mask.to(y.dtype) / keep
        return skip + y


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, drop_path=0.10,
                 use_se=True):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        layers = []
        channels = 64
        for stage, out in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop_path * (stage * blocks + j) / (3 * blocks - 1)
                layers.append(_Block(
                    channels, out, stride, rate, use_se and stage > 0
                ))
                channels = out
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(channels)
        self.head = nn.Linear(channels, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std, batch):
        self.device = device
        self.mean = mean
        self.std = std
        self.batch = batch
        self.axis = torch.arange(32, device=device)
        self.rows = self.axis[None, :, None]
        self.cols = self.axis[None, None, :]
        self.index = torch.arange(batch, device=device)[:, None, None]
        self.xcoord = self.cols.float() - 15.5
        self.ycoord = self.rows.float() - 15.5
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)
        self.values = torch.arange(
            256, device=device, dtype=torch.float32
        ).view(1, 1, 256)
        policies = [
            ((1, .1, 7), (2, .2, 6)),
            ((3, .7, 2), (4, .3, 9)),
            ((5, .8, 1), (5, .9, 3)),
            ((6, .5, 8), (7, .7, 9)),
            ((8, .5, 0), (9, .9, 0)),
            ((6, .2, 7), (10, .3, 7)),
            ((11, .4, 3), (12, .6, 7)),
            ((5, .3, 9), (12, .7, 9)),
            ((9, .6, 0), (9, .5, 0)),
            ((2, .6, 7), (5, .6, 5)),
            ((11, .7, 7), (4, .5, 8)),
            ((9, .3, 0), (8, .4, 0)),
            ((7, .4, 3), (5, .2, 6)),
            ((12, .9, 6), (11, .2, 8)),
            ((13, .5, 2), (1, .0, 0)),
            ((9, .2, 0), (8, .6, 0)),
            ((9, .2, 0), (9, .6, 0)),
            ((11, .9, 9), (9, .6, 0)),
            ((8, .8, 0), (13, .2, 8)),
            ((12, .1, 3), (11, .7, 0)),
            ((13, .4, 5), (8, .9, 0)),
            ((7, .9, 9), (7, .7, 9)),
            ((8, .9, 0), (9, .8, 0)),
            ((9, .8, 0), (1, .1, 0)),
            ((7, .7, 9), (8, .9, 0)),
        ]
        self.policies = torch.tensor(
            policies, device=device, dtype=torch.float32
        )

    def _equalize(self, x):
        n = x.shape[0]
        pixels = x.round().long().reshape(n, 1024, 3).transpose(1, 2)
        hist = torch.zeros(
            (n, 3, 256), dtype=torch.float32, device=x.device
        )
        hist.scatter_add_(2, pixels, torch.ones_like(pixels, dtype=torch.float32))
        nonzero = hist > 0
        last = (nonzero * self.values).amax(2, keepdim=True).long()
        step = ((1024.0 - hist.gather(2, last)) / 255.0).floor()
        lut = (
            (hist.cumsum(2) - hist + (step / 2).floor())
            / step.clamp_min(1)
        ).floor().clamp_(0, 255)
        lut = torch.where(step > 0, lut, self.values)
        return lut.gather(2, pixels).transpose(1, 2).reshape(n, 32, 32, 3)

    def _policy_op(self, x, p, indices):
        n = x.shape[0]
        op = p[:, 0].long()
        active = torch.rand(n, device=x.device) < p[:, 1]
        op = torch.where(active, op, 0)
        mag = p[:, 2] / 9.0
        sign = torch.where(
            torch.rand(n, device=x.device) < 0.5, -1.0, 1.0
        )
        signed = mag * sign
        angle = (signed * (math.pi / 6) * (op == 3))[:, None, None]
        shear = (signed * 0.3 * (op == 6))[:, None, None]
        dx = (signed * 12.0 * (op == 4))[:, None, None]
        dy = (signed * 12.0 * (op == 7))[:, None, None]
        cosine = angle.cos()
        sine = angle.sin()
        xx = (
            cosine * self.xcoord + sine * self.ycoord + 15.5 - dx
        ).round().long()
        yy = (
            (shear - sine) * self.xcoord + cosine * self.ycoord + 15.5 - dy
        ).round().long()
        valid = (xx >= 0) & (xx < 32) & (yy >= 0) & (yy < 32)
        transformed = x[indices, yy.clamp(0, 31), xx.clamp(0, 31)]
        x = torch.where(valid[..., None], transformed, self.mean)

        op = op[:, None, None, None]
        signed = signed[:, None, None, None]
        mag = mag[:, None, None, None]
        factor = 1.0 + signed * 0.9

        gray = (x * self.gray_weights).sum(3, keepdim=True)
        contrast = gray.mean((1, 2), keepdim=True)
        base = torch.where(op == 11, gray, contrast)
        enhanced = base + factor * (x - base)
        out = torch.where((op == 11) | (op == 2), enhanced, x)
        out = torch.where(op == 12, x * factor, out)
        out = torch.where(op == 1, 255.0 - x, out)
        out = torch.where(
            (op == 13) & (x >= 256.0 * (1.0 - mag)), 255.0 - x, out
        )

        levels = torch.pow(2.0, (mag * 4.0).round())
        posterized = (x / levels).floor() * levels
        out = torch.where(op == 10, posterized, out)

        lower = x.amin((1, 2), keepdim=True)
        upper = x.amax((1, 2), keepdim=True)
        stretched = (x - lower) * (255.0 / (upper - lower).clamp_min(1))
        out = torch.where((op == 8) & (upper > lower), stretched, out)

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        smooth = (9.0 * blurred + 4.0 * x) / 13.0
        sharp = smooth + factor * (x - smooth)
        out = torch.where(op == 5, sharp, out)

        equalized = self._equalize(x)
        out = torch.where(op == 9, equalized, out)
        return out.clamp_(0.0, 255.0)

    def __call__(self, padded, labels, idx, strength, mix_probability,
                 cutout_size):
        n = idx.shape[0]
        ii = self.index[:n]
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = self.rows + offset[0]
        cols = torch.where(flip, 31 - self.cols, self.cols) + offset[1]
        x = padded[idx[:, None, None], rows, cols].float()
        y = labels[idx]

        if strength > 0:
            selected = torch.randint(
                self.policies.shape[0], (n,), device=self.device
            )
            policies = self.policies[selected]
            if strength < 1:
                policies[:, :, 1].mul_(strength)
            x = self._policy_op(x, policies[:, 0], ii)
            x = self._policy_op(x, policies[:, 1], ii)

        x = (x - self.mean) / self.std

        if mix_probability > 0:
            perm = torch.randperm(n, device=self.device)
            mix = torch.rand((n, 1, 1), device=self.device) < mix_probability
            length = (
                32.0 * torch.rand((n, 1, 1), device=self.device).sqrt()
            ).round().long()
            cx = torch.randint(32, (n, 1, 1), device=self.device)
            cy = torch.randint(32, (n, 1, 1), device=self.device)
            left = cx - length // 2
            top = cy - length // 2
            patch = (
                (self.cols >= left) & (self.cols < left + length)
                & (self.rows >= top) & (self.rows < top + length)
                & mix
            )
            x = torch.where(patch[..., None], x[perm], x)
            lam = patch.float().mean((1, 2))[:, None]
            y = y + lam * (y[perm] - y)
        else:
            mix = torch.zeros((n, 1, 1), dtype=torch.bool, device=self.device)

        if cutout_size > 0:
            center = torch.randint(32, (2, n, 1, 1), device=self.device)
            left = center[0] - cutout_size // 2
            top = center[1] - cutout_size // 2
            cut = (
                (self.cols >= left) & (self.cols < left + cutout_size)
                & (self.rows >= top) & (self.rows < top + cutout_size)
                & ~mix
            )
            x.masked_fill_(cut[..., None], 0.0)

        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_model(self, config):
        model = _WideResNet(len(self.classes), **config)
        return model.to(
            device=self.device, memory_format=torch.channels_last
        )

    def _train_model(self, padded, labels, augment, config, member,
                     deadline, maximum_epochs, choose_duration):
        cuda = self.device.type == "cuda"
        batch = self.batch
        n = len(labels)
        steps = max(1, n // batch)
        model = self._make_model(config)
        model.train()
        ema = self._make_model(config)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False).eval()

        decay_params = []
        no_decay_params = []
        for param in model.parameters():
            if param.ndim > 1:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=0.01,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        src_params = [p.detach() for p in model.parameters()]
        dst_params = list(ema.parameters())
        src_buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        dst_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]

        base_lr = 0.1 * batch / 128.0
        base_lr = min(base_lr, 0.4)
        if member % 2:
            base_lr *= 0.90
        warmup = 6
        epoch_times = []
        target_epochs = maximum_epochs
        chosen = not choose_duration
        total_updates = 0
        epoch = 0
        progress = 0.0
        smoothing = 0.055 if member % 2 == 0 else 0.035
        mix_probability = 0.22 if member % 2 == 0 else 0.42
        cutout_size = 16 if member % 2 == 0 else 14
        strength = 1.0 if member % 2 == 0 else 0.90
        own_deadline = deadline
        ema_updates = 0

        while epoch < target_epochs:
            now = time.monotonic()
            if now >= own_deadline - 8.0:
                break
            if epoch_times:
                estimate = float(np.median(epoch_times[-5:]))
                if now + estimate * 1.15 + 5.0 >= own_deadline:
                    break
            start_epoch = now
            order = torch.randperm(n, device=self.device)
            if n >= batch:
                batches = order[:steps * batch].view(steps, batch)
            else:
                batches = order.view(1, -1)

            if epoch >= warmup:
                planned = max(1, target_epochs - epoch)
                remaining = planned
                if len(epoch_times) >= 3:
                    estimate = float(np.mean(epoch_times[-4:]))
                    remaining = min(
                        planned,
                        max(1, int((own_deadline - now - 6.0)
                                   / max(estimate, 1e-6)))
                    )
                delta = (1.0 - progress) / remaining
            else:
                delta = 0.0

            if progress > 0.94:
                current_mix = 0.0
                current_strength = 0.65 * strength
                current_cut = 10
            elif progress > 0.84:
                current_mix = mix_probability * 0.5
                current_strength = strength
                current_cut = cutout_size
            else:
                current_mix = mix_probability
                current_strength = strength
                current_cut = cutout_size

            stopped = False
            for j, idx in enumerate(batches):
                if epoch < warmup:
                    lr = base_lr * (
                        0.06 + 0.94 * (epoch + (j + 1) / steps) / warmup
                    )
                else:
                    phase = min(1.0, progress + delta * (j + 1) / steps)
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = augment(
                    padded, labels, idx, current_strength,
                    current_mix, current_cut
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.float(), y, label_smoothing=smoothing
                    )
                loss.backward()
                optimizer.step()
                total_updates += 1

                if total_updates % 4 == 0:
                    ema_updates += 1
                    decay = min(
                        0.985,
                        (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            dst_params, src_params, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            dst_buffers, src_buffers, 1.0 - decay
                        )

                if j % 24 == 23:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= own_deadline - 7.0:
                        stopped = True
                        break

            if cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - start_epoch
            epoch_times.append(elapsed)
            epoch += 1
            progress = min(1.0, progress + delta)

            if not chosen and epoch >= 5:
                estimate = float(np.median(epoch_times[1:]))
                remaining_time = deadline - time.monotonic() - 12.0
                capacity = epoch + int(remaining_time / max(estimate, 1e-6))
                if capacity >= 660:
                    members = 3
                elif capacity >= 420:
                    members = 2
                else:
                    members = 1
                target_epochs = min(
                    maximum_epochs,
                    max(epoch + 1, int(0.975 * capacity / members))
                )
                if members > 1:
                    own_deadline = min(
                        deadline,
                        time.monotonic()
                        + remaining_time / members
                        + estimate * 2.0
                    )
                chosen = True

            if stopped:
                break

        if ema_updates == 0:
            ema.load_state_dict(model.state_dict())
        ema.eval()
        return ema, epoch, epoch_times

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device,
            dtype=torch.uint8
        )
        n = len(images)
        self.batch = min(512 if cuda else 64, n)

        mean = images.float().mean((0, 1, 2), keepdim=True)
        std = images.float().std(
            (0, 1, 2), correction=0, keepdim=True
        ).clamp_min_(1.0)
        self.mean = mean
        self.std = std
        padded = F.pad(
            images.permute(0, 3, 1, 2).float(),
            (4, 4, 4, 4), mode="reflect"
        ).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

        targets = torch.as_tensor(
            inverse.reshape(-1), device=self.device, dtype=torch.long
        )
        labels = F.one_hot(targets, num_classes=len(self.classes)).float()
        augment = _Augment(self.device, mean, std, self.batch)
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        configs = [
            dict(width=8, blocks=4, drop_path=0.10, use_se=True),
            dict(width=8, blocks=4, drop_path=0.08, use_se=False),
            dict(width=8, blocks=4, drop_path=0.12, use_se=True),
        ]
        if not cuda:
            configs = [
                dict(width=2, blocks=2, drop_path=0.04, use_se=False)
            ]

        previous_times = None
        for member, config in enumerate(configs):
            now = time.monotonic()
            if member > 0:
                estimate = float(np.median(previous_times[-8:]))
                available = int((deadline - now - 15.0) / max(estimate, 1e-6))
                if available < 135:
                    break
                if member == 1 and available >= 405:
                    max_epochs = min(340, int(available * 0.49))
                    member_deadline = now + (deadline - now) * 0.5
                else:
                    max_epochs = min(360, int(available * 0.97))
                    member_deadline = deadline
            else:
                max_epochs = 360 if cuda else 12
                member_deadline = deadline

            torch.manual_seed(seed + 1009 * member)
            model, epochs, times = self._train_model(
                padded, labels, augment, config, member,
                member_deadline, max_epochs, member == 0 and cuda
            )
            if epochs == 0 and self.models:
                break
            self.models.append(model)
            previous_times = times
            if not times:
                break
            if cuda:
                torch.cuda.synchronize()

        del padded, labels, images, targets, augment

        self.infer_dtype = torch.float16 if cuda else torch.float32
        for model in self.models:
            model.eval()
            model.requires_grad_(False)
            model.to(dtype=self.infer_dtype, memory_format=torch.channels_last)

        self._tta_weights = torch.tensor(
            [0.25, 0.25, 0.0625, 0.0625, 0.0625,
             0.0625, 0.0625, 0.0625, 0.0625, 0.0625],
            device=self.device, dtype=torch.float32
        ).view(10, 1, 1)

        if cuda:
            self._prepare_graph()
        return self

    def _infer(self, images):
        n = images.shape[0]
        x = ((images.float() - self.mean) / self.std).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [
            x,
            padded[:, :, 0:32, 2:34],
            padded[:, :, 4:36, 2:34],
            padded[:, :, 2:34, 0:32],
            padded[:, :, 2:34, 4:36],
        ]
        stacked = torch.stack(views, dim=0)
        stacked = torch.stack(
            (stacked, stacked.flip(-1)), dim=1
        ).reshape(10 * n, 3, 32, 32)
        stacked = stacked.to(
            dtype=self.infer_dtype, memory_format=torch.channels_last
        )
        scores = None
        for model in self.models:
            logits = model(stacked).float().reshape(10, n, -1)
            logits = (logits * self._tta_weights).sum(0)
            scores = logits if scores is None else scores + logits
        return scores.argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer(self._graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._infer(self._graph_input)
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(X) == 1 and self._graph is not None:
            source = torch.from_numpy(np.ascontiguousarray(X))
            self._graph_input.copy_(source)
            self._graph.replay()
            result = self._graph_output.cpu().numpy()
            return self.classes[result]

        outputs = []
        for i in range(0, len(X), 64):
            images = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 64]),
                device=self.device, dtype=torch.uint8
            )
            outputs.append(self._infer(images).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
