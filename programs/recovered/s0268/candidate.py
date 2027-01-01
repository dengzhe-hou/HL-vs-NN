import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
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
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * (mask / keep)
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, drop=0.06):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                p = drop * len(layers) / max(1, 3 * blocks - 1)
                layers.append(_WideBlock(cin, cout, stride, p))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean((2, 3)))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self.weights = []
        self._graph = None

    def _initialize_augmentation(self):
        d = self.device
        axis = torch.arange(32, device=d, dtype=torch.float32)
        self._xx = (axis.view(1, 1, 32) - 15.5)
        self._yy = (axis.view(1, 32, 1) - 15.5)
        self._col = axis.view(1, 1, 32)
        self._row = axis.view(1, 32, 1)
        self._gray = torch.tensor(
            [0.299, 0.587, 0.114], device=d
        ).view(1, 3, 1, 1)

    def _geometry(self, x, strength):
        n = x.shape[0]
        r = torch.rand((10, n, 1, 1), device=self.device)
        dx = torch.floor(r[0] * 9) - 4
        dy = torch.floor(r[1] * 9) - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)

        choice = r[3]
        angle = (
            (r[4] * 2 - 1) * (0.42 * strength)
            * (choice < 0.16)
        )
        shear_x = (
            (r[5] * 2 - 1) * (0.27 * strength)
            * ((choice >= 0.16) & (choice < 0.25))
        )
        shear_y = (
            (r[6] * 2 - 1) * (0.27 * strength)
            * ((choice >= 0.25) & (choice < 0.34))
        )
        scale = 1.0 + (
            (r[7] * 2 - 1) * (0.13 * strength)
            * ((choice >= 0.34) & (choice < 0.44))
        )
        extra = ((choice >= 0.44) & (choice < 0.51))
        dx = dx + torch.round((r[8] * 2 - 1) * 5 * strength) * extra
        dy = dy + torch.round((r[9] * 2 - 1) * 5 * strength) * extra

        c = angle.cos() * scale
        s = angle.sin() * scale
        gx = (c * self._xx + (shear_x - s) * self._yy) * flip + dx
        gy = (s + shear_y) * self._xx + c * self._yy + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 15.5)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=True
        )

    def _photometric(self, x, strength):
        n = len(x)
        r = torch.rand((9, n, 1, 1, 1), device=self.device)
        op = r[0]
        magnitude = (0.35 + 0.65 * r[1]) * strength
        sign = torch.where(r[2] < 0.5, -1.0, 1.0)
        delta = magnitude * sign
        gray = (x * self._gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        x = torch.where(
            op < 0.17,
            x * (1.0 + 0.65 * delta),
            x
        )
        x = torch.where(
            (op >= 0.17) & (op < 0.34),
            avg + (x - avg) * (1.0 + 0.75 * delta),
            x
        )
        x = torch.where(
            (op >= 0.34) & (op < 0.51),
            gray + (x - gray) * (1.0 + 0.85 * delta),
            x
        )

        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.04)
        x = torch.where(
            (op >= 0.51) & (op < 0.61),
            torch.lerp(x, auto, magnitude),
            x
        )

        threshold = 1.0 - 0.65 * magnitude
        solar = torch.where(x >= threshold, 1.0 - x, x)
        x = torch.where(
            (op >= 0.61) & (op < 0.67), solar, x
        )
        levels = torch.where(r[3] < 0.5, 15.0, 31.0)
        poster = torch.round(x * levels) / levels
        x = torch.where(
            (op >= 0.67) & (op < 0.73), poster, x
        )

        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            (op >= 0.73) & (op < 0.83),
            x + (x - blur) * (1.4 * delta),
            x
        )
        x = torch.where(
            (op >= 0.83) & (op < 0.865), gray, x
        )
        x = torch.where(
            (op >= 0.865) & (op < 0.88), 1.0 - x, x
        )

        brightness = (r[4] - 0.5) * (0.20 * strength)
        contrast = 1.0 + (r[5] - 0.5) * (0.32 * strength)
        x = torch.where(
            r[6] < 0.55,
            (x - 0.5) * contrast + 0.5 + brightness,
            x
        )
        color = (r[7] - 0.5) * (0.48 * strength)
        x = torch.where(
            r[8] < 0.25,
            x + (x - gray) * color,
            x
        )
        return x.clamp_(0.0, 1.0)

    def _cutout(self, x, size, probability):
        n = x.shape[0]
        center = torch.randint(
            0, 32, (2, n, 1, 1), device=self.device
        )
        enabled = torch.rand(
            (n, 1, 1), device=self.device
        ) < probability
        inside = (
            (self._row >= center[0] - size // 2)
            & (self._row < center[0] + (size + 1) // 2)
            & (self._col >= center[1] - size // 2)
            & (self._col < center[1] + (size + 1) // 2)
            & enabled
        )
        return x.masked_fill_(inside.unsqueeze(1), 0.0)

    def _augment(self, images, labels, progress, rng, variant):
        strength = min(1.0, 0.55 + progress * 4.5)
        if progress > 0.88:
            strength *= 1.0 - 0.35 * (progress - 0.88) / 0.12

        x = self._geometry(images, strength)
        x = self._photometric(x, strength)
        x = (x - self.mean) * self.invstd

        mixing = min(1.0, max(0.0, (0.93 - progress) / 0.15))
        mixing *= min(1.0, 0.5 + progress * 6.0)
        cutmix_prob = (0.36 if variant == 0 else 0.28) * mixing
        mixup_prob = (0.08 if variant == 0 else 0.13) * mixing
        choice = rng.random()
        y = labels

        if choice < cutmix_prob:
            perm = torch.randperm(len(x), device=self.device)
            lam = rng.beta(1.0, 1.0)
            side = max(1, int(round(32 * math.sqrt(1.0 - lam))))
            cx = int(rng.integers(32))
            cy = int(rng.integers(32))
            x1 = max(0, cx - side // 2)
            x2 = min(32, cx + (side + 1) // 2)
            y1 = max(0, cy - side // 2)
            y2 = min(32, cy + (side + 1) // 2)
            x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
            fraction = (x2 - x1) * (y2 - y1) / 1024.0
            y = torch.lerp(labels, labels[perm], fraction)
        elif choice < cutmix_prob + mixup_prob:
            perm = torch.randperm(len(x), device=self.device)
            lam = float(rng.beta(0.25, 0.25))
            x = torch.lerp(x, x[perm], lam)
            y = torch.lerp(labels, labels[perm], lam)
        else:
            size = 16 if variant == 0 else 14
            probability = 0.9
            if progress > 0.92:
                probability *= 1.0 - 0.6 * (progress - 0.92) / 0.08
            x = self._cutout(x, size, probability)

        return x.contiguous(memory_format=torch.channels_last), y

    @staticmethod
    def _ema_tensors(net):
        return [
            t.detach() for t in net.state_dict().values()
            if t.is_floating_point()
        ]

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_model(self, images, targets, seed, width, blocks,
                     desired_epochs, deadline, variant, estimated_epoch=None):
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"
        batch_size = 256 if cuda else 128
        n = len(images)
        batch_size = min(batch_size, n)
        steps = (n + batch_size - 1) // batch_size
        net = _WideResNet(
            len(self.classes), width, blocks,
            drop=0.075 if variant == 0 else 0.055
        ).to(self.device, memory_format=torch.channels_last)

        ema = _WideResNet(
            len(self.classes), width, blocks,
            drop=0.0
        ).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        source = self._ema_tensors(net)
        shadow = self._ema_tensors(ema)

        decay = []
        no_decay = []
        for p in net.parameters():
            (decay if p.ndim > 1 else no_decay).append(p)

        max_lr = 0.16 * batch_size / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=max_lr, momentum=0.9, nesterov=True,
            fused=True if cuda else None
        )

        epoch = 0
        update = 0
        ema_updates = 0
        epoch_times = []
        planned_epochs = desired_epochs
        if estimated_epoch is not None:
            planned_epochs = min(
                desired_epochs,
                max(1, int((deadline - time.monotonic()) /
                           (estimated_epoch * 1.03)))
            )

        progress_floor = 0.0
        self._sync()

        while epoch < planned_epochs:
            epoch_start = time.monotonic()
            if epoch_start >= deadline:
                break

            if epoch_times:
                recent = float(np.median(epoch_times[-8:]))
                remaining = deadline - epoch_start
                if remaining < recent * 1.03:
                    break
                available = max(1, int(remaining / (recent * 1.025)))
                if epoch >= 2:
                    planned_epochs = min(
                        desired_epochs, epoch + available
                    )

            order = torch.randperm(n, device=self.device)
            if n % batch_size == 1 and n > batch_size:
                order = torch.cat((order, order[:1]))

            epoch_progress = max(
                progress_floor, epoch / max(1, planned_epochs)
            )
            end_progress = max(
                epoch_progress,
                (epoch + 1) / max(1, planned_epochs)
            )
            end_progress = min(1.0, end_progress)
            interrupted = False

            for step, idx in enumerate(order.split(batch_size)):
                if step % 32 == 0 and step > 0:
                    if time.monotonic() >= deadline - 2.0:
                        self._sync()
                        interrupted = True
                        break

                progress = epoch_progress + (
                    end_progress - epoch_progress
                ) * step / max(1, steps)
                warmup_epochs = min(5.0, max(1.0, planned_epochs * 0.06))
                position = epoch + step / max(1, steps)
                if position < warmup_epochs:
                    lr = max_lr * (0.08 + 0.92 * position / warmup_epochs)
                else:
                    warm_fraction = warmup_epochs / max(1, planned_epochs)
                    phase = (progress - warm_fraction) / max(
                        1e-8, 1.0 - warm_fraction
                    )
                    phase = min(1.0, max(0.0, phase))
                    lr = max_lr * (
                        0.002 + 0.998 * 0.5 *
                        (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = self._augment(
                    images[idx], targets[idx], progress, rng, variant
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), y)

                loss.backward()
                optimizer.step()
                update += 1

                if update % 4 == 0:
                    ema_updates += 1
                    ema_decay = min(
                        0.982, (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(shadow, source, 1.0 - ema_decay)

            self._sync()
            duration = time.monotonic() - epoch_start
            if interrupted:
                break

            epoch_times.append(duration)
            progress_floor = end_progress
            epoch += 1

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        optimizer.zero_grad(set_to_none=True)
        del optimizer, net, source, shadow
        ema.eval()
        if cuda:
            ema.to(dtype=torch.bfloat16)
        self._sync()

        typical = float(np.median(epoch_times[-8:])) if epoch_times else 0.0
        return ema, epoch, typical

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4110.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self.weights = []
        self._graph = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.invstd = images.std(
            (0, 2, 3), keepdim=True, correction=0
        ).clamp_min_(1e-4).reciprocal_()
        self._initialize_augmentation()

        labels = torch.as_tensor(
            labels.reshape(-1), device=self.device, dtype=torch.long
        )
        targets = F.one_hot(labels, len(self.classes)).float()
        targets.mul_(0.96).add_(0.04 / len(self.classes))

        width = 8 if cuda else 2
        blocks = 4 if cuda else 2
        desired = 260 if cuda else 100
        model, epochs, epoch_time = self._train_model(
            images, targets, seed, width, blocks, desired,
            deadline, 0
        )
        self.models.append(model)
        self.weights.append(1.0)

        if cuda and epoch_time > 0 and epochs >= 100:
            for variant in (1, 2):
                remaining = deadline - time.monotonic()
                if remaining < 95 * epoch_time * 0.63:
                    break
                if remaining >= 170 * epoch_time:
                    next_width = 8
                    estimate = epoch_time
                else:
                    next_width = 6
                    estimate = epoch_time * 0.70

                possible = int(remaining / (estimate * 1.05))
                if possible < 95:
                    break
                desired = min(240, possible)
                next_model, trained, actual_time = self._train_model(
                    images, targets, seed + 1009 * variant,
                    next_width, 4, desired, deadline,
                    variant % 2, estimate
                )
                if trained >= 80:
                    self.models.append(next_model)
                    weight = min(1.0, 0.65 + trained / 600.0)
                    if next_width < 8:
                        weight *= 0.92
                    self.weights.append(weight)
                else:
                    del next_model
                    break
                if actual_time > 0:
                    epoch_time = actual_time * (
                        1.0 if next_width == 8 else 1.0 / 0.70
                    )

        del images, targets, labels
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
        self._prepare_inference()
        return self

    def _forward_one(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.invstd
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=0
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.to(
            dtype=self._infer_dtype, memory_format=torch.channels_last
        )
        result = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float()
            logits = (logits[:5] + logits[5:]) * 0.5
            logits = logits[0] * 0.5 + logits[1:].sum(0) * 0.125
            logits = logits * weight
            result = logits if result is None else result + logits
        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        cuda = self.device.type == "cuda"
        self._infer_dtype = torch.bfloat16 if cuda else torch.float32
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self._graph = None
        if cuda:
            torch.backends.cudnn.benchmark = False
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._output = self._forward_one(self._input)
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._output = self._forward_one(self._input)
            self._graph.replay()
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if n == 1:
            image = torch.from_numpy(np.ascontiguousarray(X))
            self._input.copy_(image)
            if self._graph is not None:
                self._graph.replay()
                index = self._output.item()
            else:
                index = self._forward_one(self._input).item()
            return self.classes[np.array([index], dtype=np.int64)]

        indices = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            end = min(n, start + 256)
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:end]), device=self.device
            )
            out = torch.empty(
                end - start, dtype=torch.long, device=self.device
            )
            for j in range(end - start):
                if self._graph is not None:
                    self._input.copy_(images[j:j + 1])
                    self._graph.replay()
                    out[j].copy_(self._output)
                else:
                    out[j] = self._forward_one(images[j:j + 1])
            indices[start:end] = out.cpu().numpy()
        return self.classes[indices]
