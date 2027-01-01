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
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * s.sigmoid()[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, use_se):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = _SE(cout) if use_se else nn.Identity()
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
        residual = self.shortcut(x)
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (out.shape[0], 1, 1, 1), device=out.device
            ) < keep
            out = out * mask.to(out.dtype) * (1.0 / keep)
        return F.silu(residual + out)


class _ResNet(nn.Module):
    def __init__(self, classes, variant=0):
        super().__init__()
        if variant % 2 == 0:
            widths = (64, 160, 320, 640)
            depths = (2, 3, 5, 2)
        else:
            widths = (64, 128, 320, 640)
            depths = (2, 4, 6, 2)

        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(),
        )

        blocks = []
        cin = widths[0]
        total = sum(depths)
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.10 * len(blocks) / (total - 1)
                blocks.append(
                    _Block(cin, width, stride, drop, stage >= 1)
                )
                cin = width

        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, images, targets, batch, device, rng):
        self.images = images
        self.targets = targets
        self.batch = batch
        self.device = device

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=device
        ).view(1, 1, 1, 3)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=device
        ).view(1, 1, 1, 3)

        self.row = torch.arange(32, device=device).view(1, 32, 1)
        self.col = torch.arange(32, device=device).view(1, 1, 32)
        self.batchidx = torch.arange(batch, device=device).view(-1, 1, 1)

        axis = (torch.arange(32, device=device).float() - 15.5) / 16.0
        self.gx = axis.view(1, 1, 32)
        self.gy = axis.view(1, 32, 1)

        self.luma = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

        beta_values = rng.beta(0.4, 0.4, size=65536).astype(np.float32)
        self.beta = torch.as_tensor(beta_values, device=device)
        self.strength = torch.ones((), device=device)
        self.p_mix = torch.full((), 0.65, device=device)

    def _random(self, count):
        return torch.rand(
            (count, self.batch, 1, 1), device=self.device
        )

    def __call__(self, indices):
        n = self.batch
        r = self._random(24)
        strength = self.strength

        images = self.images.index_select(0, indices)
        labels = self.targets.index_select(0, indices)

        oy = (r[0] * 9).long()
        ox = (r[1] * 9).long()
        rows = self.row + oy
        cols = torch.where(r[2] < 0.5, self.col, 31 - self.col) + ox

        x = images[self.batchidx, rows, cols].float() * (1.0 / 255.0)

        geo = r[3]
        magnitude = (0.25 + 0.75 * r[4]) * strength
        sign = torch.where(r[5] < 0.5, -1.0, 1.0)

        angle = torch.where(
            geo < 0.16, sign * magnitude * 0.40, 0.0
        )
        shear_x = torch.where(
            (geo >= 0.16) & (geo < 0.24),
            sign * magnitude * 0.27,
            0.0,
        )
        shear_y = torch.where(
            (geo >= 0.24) & (geo < 0.32),
            sign * magnitude * 0.27,
            0.0,
        )
        scale = torch.where(
            (geo >= 0.32) & (geo < 0.42),
            1.0 + sign * magnitude * 0.16,
            1.0,
        )

        cosine = angle.cos() * scale
        sine = angle.sin() * scale
        gx = cosine * self.gx + (shear_x - sine) * self.gy
        gy = (sine + shear_y) * self.gx + cosine * self.gy
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            x.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

        op = r[6].unsqueeze(-1)
        mag = ((0.25 + 0.75 * r[7]) * strength).unsqueeze(-1)
        direction = torch.where(
            r[8] < 0.5, -1.0, 1.0
        ).unsqueeze(-1)
        factor = 1.0 + direction * mag * 0.85

        gray = (x * self.luma).sum(-1, keepdim=True)
        contrast_center = gray.mean((1, 2), keepdim=True)

        y = torch.where(op < 0.15, x * factor, x)
        y = torch.where(
            (op >= 0.15) & (op < 0.30),
            (x - contrast_center) * factor + contrast_center,
            y,
        )
        y = torch.where(
            (op >= 0.30) & (op < 0.46),
            (x - gray) * factor + gray,
            y,
        )

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.05)
        y = torch.where(
            (op >= 0.46) & (op < 0.56),
            x + (auto - x) * mag,
            y,
        )

        threshold = 1.0 - 0.65 * mag
        solar = torch.where(x >= threshold, 1.0 - x, x)
        y = torch.where(
            (op >= 0.56) & (op < 0.65), solar, y
        )

        levels = torch.pow(2.0, (8.0 - 4.0 * mag).round())
        poster = (x * (levels - 1.0)).round() / (levels - 1.0)
        y = torch.where(
            (op >= 0.65) & (op < 0.73), poster, y
        )

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3,
            1,
            1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        sharp = x + (x - blurred) * direction * mag * 1.5
        y = torch.where(
            (op >= 0.73) & (op < 0.85), sharp, y
        )
        y = torch.where(
            (op >= 0.85) & (op < 0.875),
            x + (1.0 - 2.0 * x) * strength,
            y,
        )

        y = y.clamp_(0.0, 1.0)
        y = (y - self.mean) / self.std

        mix_choice = r[9]
        cutmix = mix_choice < self.p_mix * 0.76
        mixup = (mix_choice >= self.p_mix * 0.76) & (
            mix_choice < self.p_mix
        )
        cutout = (~cutmix) & (~mixup) & (r[10] < 0.82 * strength)

        side_mix = (32.0 * r[11].sqrt()).round().long()
        side_out = ((10.0 + 8.0 * r[12]) * strength).round().long()
        side = torch.where(cutmix, side_mix, side_out)

        cy = (32.0 * r[13]).long()
        cx = (32.0 * r[14]).long()
        y0 = (cy - side // 2).clamp_min(0)
        x0 = (cx - side // 2).clamp_min(0)
        y1 = (cy + (side + 1) // 2).clamp_max(32)
        x1 = (cx + (side + 1) // 2).clamp_max(32)

        region = (
            (self.row >= y0)
            & (self.row < y1)
            & (self.col >= x0)
            & (self.col < x1)
        )

        other = y.roll(1, 0)
        other_labels = labels.roll(1, 0)

        beta_idx = (r[15] * 65536).long()
        alpha = self.beta[beta_idx]
        alpha = torch.where(mixup, alpha, 0.0)

        mixed = y + alpha.unsqueeze(-1) * (other - y)
        mixed = torch.where(
            (region & cutmix).unsqueeze(-1), other, mixed
        )
        mixed = mixed.masked_fill(
            (region & cutout).unsqueeze(-1), 0.0
        )

        box_fraction = (
            (y1 - y0).float() * (x1 - x0).float() / 1024.0
        )
        label_weight = torch.where(
            cutmix, box_fraction, alpha
        ).reshape(n, 1)

        targets = labels + label_weight * (other_labels - labels)
        return mixed.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ), targets


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._prediction_graph = None
        self._prediction_input = None
        self._prediction_output = None

    def _make_model(self, variant):
        return _ResNet(
            len(self.classes), variant
        ).to(device=self.device, memory_format=torch.channels_last)

    @staticmethod
    def _ema_tensors(model):
        return [
            t.detach()
            for t in list(model.parameters()) + list(model.buffers())
            if t.is_floating_point()
        ]

    def _train_member(
        self, images, targets, batch, seed, variant, deadline,
        initial_epoch_time, planned_members
    ):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        net = self._make_model(variant)
        ema = self._make_model(variant)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        source = self._ema_tensors(net)
        average = self._ema_tensors(ema)

        decay = []
        no_decay = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        peak_lr = 0.18 * batch / 256.0
        lr_tensor = torch.tensor(
            peak_lr * 0.04, dtype=torch.float32, device=device
        )
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr_tensor if cuda else peak_lr * 0.04,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        augment = _Augment(images, targets, batch, device, rng)
        count = images.shape[0]
        steps = max(1, count // batch)
        static_indices = torch.arange(batch, device=device) % count

        def training_step():
            optimizer.zero_grad(set_to_none=True)
            x, y = augment(static_indices)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = net(x)
                loss = F.cross_entropy(
                    logits.float(), y, label_smoothing=0.045
                )
            loss.backward()
            optimizer.step()
            return loss.detach()

        graph = None
        if cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(8):
                    static_indices.copy_(
                        torch.randperm(count, device=device)[:batch]
                    )
                    training_step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_loss = training_step()
            torch.cuda.synchronize()
            ema.load_state_dict(net.state_dict())
        else:
            static_loss = None

        epoch = 0
        epoch_time = initial_epoch_time
        target_epochs = 360
        warmup_epochs = 8
        phase = 0.0
        elapsed_samples = []
        member_deadline = deadline
        decided = variant != 0
        if decided:
            remaining = max(0.0, deadline - time.monotonic())
            member_deadline = time.monotonic() + remaining / planned_members
            target_epochs = min(
                460, max(1, int(remaining / planned_members /
                                max(epoch_time, 0.01) * 0.97))
            )

        while epoch < target_epochs:
            now = time.monotonic()
            if now >= member_deadline - 3.0:
                break

            if epoch >= warmup_epochs and decided:
                available_epochs = (
                    member_deadline - now - 3.0
                ) / max(epoch_time, 0.01)
                planned_remaining = max(1, target_epochs - epoch)
                effective_remaining = max(
                    1.0, min(float(planned_remaining), available_epochs * 0.985)
                )
                phase = min(
                    1.0, phase + (1.0 - phase) / effective_remaining
                )

            if epoch < warmup_epochs:
                lr = peak_lr * (0.06 + 0.94 * (epoch + 1) / warmup_epochs)
            else:
                lr = peak_lr * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
                )

            if cuda:
                lr_tensor.fill_(lr)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = lr

            tail = max(0.0, min(1.0, (phase - 0.84) / 0.16))
            augment.strength.fill_(1.0 - 0.45 * tail)
            augment.p_mix.fill_(
                (0.66 if variant % 2 == 0 else 0.60) * (1.0 - 0.92 * tail)
            )

            order = torch.randperm(count, device=device)
            complete = True
            ema_rate = min(0.985, 1.0 - 1.0 / (epoch + 2.0))
            if phase > 0.92:
                ema_rate = min(ema_rate, 0.965)

            for step in range(steps):
                static_indices.copy_(
                    order[step * batch:(step + 1) * batch]
                )
                if graph is not None:
                    graph.replay()
                else:
                    static_loss = training_step()

                if step % 5 == 4 or step == steps - 1:
                    with torch.no_grad():
                        torch._foreach_lerp_(average, source, 1.0 - ema_rate)

                if step % 32 == 31:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= member_deadline - 3.0:
                        complete = False
                        break

            if cuda:
                torch.cuda.synchronize()

            duration = time.monotonic() - now
            epoch += 1

            if complete:
                elapsed_samples.append(duration)
                if len(elapsed_samples) > 12:
                    elapsed_samples.pop(0)
                epoch_time = float(np.median(elapsed_samples))

            if not decided and epoch >= 4:
                remaining = max(0.0, deadline - time.monotonic())
                capacity = remaining / max(epoch_time, 0.01)
                if capacity >= 940:
                    planned_members = 3
                elif capacity >= 565:
                    planned_members = 2
                else:
                    planned_members = 1

                member_deadline = time.monotonic() + (
                    remaining / planned_members
                )
                target_epochs = min(
                    460,
                    max(
                        epoch + 1,
                        epoch + int(capacity * 0.975 / planned_members),
                    ),
                )
                decided = True

            if not complete or phase >= 1.0:
                break

        if cuda:
            torch.cuda.synchronize()

        ema.eval()
        del graph, optimizer, net, source, average, augment
        return ema, epoch_time, planned_members

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4090.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)

        self.models = []
        self._prediction_graph = None
        self._prediction_input = None
        self._prediction_output = None

        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        encoded = np.asarray(encoded, dtype=np.int64).reshape(-1)

        if len(self.classes) == 1:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        targets = F.one_hot(
            labels, num_classes=len(self.classes)
        ).float()

        images = F.pad(
            images.permute(0, 3, 1, 2),
            (4, 4, 4, 4),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous()

        batch = min(256 if cuda else 64, len(encoded))
        epoch_time = 10.0
        planned_members = 1
        variant = 0

        while variant < planned_members:
            remaining_members = planned_members - variant
            remaining_time = deadline - time.monotonic()

            if variant > 0 and remaining_time < max(
                60.0, 80.0 * epoch_time
            ):
                break

            model, epoch_time, member_count = self._train_member(
                images,
                targets,
                batch,
                seed + 1009 * variant,
                variant,
                deadline,
                epoch_time,
                remaining_members,
            )

            if variant == 0:
                planned_members = member_count

            self.models.append(model)
            variant += 1

            if cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        del images, targets, labels

        self._mean = torch.tensor(
            [0.5071, 0.4867, 0.4408],
            device=self.device,
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2675, 0.2565, 0.2761],
            device=self.device,
        ).view(1, 3, 1, 1)

        if cuda:
            torch.cuda.empty_cache()
            self._prepare_prediction_graph()

        return self

    def _single_scores(self, image):
        x = image.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
        x = (x - self._mean) / self._std
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")

        views = torch.cat(
            [
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ],
            dim=0,
        )
        views = torch.cat(
            (views, views.flip(3)), dim=0
        ).contiguous(memory_format=torch.channels_last)

        total = None
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
            cache_enabled=False,
        ):
            for model in self.models:
                logits = model(views).float()
                logits = (logits[:5] + logits[5:]) * 0.5
                scores = logits[0] * 0.68 + logits[1:].mean(0) * 0.32
                total = scores if total is None else total + scores

        return total.argmax().reshape(1)

    @torch.inference_mode()
    def _prepare_prediction_graph(self):
        self._prediction_input = torch.zeros(
            (1, 32, 32, 3),
            dtype=torch.uint8,
            device=self.device,
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(5):
                self._single_scores(self._prediction_input)

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self._prediction_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._prediction_graph, stream=stream):
            self._prediction_output = self._single_scores(
                self._prediction_input
            )

        self._prediction_graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]

        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes) == 1:
            return np.full(count, self.classes[0], dtype=np.int64)

        images = torch.as_tensor(
            np.ascontiguousarray(X),
            dtype=torch.uint8,
            device=self.device,
        )

        if self._prediction_graph is not None:
            if count == 1:
                self._prediction_input.copy_(images)
                self._prediction_graph.replay()
                indices = self._prediction_output.cpu().numpy()
            else:
                results = torch.empty(
                    count, device=self.device, dtype=torch.long
                )
                for i in range(count):
                    self._prediction_input.copy_(images[i:i + 1])
                    self._prediction_graph.replay()
                    results[i:i + 1].copy_(self._prediction_output)
                indices = results.cpu().numpy()
        else:
            indices = torch.cat(
                [self._single_scores(images[i:i + 1]) for i in range(count)]
            ).cpu().numpy()

        return self.classes[indices]
