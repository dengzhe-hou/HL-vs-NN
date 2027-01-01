import os
import time
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )

    def forward(self, x):
        h = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.bn2(h)))
        return h + residual


class _WideResNet(nn.Module):
    def __init__(self, num_classes, width=8, depth=4):
        super().__init__()
        channels = (16, 16 * width, 32 * width, 64 * width)
        self.stem = nn.Conv2d(3, channels[0], 3, 1, 1, bias=False)
        blocks = []
        for stage in range(3):
            for j in range(depth):
                cin = channels[stage] if j == 0 else channels[stage + 1]
                cout = channels[stage + 1]
                stride = 2 if stage > 0 and j == 0 else 1
                blocks.append(_WideBlock(cin, cout, stride))
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(channels[-1])
        self.head = nn.Linear(channels[-1], num_classes)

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

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x))
        return self.head(x.mean(dim=(2, 3)))


class _Augment:
    def __init__(self, device, batch, num_classes, mean, std, variant):
        self.device = device
        self.batch = batch
        self.num_classes = num_classes
        self.mean = mean
        self.std = std
        self.variant = variant

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.xx = axis.view(1, 1, 32)
        self.yy = axis.view(1, 32, 1)
        self.gx = (self.xx - 15.5) / 16.0
        self.gy = (self.yy - 15.5) / 16.0
        self.strength = torch.ones((), device=device)
        self.luma = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

    def __call__(self, images, labels):
        b = images.shape[0]
        r = torch.rand((25, b, 1, 1), device=self.device)
        strength = self.strength

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        geom = torch.floor(r[3] * 9.0)
        magnitude = (0.35 + 0.65 * r[4]) * strength
        signed = torch.where(r[5] < 0.5, -magnitude, magnitude)
        angle = torch.where(geom < 1, signed * 0.42, 0.0)
        ca = torch.cos(angle)
        sa = torch.sin(angle)
        shear_x = torch.where(geom == 1, signed * 0.25, 0.0)
        shear_y = torch.where(geom == 2, signed * 0.25, 0.0)
        dx = dx + torch.where(geom == 3, signed * 0.43, 0.0)
        dy = dy + torch.where(geom == 4, signed * 0.43, 0.0)

        gx = self.gx * flip
        gy = self.gy
        grid_x = ca * gx + (shear_x - sa) * gy + dx
        grid_y = (shear_y + sa) * gx + ca * gy + dy
        grid = torch.stack((grid_x, grid_y), dim=-1)

        x = F.grid_sample(
            images, grid, mode="nearest",
            padding_mode="reflection", align_corners=False
        )

        op = torch.floor(r[6] * 12.0).unsqueeze(1)
        mag = ((0.3 + 0.7 * r[7]) * strength).unsqueeze(1)
        sign = torch.where(r[8] < 0.5, -1.0, 1.0).unsqueeze(1)
        delta = mag * sign

        gray = (x * self.luma).sum(dim=1, keepdim=True)
        contrast_center = gray.mean(dim=(2, 3), keepdim=True)
        x = torch.where(op == 0, x * (1.0 + 0.65 * delta), x)
        x = torch.where(
            op == 1, x + (x - contrast_center) * (0.75 * delta), x
        )
        x = torch.where(op == 2, x + (x - gray) * (0.85 * delta), x)
        x = torch.where(op == 3, x + 0.24 * delta, x)
        threshold = 1.0 - 0.55 * mag
        x = torch.where((op == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(mag > 0.72, 15.0, 31.0)
        x = torch.where(op == 5, torch.round(x * levels) / levels, x)

        low = x.amin(dim=(2, 3), keepdim=True)
        high = x.amax(dim=(2, 3), keepdim=True)
        scale = (high - low).clamp_min(0.15)
        auto = (x - low) / scale
        x = torch.where(op == 6, x + mag * (auto - x), x)
        x = torch.where((op == 7) & (mag > 0.65), 1.0 - x, x)
        x = torch.where(
            op == 8, x + (gray - x) * (0.75 * mag), x
        )
        x = x.clamp_(0.0, 1.0)

        jitter = (r[9].unsqueeze(1) - 0.5) * 0.15 * strength
        x = (x + jitter).clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std

        partner = x.roll(1, dims=0)
        target = F.one_hot(labels, self.num_classes).float()
        partner_target = target.roll(1, dims=0)

        mix_selector = r[10]
        cut_prob = (0.47 if self.variant == 0 else 0.38) * strength
        mix_prob = (0.13 if self.variant == 0 else 0.22) * strength
        use_cutmix = mix_selector < cut_prob
        use_mixup = (
            (mix_selector >= cut_prob)
            & (mix_selector < cut_prob + mix_prob)
        )

        cx = torch.floor(r[11] * 32.0)
        cy = torch.floor(r[12] * 32.0)
        half_size = torch.floor(16.0 * torch.sqrt(r[13]))
        box = (
            (self.xx >= cx - half_size)
            & (self.xx < cx + half_size)
            & (self.yy >= cy - half_size)
            & (self.yy < cy + half_size)
            & use_cutmix
        )
        cut_weight = box.float().mean(dim=(1, 2))
        x = torch.where(box.unsqueeze(1), partner, x)

        mix_weight = torch.where(
            use_mixup, 0.5 * r[14].pow(3.0), 0.0
        )
        x = x + mix_weight.unsqueeze(1) * (partner - x)
        weight = cut_weight + mix_weight.flatten()
        target = target + weight[:, None] * (partner_target - target)

        erase = (
            (~use_cutmix)
            & (~use_mixup)
            & (r[15] < 0.85 * strength)
        )
        ex = torch.floor(r[16] * 32.0)
        ey = torch.floor(r[17] * 32.0)
        ew = torch.floor(5.0 + 4.0 * r[18])
        eh = torch.floor(5.0 + 4.0 * r[19])
        mask = (
            (self.xx >= ex - ew)
            & (self.xx < ex + ew)
            & (self.yy >= ey - eh)
            & (self.yy < ey + eh)
            & erase
        )
        x = x.masked_fill(mask.unsqueeze(1), 0.0)

        smoothing = 0.075 if self.variant == 0 else 0.055
        target = target * (1.0 - smoothing) + smoothing / self.num_classes
        return x.contiguous(memory_format=torch.channels_last), target


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0)
        self.batch = int(os.getenv("HL_BATCH", "256"))
        self.models = []
        self._graph = None
        self._static_input = None
        self._static_output = None

    def _train_model(self, images, labels, seed, variant, deadline, first):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)

        n = len(labels)
        batch = min(self.batch, n)
        steps = max(1, n // batch)
        num_classes = len(self.classes)
        model = _WideResNet(num_classes, width=8, depth=4)
        model = model.to(device=device, memory_format=torch.channels_last)
        model.train()

        ema = _WideResNet(num_classes, width=8, depth=4)
        ema = ema.to(device=device, memory_format=torch.channels_last)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False).eval()

        ema_params = list(ema.parameters())
        params = list(model.parameters())
        ema_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]
        buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]

        base_lr = 0.1 * batch / 128.0
        base_lr = min(base_lr, 0.22)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=base_lr * 0.04,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            fused=cuda,
        )
        augment = _Augment(
            device, batch, num_classes, self.mean, self.std, variant
        )
        static_ids = torch.arange(batch, device=device)
        amp_dtype = torch.bfloat16 if cuda else torch.float32

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = augment(
                images.index_select(0, static_ids),
                labels.index_select(0, static_ids),
            )
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(x)
                loss = -(y * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()
            return loss

        graph = None
        if cuda:
            for _ in range(4):
                static_ids.copy_(torch.randperm(n, device=device)[:batch])
                forward_backward()
                optimizer.step()
            torch.cuda.synchronize(device)
            optimizer.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream(device)):
                static_loss = forward_backward()
        else:
            static_loss = None

        explicit_epochs = os.getenv("HL_EPOCHS")
        max_epochs = int(explicit_epochs) if explicit_epochs else 400
        planned_epochs = max_epochs
        local_deadline = deadline
        make_second = False
        epoch_times = []
        progress = 0.0
        global_step = 0
        warm_epochs = min(6, max(1, max_epochs // 10))
        epoch = 0
        ema_initialized = False

        while epoch < planned_epochs:
            epoch_start = time.monotonic()
            if epoch_start >= local_deadline - 7.0:
                break

            if epoch >= 3:
                recent = float(np.median(epoch_times[-8:]))
                remaining = max(0.0, local_deadline - epoch_start - 12.0)
                affordable = max(1, int(remaining / (recent * 1.025)))
                if epoch + affordable < planned_epochs:
                    planned_epochs = epoch + affordable

            remaining_epochs = max(1, planned_epochs - epoch)
            delta_progress = (1.0 - progress) / remaining_epochs

            if progress < 0.82:
                aug_strength = 1.0
            else:
                aug_strength = max(
                    0.22, 1.0 - 0.78 * (progress - 0.82) / 0.18
                )
            augment.strength.fill_(aug_strength)

            order = torch.randperm(n, device=device)
            for j in range(steps):
                step_progress = progress + delta_progress * j / steps
                if epoch < warm_epochs:
                    warm = (epoch + (j + 1) / steps) / warm_epochs
                    lr = base_lr * (0.04 + 0.96 * warm)
                else:
                    warm_fraction = min(0.12, warm_epochs / max(planned_epochs, 1))
                    cosine_progress = min(
                        1.0,
                        max(
                            0.0,
                            (step_progress - warm_fraction)
                            / (1.0 - warm_fraction),
                        ),
                    )
                    lr = base_lr * (
                        0.0005
                        + 0.9995 * 0.5
                        * (1.0 + math.cos(math.pi * cosine_progress))
                    )
                optimizer.param_groups[0]["lr"] = lr
                static_ids.copy_(order[j * batch:(j + 1) * batch])

                if graph is not None:
                    graph.replay()
                else:
                    static_loss = forward_backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0 or j == steps - 1:
                    with torch.no_grad():
                        if not ema_initialized:
                            torch._foreach_copy_(ema_params, params)
                            torch._foreach_copy_(ema_buffers, buffers)
                            ema_initialized = True
                        else:
                            decay = min(
                                0.975,
                                (global_step + 4.0) / (global_step + 40.0),
                            )
                            torch._foreach_lerp_(
                                ema_params, params, 1.0 - decay
                            )
                            torch._foreach_lerp_(
                                ema_buffers, buffers, 0.12
                            )

            if cuda:
                torch.cuda.synchronize(device)
            now = time.monotonic()
            epoch_times.append(now - epoch_start)
            epoch += 1
            progress = min(1.0, progress + delta_progress)

            if epoch == 3 and not explicit_epochs:
                estimate = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 25.0)
                total_possible = int(available / (estimate * 1.055))

                if first and total_possible >= 505:
                    make_second = True
                    first_count = min(355, total_possible // 2)
                    planned_epochs = epoch + first_count
                    local_deadline = min(
                        deadline - 30.0,
                        now + available * 0.505,
                    )
                else:
                    planned_epochs = min(
                        max_epochs, epoch + max(1, total_possible)
                    )

            if epoch % 20 == 0 or epoch == planned_epochs:
                loss_value = float(static_loss.detach())
                if not math.isfinite(loss_value):
                    raise FloatingPointError("Non-finite training loss")
                print(
                    "model", variant + 1,
                    "epoch", epoch,
                    "planned", planned_epochs,
                    "loss", round(loss_value, 4),
                    "elapsed", round(now - self._fit_start, 1),
                    flush=True,
                )

        if not ema_initialized:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        if cuda:
            ema.half()
        return ema, make_second

    def _inference_logits(self, raw):
        x = raw.permute(0, 3, 1, 2).float()
        x = (x * (1.0 / 255.0) - self.mean) / self.std
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                x.flip(3),
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=0,
        )
        if self.device.type == "cuda":
            views = views.half()
        views = views.contiguous(memory_format=torch.channels_last)
        result = None
        for model in self.models:
            logits = model(views).float()
            logits = logits.reshape(6, raw.shape[0], -1)
            score = (
                0.325 * (logits[0] + logits[1])
                + 0.0875 * logits[2:].sum(dim=0)
            )
            result = score if result is None else result + score
        return result

    @torch.no_grad()
    def _prepare_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        device = self.device
        self._static_input = torch.zeros(
            (1, 32, 32, 3), device=device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._inference_logits(self._static_input).argmax(dim=1)
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._static_output = self._inference_logits(
                    self._static_input
                ).argmax(dim=1)
            self._graph.replay()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

    def fit(self, X_train, y_train, seed):
        self._fit_start = time.monotonic()
        deadline = self._fit_start + 4110.0
        self.models = []
        self._graph = None
        self._static_input = None
        self._static_output = None

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.set_device(self.device if self.device.index is not None else 0)
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408],
            device=self.device, dtype=torch.float32,
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761],
            device=self.device, dtype=torch.float32,
        ).view(1, 3, 1, 1)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                model, make_second = self._train_model(
                    images, labels, int(seed), 0, deadline, True
                )
                self.models.append(model)
                if make_second and time.monotonic() < deadline - 180.0:
                    model, _ = self._train_model(
                        images, labels, int(seed) + 104729,
                        1, deadline, False,
                    )
                    self.models.append(model)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
        else:
            model, _ = self._train_model(
                images, labels, int(seed), 0, deadline, True
            )
            self.models.append(model)

        del images, labels
        if cuda:
            torch.cuda.empty_cache()
        self._prepare_inference()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            raw = torch.as_tensor(
                np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
            )
            if n == 1:
                self._static_input.copy_(raw)
                self._graph.replay()
                return self.classes[self._static_output.cpu().numpy()]

            indices = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self._static_input.copy_(raw[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._static_output)
            return self.classes[indices.cpu().numpy()]

        results = []
        for i in range(0, n, 32):
            raw = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 32]),
                device=self.device, dtype=torch.uint8,
            )
            results.append(self._inference_logits(raw).argmax(1).cpu().numpy())
        return self.classes[np.concatenate(results)]
