import math
import time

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
        z = F.relu(self.bn1(x), inplace=True)
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.relu(self.bn2(z), inplace=True))
        return z + skip


class _WideResNet(nn.Module):
    def __init__(self, nclasses, width=8, depth=4):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        layers = []
        cin = 16
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(_WideBlock(cin, cout, stride))
                cin = cout
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, nclasses)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.relu(self.bn(x), inplace=True)
        return self.fc(x.mean(dim=(2, 3)))


class _Augment:
    _policies = (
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
        ((8, .9, 0), (13, .8, 3)),
        ((9, .8, 0), (1, .1, 0)),
        ((7, .7, 9), (8, .9, 0)),
    )

    def __init__(self, images, labels, nclasses, batch, device, mix_probability):
        self.device = device
        self.batch = batch
        self.images = F.pad(
            images.permute(0, 3, 1, 2).float(),
            (4, 4, 4, 4),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous().to(torch.uint8)
        self.labels = F.one_hot(labels, nclasses).float()
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=device
        ).view(1, 1, 1, 3) * 255.0
        self.invstd = 1.0 / (
            torch.tensor([0.2470, 0.2435, 0.2616], device=device)
            .view(1, 1, 1, 3) * 255.0
        )
        self.policies = torch.tensor(self._policies, device=device)
        self.idx = torch.arange(batch, device=device).view(batch, 1, 1)
        self.rows = torch.arange(32, device=device).view(1, 32, 1)
        self.cols = torch.arange(32, device=device).view(1, 1, 32)
        self.xx = self.cols.float() - 15.5
        self.yy = self.rows.float() - 15.5
        self.bins = torch.arange(256, device=device).view(1, 1, 256)
        self.ones = torch.ones((batch, 3, 1024), device=device, dtype=torch.int32)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)
        self.interior = (
            (self.rows > 0) & (self.rows < 31) &
            (self.cols > 0) & (self.cols < 31)
        ).unsqueeze(-1)
        self.strength = torch.ones((), device=device)
        self.mix_probability = mix_probability

    def _equalize(self, x):
        b = self.batch
        pixels = x.round().long().reshape(b, 1024, 3).transpose(1, 2)
        hist = torch.zeros((b, 3, 256), dtype=torch.int32, device=self.device)
        hist.scatter_add_(2, pixels, self.ones)
        last = torch.where(hist > 0, self.bins, 0).amax(2, keepdim=True)
        last_count = hist.gather(2, last)
        step = (1024 - last_count) // 255
        cdf = torch.cumsum(hist, dim=2, dtype=torch.int32)
        lut = ((cdf - hist + step // 2) // step.clamp_min(1)).clamp_(0, 255)
        lut = torch.where(step > 0, lut, self.bins.to(torch.int32))
        return lut.gather(2, pixels).transpose(1, 2).reshape(b, 32, 32, 3).float()

    def _op(self, x, policy, random_values):
        b = self.batch
        active = random_values[:, 0] < policy[:, 1] * self.strength
        op = torch.where(active, policy[:, 0], 0).long().view(b, 1, 1)
        mag = policy[:, 2].view(b, 1, 1) / 9.0
        sign = torch.where(random_values[:, 1] < 0.5, -1.0, 1.0).view(b, 1, 1)
        signed = mag * sign

        angle = torch.where(op == 3, signed * (math.pi / 6.0), 0.0)
        cos = torch.cos(angle)
        sin = torch.sin(angle)
        dx = torch.where(op == 4, signed * 14.5, 0.0)
        dy = torch.where(op == 7, signed * 14.5, 0.0)
        shear = torch.where(op == 6, signed * 0.3, 0.0)
        sx = (cos * self.xx + sin * self.yy + 15.5 - dx).round().long()
        sy = (
            -sin * self.xx + cos * self.yy + 15.5 - dy + shear * self.xx
        ).round().long()
        valid = (sx >= 0) & (sx < 32) & (sy >= 0) & (sy < 32)
        z = x[self.idx, sy.clamp(0, 31), sx.clamp(0, 31)]
        z = torch.where(valid.unsqueeze(-1), z, self.mean)

        op = op.unsqueeze(-1)
        mag = mag.unsqueeze(-1)
        factor = 1.0 + signed.unsqueeze(-1) * 0.9
        gray = (z * self.gray_weights).sum(-1, keepdim=True)
        contrast_base = gray.mean((1, 2), keepdim=True)
        base = torch.where(op == 2, contrast_base, gray)
        base = torch.where(op == 12, 0.0, base)
        color_active = (op == 2) | (op == 11) | (op == 12)
        out = torch.where(color_active, base + factor * (z - base), z)

        blurred = F.avg_pool2d(z.permute(0, 3, 1, 2), 3, 1, 1)
        blurred = (blurred.permute(0, 2, 3, 1) * 9.0 + 4.0 * z) / 13.0
        out = torch.where(
            (op == 5) & self.interior, blurred + factor * (z - blurred), out
        )

        low = z.amin((1, 2), keepdim=True)
        high = z.amax((1, 2), keepdim=True)
        stretched = (z - low) * (255.0 / (high - low).clamp_min(1.0))
        out = torch.where((op == 8) & (high > low), stretched, out)
        out = torch.where(op == 9, self._equalize(z), out)

        shift = (mag * 4.0).round().to(torch.int32)
        bits = z.to(torch.int32)
        posterized = torch.bitwise_left_shift(
            torch.bitwise_right_shift(bits, shift), shift
        ).float()
        out = torch.where(op == 10, posterized, out)
        invert = (op == 1) | ((op == 13) & (z >= 255.0 * (1.0 - mag)))
        out = torch.where(invert, 255.0 - z, out)
        return out.clamp_(0.0, 255.0).round_()

    def __call__(self, indices):
        b = self.batch
        r = torch.rand((b, 15), device=self.device)
        oy = (r[:, 0] * 9).long().view(b, 1, 1)
        ox = (r[:, 1] * 9).long().view(b, 1, 1)
        flip = r[:, 2].view(b, 1, 1) < 0.5
        xx = torch.where(flip, 31 - self.cols, self.cols)
        x = self.images[indices.view(b, 1, 1), self.rows + oy, xx + ox].float()
        y = self.labels[indices]

        policy = self.policies[(r[:, 3] * 25).long()]
        x = self._op(x, policy[:, 0], r[:, 4:6])
        x = self._op(x, policy[:, 1], r[:, 6:8])
        x = (x - self.mean) * self.invstd

        mixing = (
            r[:, 8].view(b, 1, 1)
            < self.mix_probability * self.strength
        )
        mix_size = (32.0 * torch.sqrt(r[:, 9])).round().long().view(b, 1, 1)
        cut_size = (8.0 + 8.0 * self.strength).round().long()
        size = torch.where(mixing, mix_size, cut_size)
        cy = (r[:, 10] * 32).long().view(b, 1, 1)
        cx = (r[:, 11] * 32).long().view(b, 1, 1)
        top = cy - size // 2
        left = cx - size // 2
        mask = (
            (self.rows >= top) & (self.rows < top + size) &
            (self.cols >= left) & (self.cols < left + size)
        )
        mask = mask & (mixing | (r[:, 12].view(b, 1, 1) < 0.85 + 0.15 * self.strength))
        partner = torch.roll(x, shifts=1, dims=0)
        replacement = torch.where(mixing.unsqueeze(-1), partner, 0.0)
        x = torch.where(mask.unsqueeze(-1), replacement, x)
        area = (mask & mixing).float().mean((1, 2)).unsqueeze(1)
        y = y + area * (torch.roll(y, shifts=1, dims=0) - y)
        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        self._graph = None
        self._single_input = None
        self._single_output = None

    def _new_model(self, width, depth):
        return _WideResNet(len(self.classes), width, depth).to(
            device=self.device, memory_format=torch.channels_last
        )

    @staticmethod
    def _learning_rate(progress, warmup, peak):
        if progress < warmup:
            return peak * (0.08 + 0.92 * progress / warmup)
        t = min(1.0, (progress - warmup) / (1.0 - warmup))
        return peak * (0.0005 + 0.9995 * 0.5 * (1.0 + math.cos(math.pi * t)))

    @torch.no_grad()
    def _calibrate(self, model, images, batch):
        model.train()
        norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        for m in norms:
            m.reset_running_stats()
        count = min(48, max(1, len(images) // batch))
        order = torch.randperm(len(images), device=self.device)
        for i in range(count):
            for m in norms:
                m.momentum = 1.0 / (i + 1)
            ids = order[i * batch:(i + 1) * batch]
            x = images[ids].float()
            flip = torch.rand((len(ids), 1, 1, 1), device=self.device) < 0.5
            x = torch.where(flip, x.flip(2), x)
            x = ((x - self.mean) * self.invstd).permute(0, 3, 1, 2)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=self.device.type == "cuda"
            ):
                model(x)
        for m in norms:
            m.momentum = 0.1
        model.eval()

    def _train_model(self, images, targets, deadline, model_index, requested_epochs=None):
        cuda = self.device.type == "cuda"
        n = len(images)
        batch = min(256 if cuda else 64, n)
        width = 8 if cuda else 2
        depth = 4 if cuda else 2
        net = self._new_model(width, depth)
        ema = self._new_model(width, depth)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        net.train()
        ema.eval()

        aug = _Augment(
            images, targets, len(self.classes), batch, self.device,
            0.22 if model_index == 0 else 0.34
        )
        optimizer = torch.optim.SGD(
            net.parameters(), lr=0.01, momentum=0.9, nesterov=True,
            weight_decay=5e-4, fused=cuda
        )
        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [v for v in net.buffers() if v.is_floating_point()]
        ema_buffers = [v for v in ema.buffers() if v.is_floating_point()]
        indices = torch.empty(batch, device=self.device, dtype=torch.long)
        steps = (n + batch - 1) // batch
        peak = 0.1 * batch / 128.0
        graph = None
        total_steps = 0

        def forward_backward():
            x, y = aug(indices)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=cuda, cache_enabled=False
            ):
                logits = net(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.04)
            loss.backward()

        for k in range(5 if cuda else 1):
            indices.copy_(torch.randperm(n, device=self.device)[:batch])
            optimizer.zero_grad(set_to_none=True)
            forward_backward()
            optimizer.param_groups[0]["lr"] = peak * 0.08
            optimizer.step()
        ema.load_state_dict(net.state_dict())

        if cuda:
            torch.cuda.synchronize()
            optimizer.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                forward_backward()
            torch.cuda.synchronize()

        epoch = 0
        epoch_seconds = []
        planned_epochs = requested_epochs or (320 if cuda else 20)
        second_epochs = 0
        model_deadline = deadline
        schedule_anchor = 0.0
        anchor_epoch = 0
        last_progress = 0.0

        while epoch < planned_epochs:
            start = time.monotonic()
            if start >= model_deadline:
                break
            order = torch.randperm(n, device=self.device)
            if n % batch:
                order = torch.cat((order, order[:batch - n % batch]))
            progress_epoch = schedule_anchor + (
                (1.0 - schedule_anchor) * (epoch - anchor_epoch)
                / max(1, planned_epochs - anchor_epoch)
            )
            aug_strength = 1.0
            if progress_epoch > 0.88:
                aug_strength = max(0.22, 1.0 - 0.78 * (progress_epoch - 0.88) / 0.12)
            aug.strength.fill_(aug_strength)
            warmup = min(0.12, 5.0 / max(1, planned_epochs))
            interrupted = False

            for j in range(steps):
                if j % 32 == 0 and j:
                    if cuda:
                        torch.cuda.current_stream().synchronize()
                    if time.monotonic() >= model_deadline:
                        interrupted = True
                        break
                fraction = (epoch - anchor_epoch + j / steps) / max(
                    1, planned_epochs - anchor_epoch
                )
                progress = schedule_anchor + (1.0 - schedule_anchor) * fraction
                last_progress = progress
                optimizer.param_groups[0]["lr"] = self._learning_rate(
                    progress, warmup, peak
                )
                indices.copy_(order[j * batch:(j + 1) * batch])
                if graph is None:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()
                else:
                    graph.replay()
                optimizer.step()
                total_steps += 1

                if total_steps % 4 == 0:
                    with torch.no_grad():
                        alpha = max(0.016, 4.0 / (total_steps + 4))
                        if progress > 0.90:
                            alpha = max(alpha, 0.028)
                        torch._foreach_lerp_(ema_params, params, alpha)
                        torch._foreach_lerp_(ema_buffers, buffers, alpha)

            if cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            epoch_seconds.append(elapsed)
            epoch += 1
            if interrupted:
                break

            if cuda and epoch == 3 and requested_epochs is None:
                speed = float(np.median(epoch_seconds[-2:]))
                remaining = max(0.0, deadline - time.monotonic())
                capacity = int(remaining / max(speed * 1.035, 0.01))
                if capacity >= 470:
                    planned_epochs = min(360, epoch + capacity // 2)
                    second_epochs = min(360, capacity - (planned_epochs - epoch))
                    model_deadline = time.monotonic() + remaining * (
                        (planned_epochs - epoch) /
                        max(1, planned_epochs - epoch + second_epochs)
                    )
                else:
                    planned_epochs = max(epoch + 1, min(420, epoch + capacity))

            if cuda and epoch >= 5 and epoch % 5 == 0:
                speed = float(np.mean(epoch_seconds[-5:]))
                remaining = max(0.0, model_deadline - time.monotonic())
                affordable = int(remaining / max(0.01, speed * 1.018))
                if epoch + affordable < planned_epochs - 1:
                    completed = schedule_anchor + (1.0 - schedule_anchor) * (
                        (epoch - anchor_epoch) / max(1, planned_epochs - anchor_epoch)
                    )
                    schedule_anchor = min(1.0, completed)
                    anchor_epoch = epoch
                    planned_epochs = max(epoch, epoch + affordable)

        if total_steps < 100:
            ema.load_state_dict(net.state_dict())
        if graph is not None:
            torch.cuda.synchronize()
            del graph
        del optimizer, params, buffers, ema_params, ema_buffers, aug
        del forward_backward, net
        if time.monotonic() < deadline + 12.0:
            self._calibrate(ema, images, batch)
        ema.eval()
        if cuda:
            ema.half()
            torch.cuda.synchronize()
        speed = float(np.median(epoch_seconds[-5:])) if epoch_seconds else 1000.0
        return ema, second_epochs, speed

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.models = []
        self._graph = None
        self._single_input = None
        self._single_output = None
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded.reshape(-1), dtype=torch.long, device=self.device
        )
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 1, 1, 3) * 255.0
        self.invstd = 1.0 / (
            torch.tensor(
                [0.2470, 0.2435, 0.2616], device=self.device
            ).view(1, 1, 1, 3) * 255.0
        )

        if cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                model, second_epochs, seconds = self._train_model(
                    images, targets, deadline, 0
                )
                self.models.append(model)
                remaining = deadline - time.monotonic()
                if second_epochs and remaining > 150 * seconds:
                    torch.manual_seed(int(seed) + 104729)
                    epochs = min(second_epochs, int(remaining / (seconds * 1.035)))
                    model2, _, _ = self._train_model(
                        images, targets, deadline, 1, epochs
                    )
                    self.models.append(model2)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            torch.backends.cudnn.benchmark = False
        else:
            model, _, _ = self._train_model(images, targets, deadline, 0)
            self.models.append(model)

        del images, targets
        self._prepare_inference()
        return self

    def _infer(self, images):
        n = images.shape[0]
        x = (images.float() - self.mean) * self.invstd
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.cat((
            x,
            padded[:, :, 0:32, 1:33],
            padded[:, :, 2:34, 1:33],
            padded[:, :, 1:33, 0:32],
            padded[:, :, 1:33, 2:34],
        ), dim=0)
        views = torch.cat((views, views.flip(3)), dim=0)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        views = views.to(dtype=dtype, memory_format=torch.channels_last)
        score = None
        for model in self.models:
            logits = model(views).float().reshape(2, 5, n, -1).mean(0)
            combined = logits[0] * 0.5 + logits[1:].mean(0) * 0.5
            score = combined if score is None else score + combined
        return score.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return
        self._single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._infer(self._single_input)
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._single_output = self._infer(self._single_input)
            self._graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(X) == 1 and self._graph is not None:
            self._single_input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
            self._graph.replay()
            index = self._single_output.item()
            return self.classes[index:index + 1].copy()
        results = []
        batch = 64 if self.device.type == "cuda" else 8
        for i in range(0, len(X), batch):
            images = torch.as_tensor(
                np.ascontiguousarray(X[i:i + batch]),
                device=self.device, dtype=torch.uint8
            )
            results.append(self._infer(images).cpu().numpy())
        return self.classes[np.concatenate(results)]
