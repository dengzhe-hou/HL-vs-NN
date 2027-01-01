import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin, momentum=0.1)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout, momentum=0.1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1
            else None
        )
        self.drop = drop

    def forward(self, x):
        h = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.bn2(h)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (h.shape[0], 1, 1, 1), device=h.device
            ).lt(keep).to(h.dtype)
            h = h * (mask / keep)
        return residual + h


class _WideResNet(nn.Module):
    def __init__(self, classes, width=6, depth=4, drop=0.08):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        blocks = []
        cin = 16
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * len(blocks) / (3 * depth - 1)
                blocks.append(_WideBlock(cin, cout, stride, probability))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin, momentum=0.1)
        self.head = nn.Linear(cin, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, batch, classes, mean, std):
        self.device = device
        self.batch = batch
        self.classes = classes
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.xc = self.x - 15.5
        self.yc = self.y - 15.5
        self.channels = torch.arange(
            3 * batch, device=device, dtype=torch.long
        ).view(batch, 3, 1)
        self.bins = torch.arange(
            256, device=device, dtype=torch.int32
        ).view(1, 1, 256)
        self.strength = torch.ones((), device=device)
        self.mix_probability = torch.full((), 0.35, device=device)
        self.erase_size = torch.full((), 16.0, device=device)
        self.ones = torch.ones(
            (batch, 3, 1024), device=device, dtype=torch.int32
        )

    def equalize(self, images):
        n = self.batch
        pixels = images.permute(0, 3, 1, 2).reshape(n, 3, 1024)
        indices = pixels.round().clamp_(0, 255).long()
        hist = torch.zeros(
            (n, 3, 256), dtype=torch.int32, device=self.device
        )
        hist.scatter_add_(2, indices, self.ones)
        cdf = hist.cumsum(2, dtype=torch.int32)
        last = torch.where(hist > 0, self.bins, 0).amax(2, keepdim=True)
        top_count = hist.gather(2, last.long())
        step = (1024 - top_count) // 255
        lut = ((cdf - hist + step // 2) // step.clamp_min(1)).clamp_(0, 255)
        lut = torch.where(step > 0, lut, self.bins)
        values = lut.gather(2, indices)
        return values.view(n, 3, 32, 32).permute(0, 2, 3, 1).float()

    def __call__(self, images, targets):
        n = self.batch
        r = torch.rand((30, n, 1, 1), device=self.device)
        strength = self.strength

        geom = (r[0] * 10).long()
        magnitude = (0.35 + 0.65 * r[1]) * strength
        signed = torch.where(r[2] < 0.5, -magnitude, magnitude)

        angle = torch.where(geom == 0, signed * 0.33, 0.0)
        cosine = angle.cos()
        sine = angle.sin()
        shear_x = torch.where(geom == 1, signed * 0.22, 0.0)
        shear_y = torch.where(geom == 2, signed * 0.22, 0.0)
        offset_x = (r[3] * 9).floor() - 4
        offset_y = (r[4] * 9).floor() - 4
        offset_x = offset_x + torch.where(geom == 3, signed * 7.0, 0.0)
        offset_y = offset_y + torch.where(geom == 4, signed * 7.0, 0.0)
        horizontal = torch.where(r[5] < 0.5, -self.xc, self.xc)

        gx = cosine * horizontal + (shear_x - sine) * self.yc + offset_x
        gy = (sine + shear_y) * horizontal + cosine * self.yc + offset_y
        grid = torch.stack((gx, gy), dim=-1) * (1.0 / 15.5)
        x = F.grid_sample(
            images.permute(0, 3, 1, 2).float(),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=True,
        ).permute(0, 2, 3, 1).contiguous()

        op = (r[6] * 12).long().unsqueeze(-1)
        mag = ((0.25 + 0.75 * r[7]) * strength).unsqueeze(-1)
        sign = torch.where(r[8] < 0.5, -1.0, 1.0).unsqueeze(-1)
        factor = 1.0 + sign * mag * 0.65

        gray = (
            x[..., 0:1] * 0.299
            + x[..., 1:2] * 0.587
            + x[..., 2:3] * 0.114
        )
        contrast_center = gray.mean((1, 2), keepdim=True)
        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        auto = (x - low) * (255.0 / (high - low).clamp_min(1.0))
        auto = torch.where(high > low, auto, x)

        equal = self.equalize(x)
        blur = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        sharp = x + (x - blur) * (sign * mag * 1.6)
        threshold = 256.0 - 150.0 * mag
        solar = torch.where(x >= threshold, 255.0 - x, x)
        bits = (mag * 4.0).round().long().clamp_(0, 4)
        poster = torch.bitwise_left_shift(
            torch.bitwise_right_shift(x.round().long(), bits), bits
        ).float()

        transformed = torch.where(op == 0, x * factor, x)
        transformed = torch.where(
            op == 1, gray + (x - gray) * factor, transformed
        )
        transformed = torch.where(
            op == 2,
            contrast_center + (x - contrast_center) * factor,
            transformed,
        )
        transformed = torch.where(op == 3, sharp, transformed)
        transformed = torch.where(op == 4, solar, transformed)
        transformed = torch.where(op == 5, poster, transformed)
        transformed = torch.where(op == 6, auto, transformed)
        transformed = torch.where(op == 7, equal, transformed)
        transformed = torch.where(
            op == 8, x + sign * mag * 38.0, transformed
        )
        apply = (r[9] < strength).unsqueeze(-1)
        x = torch.where(apply, transformed, x).clamp_(0.0, 255.0)
        x = (x * (1.0 / 255.0) - self.mean) / self.std

        mix = r[10] < self.mix_probability
        area = 0.05 + 0.90 * r[11]
        side = (32.0 * area.sqrt()).round()
        center_x = (32.0 * r[12]).floor()
        center_y = (32.0 * r[13]).floor()
        left = center_x - (side * 0.5).floor()
        top = center_y - (side * 0.5).floor()
        cut = (
            (self.x >= left)
            & (self.x < left + side)
            & (self.y >= top)
            & (self.y < top + side)
            & mix
        )

        mixed_fraction = cut.float().mean((1, 2)).unsqueeze(1)
        x = torch.where(cut.unsqueeze(-1), x.roll(1, 0), x)

        erase_side = (
            self.erase_size * (0.75 + 0.5 * r[14])
        ).round()
        erase_x = (32.0 * r[15]).floor() - (erase_side * 0.5).floor()
        erase_y = (32.0 * r[16]).floor() - (erase_side * 0.5).floor()
        erase = (
            (self.x >= erase_x)
            & (self.x < erase_x + erase_side)
            & (self.y >= erase_y)
            & (self.y < erase_y + erase_side)
            & (~mix)
            & (r[17] < 0.92)
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        y = targets + mixed_fraction * (targets.roll(1, 0) - targets)
        y = y * 0.95 + 0.05 / self.classes
        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._inference_graph = None
        self._input = None
        self._output = None

    @staticmethod
    def _ema_tensors(model):
        return [
            t.detach()
            for t in model.state_dict().values()
            if t.is_floating_point()
        ]

    @staticmethod
    def _learning_rate(progress, peak, warmup):
        if progress < warmup:
            return peak * (0.05 + 0.95 * progress / warmup)
        phase = (progress - warmup) / (1.0 - warmup)
        phase = min(1.0, max(0.0, phase))
        return peak * (
            0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase))
        )

    def _train_model(
        self, images, labels, seed, deadline, requested_epochs=None
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        batch = 256 if cuda else 128
        n = len(images)
        classes = len(self.classes)
        steps = (n + batch - 1) // batch
        model = _WideResNet(
            classes, width=6 if cuda else 2, depth=4 if cuda else 2
        ).to(self.device, memory_format=torch.channels_last)
        average = _WideResNet(
            classes, width=6 if cuda else 2, depth=4 if cuda else 2
        ).to(self.device, memory_format=torch.channels_last)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        average.eval()
        model.train()

        source = self._ema_tensors(model)
        destination = self._ema_tensors(average)
        augmentation = _Augment(
            self.device, batch, classes, self.mean, self.std
        )
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            fused=True if cuda else None,
        )

        input_indices = torch.empty(
            batch, device=self.device, dtype=torch.long
        )
        input_indices.copy_(
            torch.arange(batch, device=self.device) % n
        )

        def forward_backward():
            data, target = augmentation(
                images.index_select(0, input_indices),
                labels.index_select(0, input_indices),
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(data)
                loss = -(
                    F.log_softmax(logits.float(), dim=1) * target
                ).sum(1).mean()
            loss.backward()
            return loss.detach()

        graph = None
        captured_loss = None
        if cuda:
            for _ in range(4):
                input_indices.copy_(
                    torch.randint(n, (batch,), device=self.device)
                )
                optimizer.zero_grad(set_to_none=True)
                forward_backward()
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=torch.cuda.current_stream()
            ):
                captured_loss = forward_backward()
            with torch.no_grad():
                torch._foreach_copy_(destination, source)
            torch.cuda.synchronize()

        peak = 0.20 if cuda else 0.10
        epoch = 0
        total_steps = 0
        progress = 0.0
        epoch_times = []
        target_epochs = requested_epochs
        planned_models = 1
        training_start = time.monotonic()
        model_deadline = deadline
        last_loss = None

        while True:
            epoch_start = time.monotonic()
            if epoch > 0 and epoch_start >= model_deadline:
                break
            if target_epochs is not None and progress >= 1.0 - 1e-8:
                break

            if target_epochs is None:
                epoch_progress = epoch / 320.0
                increment = 1.0 / 320.0
                warmup = 5.0 / 320.0
            else:
                epoch_progress = progress
                increment = 1.0 / target_epochs
                warmup = min(0.15, 5.0 / target_epochs)
                if epoch_times:
                    recent = epoch_times[-8:]
                    estimate = sum(recent) / len(recent)
                    remaining = max(
                        1.0, (model_deadline - epoch_start) / estimate
                    )
                    increment = max(
                        increment, (1.0 - progress) / remaining
                    )
                increment = min(increment, 1.0 - progress)

            tail = max(
                0.0, min(1.0, (epoch_progress - 0.88) / 0.12)
            )
            augmentation.strength.fill_(1.0 - 0.55 * tail)
            augmentation.mix_probability.fill_(0.35 * (1.0 - tail))
            augmentation.erase_size.fill_(16.0 - 8.0 * tail)

            order = torch.randperm(n, device=self.device)
            extra = steps * batch - n
            if extra:
                if extra <= n:
                    padding = order[:extra]
                else:
                    padding = torch.randint(
                        n, (extra,), device=self.device
                    )
                order = torch.cat((order, padding))
            order = order.view(steps, batch)

            for step in range(steps):
                p = epoch_progress + increment * step / steps
                lr = self._learning_rate(p, peak, warmup)
                optimizer.param_groups[0]["lr"] = lr
                input_indices.copy_(order[step])
                if graph is not None:
                    graph.replay()
                    last_loss = captured_loss
                else:
                    optimizer.zero_grad(set_to_none=True)
                    last_loss = forward_backward()
                optimizer.step()
                total_steps += 1

                if total_steps % 4 == 0:
                    decay = min(
                        0.975, (total_steps - 4.0) / (total_steps + 20.0)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            destination, source, 1.0 - decay
                        )

                if step % 32 == 31:
                    if time.monotonic() >= model_deadline - 2.0:
                        break

            if cuda:
                torch.cuda.synchronize()
            if last_loss is not None and not math.isfinite(
                float(last_loss.item())
            ):
                raise FloatingPointError("Non-finite training loss")

            now = time.monotonic()
            epoch_times.append(now - epoch_start)
            epoch += 1

            if target_epochs is None and epoch >= 4:
                typical = sum(epoch_times[1:]) / (epoch - 1)
                available = max(0.0, deadline - now)
                capacity = epoch + int(available / (typical * 1.055))

                if cuda and capacity >= 590:
                    planned_models = 2
                    target_epochs = min(420, max(260, capacity // 2))
                    model_deadline = min(
                        deadline,
                        training_start
                        + (deadline - training_start) * 0.50,
                    )
                else:
                    target_epochs = max(5, min(480, capacity))

                progress = min(1.0, epoch / target_epochs)
            elif target_epochs is not None:
                progress = min(1.0, epoch_progress + increment)
            else:
                progress = epoch / 320.0

            if now >= model_deadline - 2.0:
                break
            if target_epochs is not None and epoch >= target_epochs:
                break

        if total_steps < 4:
            average.load_state_dict(model.state_dict())
        average.eval()
        if cuda:
            torch.cuda.synchronize()
            average.half()
        return average, planned_models, epoch, epoch_times

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        self.models = []
        self._inference_graph = None
        self._input = None
        self._output = None

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        encoded = encoded.astype(np.int64, copy=False)
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = F.one_hot(
            torch.as_tensor(encoded, device=self.device),
            num_classes=len(self.classes),
        ).float()

        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for chunk in images.split(2048):
            values = chunk.float() * (1.0 / 255.0)
            sums.add_(values.sum((0, 1, 2), dtype=torch.float64))
            squares.add_(
                values.square().sum((0, 1, 2), dtype=torch.float64)
            )
        count = len(images) * 32 * 32
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-8).sqrt()
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)
        del values, sums, squares

        if cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                model, planned, epochs, timings = self._train_model(
                    images, labels, seed, deadline
                )
                self.models.append(model)
                if planned > 1:
                    remaining = deadline - time.monotonic()
                    typical = sum(timings[-10:]) / len(timings[-10:])
                    second_epochs = min(
                        440, int((remaining - 15.0) / (typical * 1.04))
                    )
                    if second_epochs >= 150:
                        second, _, _, _ = self._train_model(
                            images,
                            labels,
                            int(seed) + 104729,
                            deadline,
                            requested_epochs=second_epochs,
                        )
                        self.models.append(second)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            model, _, _, _ = self._train_model(
                images, labels, seed, deadline, requested_epochs=160
            )
            self.models.append(model)

        del images, labels
        self._prepare_inference()
        return self

    def _inference_forward(self, images):
        x = (images.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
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
        if self.device.type == "cuda":
            views = views.to(
                dtype=torch.float16, memory_format=torch.channels_last
            )
        else:
            views = views.contiguous(memory_format=torch.channels_last)

        aggregate = None
        for model in self.models:
            logits = model(views).float()
            logits = logits.view(2, 5, images.shape[0], -1).mean(0)
            result = logits[0] * 0.5 + logits[1:].sum(0) * 0.125
            aggregate = result if aggregate is None else aggregate + result
        return aggregate.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        if self.device.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._inference_forward(self._input)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self._output = self._inference_forward(self._input)
                graph.replay()
                self._inference_graph = graph
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            self._output = self._inference_forward(self._input)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X)
        if array.ndim == 3:
            array = array[None]
        n = len(array)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        host = torch.from_numpy(np.ascontiguousarray(array))
        if self._inference_graph is not None:
            if n == 1:
                self._input.copy_(host, non_blocking=True)
                self._inference_graph.replay()
                indices = self._output.cpu().numpy()
                return self.classes[indices]

            outputs = torch.empty(n, device=self.device, dtype=torch.long)
            for start in range(0, n, 256):
                chunk = host[start:start + 256].to(
                    self.device, non_blocking=True
                )
                for j in range(len(chunk)):
                    self._input.copy_(chunk[j:j + 1])
                    self._inference_graph.replay()
                    outputs[start + j:start + j + 1].copy_(self._output)
            return self.classes[outputs.cpu().numpy()]

        outputs = [
            self._inference_forward(image.unsqueeze(0))
            for image in host
        ]
        return self.classes[torch.cat(outputs).cpu().numpy()]
