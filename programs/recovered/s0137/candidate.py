import os
import time
import math
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.net = None
        self.graph = None
        self.cache = OrderedDict()
        self.cache_limit = 20000

    def _normalize(self, raw):
        x = raw.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).float()
        return (x * (1.0 / 255.0) - self.mean) / self.std

    def _augment(self, raw, strength, rng):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float()
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flipped, 31 - self.axis, self.axis)
        index = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).mul_(1.0 / 255.0)

        if rng.random() < 0.35 * strength:
            theta = torch.zeros(n, 2, 3, device=self.device)
            angle = (
                torch.rand(n, device=self.device) - 0.5
            ) * (math.pi / 6.0) * strength
            shear = (
                torch.rand(n, device=self.device) - 0.5
            ) * 0.24 * strength
            theta[:, 0, 0] = angle.cos()
            theta[:, 0, 1] = -angle.sin() + shear
            theta[:, 1, 0] = angle.sin()
            theta[:, 1, 1] = angle.cos()
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(
                x, grid, mode="bilinear", padding_mode="reflection",
                align_corners=False
            )

        brightness = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        ) * 0.4 * strength
        saturation = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        ) * 0.6 * strength
        contrast = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        ) * 0.4 * strength
        gray = (
            0.299 * x[:, :1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        center = gray.mean((2, 3), keepdim=True)
        x = ((x - gray) * saturation + gray) * brightness
        x = ((x - center) * contrast + center).clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std

        if rng.random() < 0.25 * strength:
            side = int(rng.integers(6, 15))
            cy = torch.randint(32, (n, 1, 1), device=self.device)
            cx = torch.randint(32, (n, 1, 1), device=self.device)
            erase = (
                (self.axis[None, :, None] - cy).abs() < side / 2
            ) & (
                (self.axis[None, None, :] - cx).abs() < side / 2
            )
            x.masked_fill_(erase[:, None], 0.0)
        return x.contiguous(memory_format=torch.channels_last)

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
        nn.init.kaiming_normal_(
            net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in layer:
                nn.init.zeros_(block.bn2.weight)
        return net.to(self.device, memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        train_deadline = start + 4020.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None
        self.net = None

        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(math.ceil(total * 0.10)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0 or len(X_train) != n:
            raise ValueError("Training images and labels must have equal nonzero lengths.")
        if np.shape(X_train)[1:] != (32, 32, 3):
            raise ValueError("Expected training images with shape (N, 32, 32, 3).")
        if len(self.classes) == 1:
            return self

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False).eval()

        batch = min(256 if self.cuda else 128, n)
        steps_per_epoch = math.ceil(n / batch)
        base_lr = 0.2 * batch / 256.0
        decay_parameters = []
        other_parameters = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=base_lr, momentum=0.9, nesterov=True, foreach=True
        )
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        epoch_goal = 360
        durations = []
        steps_done = 0
        stopped = False
        progress = 0.0

        for epoch in range(epoch_goal):
            if epoch >= epoch_goal or time.monotonic() >= train_deadline:
                break
            epoch_start = time.monotonic()
            net.train()
            order = torch.randperm(n, device=self.device)
            remainder = len(order) % batch
            if remainder:
                order = torch.cat((order, order[:batch - remainder]))

            for step, indices in enumerate(order.split(batch)):
                if step % 8 == 0:
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= train_deadline:
                        stopped = True
                        break

                position = epoch + step / steps_per_epoch
                nominal = position / max(1.0, epoch_goal)
                if epoch >= 5:
                    elapsed_fraction = (
                        time.monotonic() - start
                    ) / (train_deadline - start)
                    nominal = max(nominal, elapsed_fraction)
                progress = max(progress, min(1.0, nominal))

                warmup = min(5.0, max(1.0, epoch_goal * 0.05))
                if position < warmup:
                    factor = 0.05 + 0.95 * position / warmup
                else:
                    warmup_fraction = warmup / epoch_goal
                    cosine_position = min(
                        1.0,
                        max(0.0, (progress - warmup_fraction) /
                            (1.0 - warmup_fraction))
                    )
                    factor = 0.001 + 0.999 * 0.5 * (
                        1.0 + math.cos(math.pi * cosine_position)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * factor

                tail = max(0.0, min(1.0, (progress - 0.85) / 0.15))
                strength = 1.0 - 0.5 * tail
                x = self._augment(images[indices], strength, rng)
                y = targets[indices]
                other_y = y
                lam = 1.0

                mix_probability = 0.75 * (1.0 - tail)
                choice = rng.random()
                if choice < mix_probability:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    if rng.random() < 2.0 / 3.0:
                        sampled = float(rng.beta(1.0, 1.0))
                        size = int(32 * math.sqrt(1.0 - sampled))
                        cx, cy = rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - size // 2)
                        x2 = min(32, int(cx) + (size + 1) // 2)
                        y1 = max(0, int(cy) - size // 2)
                        y2 = min(32, int(cy) + (size + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16, enabled=self.cuda
                ):
                    logits = net(x)
                    log_prob = F.log_softmax(logits.float(), dim=1)
                    first = -log_prob.gather(1, y[:, None]).squeeze(1)
                    if lam < 1.0:
                        second = -log_prob.gather(
                            1, other_y[:, None]
                        ).squeeze(1)
                        first = lam * first + (1.0 - lam) * second
                    loss = (
                        0.95 * first - 0.05 * log_prob.mean(dim=1)
                    ).mean()
                loss.backward()
                optimizer.step()
                steps_done += 1

                if steps_done % 5 == 0:
                    with torch.no_grad():
                        decay = min(
                            0.995, (1.0 + steps_done) / (10.0 + steps_done)
                        )
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )

            with torch.no_grad():
                for destination, source in zip(ema_buffers, buffers):
                    destination.copy_(source)
            if self.cuda:
                torch.cuda.synchronize(self.device)
            durations.append(time.monotonic() - epoch_start)

            if epoch == 2:
                estimate = max(durations[1:])
                available = max(0.0, train_deadline - time.monotonic())
                epoch_goal = min(
                    360, max(4, 3 + int(0.96 * available / max(estimate, 0.01)))
                )
            if stopped:
                break

        if steps_done < 5:
            ema.load_state_dict(net.state_dict())

        del optimizer, net, parameters, ema_parameters
        del decay_parameters, other_parameters, buffers, ema_buffers
        ema.eval()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < start + 4090.0:
            momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.no_grad():
                order = torch.randperm(n, device=self.device)[:min(n, 16384)]
                for step, indices in enumerate(order.split(batch)):
                    if step % 4 == 0:
                        if self.cuda:
                            torch.cuda.synchronize(self.device)
                        if time.monotonic() >= start + 4130.0:
                            break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16, enabled=self.cuda
                    ):
                        ema(self._normalize(images[indices]))
            for module, momentum in zip(batch_norms, momenta):
                module.momentum = momentum
                module.eval()

        del images, targets
        self.net = ema.eval()
        self._fuse()
        if self.cuda:
            self.net.half()
            torch.backends.cudnn.benchmark = False
            self._prepare_graph()
        return self

    def _fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2,
            self.net.layer3, self.net.layer4
        ):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

    def _infer_tensor(self, raw):
        x = self._normalize(raw)
        n = x.shape[0]
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.cuda:
            x = x.half()
        logits = self.net(x).float()
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_input_array = self.host_input.numpy()
        self.host_output = torch.empty(1, dtype=torch.long, pin_memory=True)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(6):
                self._infer_tensor(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_output = self._infer_tensor(self.graph_input)
        self.graph = graph
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        n = len(images)
        if not n:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        missing = {}
        for index in range(n):
            key = images[index].tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.setdefault(key, []).append(index)

        keys = list(missing)
        for begin in range(0, len(keys), 128):
            chunk = keys[begin:begin + 128]
            if len(chunk) == 1 and self.graph is not None:
                index = missing[chunk[0]][0]
                np.copyto(self.host_input_array[0], images[index])
                self.graph_input.copy_(self.host_input, non_blocking=True)
                self.graph.replay()
                self.host_output.copy_(self.graph_output, non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                predicted = self.host_output.numpy()
            else:
                indices = [missing[key][0] for key in chunk]
                raw = torch.from_numpy(
                    np.ascontiguousarray(images[indices])
                ).to(self.device)
                predicted = self._infer_tensor(raw).cpu().numpy()

            for key, label in zip(chunk, self.classes[predicted]):
                result[missing[key]] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
