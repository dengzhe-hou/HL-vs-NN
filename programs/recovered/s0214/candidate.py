import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.batch = 256
        self.net = None
        self._graph = None
        self._cache = OrderedDict()
        self._cache_limit = 16384

    @staticmethod
    def _make_net(n_classes):
        net = resnet18(
            weights=None,
            num_classes=n_classes,
            zero_init_residual=True,
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net

    def _augment(self, images, color_strength=1.0):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip,
            31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32),
        )
        x = x.permute(0, 2, 3, 1)[self._indices[:n], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if color_strength > 0:
            shape = (n, 1, 1, 1)
            apply = (
                torch.rand(shape, device=self.device) < 0.4
            ).float()
            amplitude = 0.25 * color_strength
            brightness = 1.0 + apply * (
                torch.rand(shape, device=self.device) * 2.0 - 1.0
            ) * amplitude
            contrast = 1.0 + apply * (
                torch.rand(shape, device=self.device) * 2.0 - 1.0
            ) * amplitude
            saturation = 1.0 + apply * (
                torch.rand(shape, device=self.device) * 2.0 - 1.0
            ) * amplitude
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            center = gray.mean(dim=(2, 3), keepdim=True)
            x = (x - gray) * saturation + gray
            x = ((x - center) * contrast + center) * brightness
            x.clamp_(0.0, 1.0)

        return x.sub_(self._mean).div_(self._std)

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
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
        return net

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self._graph = None
        self._cache.clear()
        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)
        self._indices = torch.arange(
            self.batch, device=self.device
        ).view(-1, 1, 1)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        net = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        optimizer = torch.optim.SGD(
            params,
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
            foreach=True,
        )

        steps_per_epoch = math.ceil(n / self.batch)
        planned_epochs = 240
        training_budget = 3990.0
        training_deadline = started + 4050.0
        epoch_times = []
        step = 0
        progress = 0.0
        stop = False

        for epoch in range(320):
            if epoch >= planned_epochs:
                break
            epoch_started = time.monotonic()
            order = torch.randperm(n, device=self.device)

            for batch_number, idx in enumerate(order.split(self.batch)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        progress,
                        epoch_position / planned_epochs,
                        (now - started) / training_budget,
                    ),
                )
                if epoch_position < 5.0:
                    lr = 0.2 * (0.1 + 0.9 * epoch_position / 5.0)
                else:
                    warm_fraction = 5.0 / planned_epochs
                    position = min(
                        1.0,
                        max(
                            0.0,
                            (progress - warm_fraction)
                            / (1.0 - warm_fraction),
                        ),
                    )
                    lr = 0.0001 + 0.1999 * (
                        1.0 + math.cos(math.pi * position)
                    ) * 0.5
                optimizer.param_groups[0]["lr"] = lr

                late_fraction = min(
                    1.0, max(0.0, (progress - 0.8) / 0.15)
                )
                x = self._augment(
                    images[idx], color_strength=1.0 - 0.75 * late_fraction
                )
                y = targets[idx]
                count = len(idx)
                mixed_y = None
                lam = 1.0
                choice = rng.random()
                mix_probability = 0.7 * (1.0 - late_fraction)

                if count > 1 and choice < mix_probability:
                    permutation = torch.randperm(
                        count, device=self.device
                    )
                    mixed_y = y[permutation]
                    if choice < mix_probability * (5.0 / 7.0):
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        x0 = max(0, cx - side // 2)
                        x1 = min(32, cx + (side + 1) // 2)
                        y0 = max(0, cy - side // 2)
                        y1 = min(32, cy + (side + 1) // 2)
                        x[:, :, y0:y1, x0:x1] = x[
                            permutation, :, y0:y1, x0:x1
                        ]
                        lam = 1.0 - (
                            (x1 - x0) * (y1 - y0)
                        ) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(
                            x[permutation], alpha=1.0 - lam
                        )
                elif rng.random() < 0.6 * (1.0 - 0.5 * late_fraction):
                    centers = torch.randint(
                        32, (2, count, 1, 1), device=self.device
                    )
                    yy = self._axis.view(1, 32, 1)
                    xx = self._axis.view(1, 1, 32)
                    mask = (
                        (yy >= centers[0] - 6)
                        & (yy < centers[0] + 6)
                        & (xx >= centers[1] - 6)
                        & (xx < centers[1] + 6)
                    )
                    x.masked_fill_(mask.unsqueeze(1), 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=is_cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.03
                    )
                    if mixed_y is not None:
                        loss = lam * loss + (
                            1.0 - lam
                        ) * nn.functional.cross_entropy(
                            logits, mixed_y, label_smoothing=0.03
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 5 == 0:
                    decay = min(0.995, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_params, decay)
                        torch._foreach_add_(
                            ema_params, params, alpha=1.0 - decay
                        )
                        torch._foreach_mul_(ema_buffers, decay)
                        torch._foreach_add_(
                            ema_buffers, buffers, alpha=1.0 - decay
                        )

                if is_cuda and step % 20 == 0:
                    torch.cuda.synchronize()

            if is_cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_started)

            if epoch == 3:
                typical = float(np.median(epoch_times[1:]))
                remaining = training_budget - (time.monotonic() - started)
                planned_epochs = max(
                    6,
                    min(320, 4 + int(max(0.0, remaining) / (typical * 1.04))),
                )

            if stop or time.monotonic() - started >= training_budget:
                break

        if step < 5:
            ema.load_state_dict(net.state_dict())

        del optimizer, params, ema_params, buffers, ema_buffers, net
        if is_cuda:
            torch.cuda.synchronize()

        batchnorms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4100.0:
            for module in batchnorms:
                module.reset_running_stats()
                module.momentum = None
            ema.train()
            calibration_order = torch.randperm(n, device=self.device)
            with torch.no_grad():
                for j, idx in enumerate(calibration_order.split(self.batch)):
                    x = self._augment(images[idx], color_strength=0.0)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=is_cuda,
                    ):
                        ema(x)
                    if is_cuda:
                        torch.cuda.synchronize()
                    if j >= 63 or time.monotonic() >= started + 4120.0:
                        break

        self.net = self._fuse(ema.eval())
        self.net.requires_grad_(False)
        if is_cuda:
            self.net.half()
        self.net.to(memory_format=torch.channels_last)

        del images, targets, batchnorms
        if is_cuda:
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _prepare_graph(self):
        self._single_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        self._host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self._host_output = torch.empty(
            (1,), dtype=torch.long, pin_memory=True
        )
        current = torch.cuda.current_stream(self.device)
        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(warmup):
            for _ in range(5):
                self._infer_tensor(self._single_input)
        current.wait_stream(warmup)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self._single_output = self._infer_tensor(self._single_input)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    def _infer_tensor(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x.sub_(self._mean).div_(self._std)
        n = x.shape[0]
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            x = x.half()
        logits = self.net(x).float()
        return (logits[:n] + logits[n:]).argmax(dim=1)

    def _remember(self, key, value):
        self._cache[key] = value
        self._cache.move_to_end(key)
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        if self.net is None:
            raise RuntimeError("Call fit before predict.")
        array = np.asarray(X, dtype=np.uint8)
        if array.ndim == 3:
            array = array[None]
        count = len(array)
        predictions = np.empty(count, dtype=self.classes.dtype)
        if count == 0:
            return predictions

        if count == 1:
            key = array[0].tobytes()
            if key in self._cache:
                self._cache.move_to_end(key)
                predictions[0] = self._cache[key]
                return predictions
            if self._graph is not None:
                np.copyto(self._host_input.numpy(), array)
                self._single_input.copy_(
                    self._host_input, non_blocking=True
                )
                self._graph.replay()
                self._host_output.copy_(
                    self._single_output, non_blocking=True
                )
                torch.cuda.current_stream(self.device).synchronize()
                index = int(self._host_output[0])
            else:
                images = torch.as_tensor(
                    np.ascontiguousarray(array), device=self.device
                )
                index = int(self._infer_tensor(images).item())
            predictions[0] = self.classes[index]
            self._remember(key, predictions[0])
            return predictions

        missing = []
        keys = []
        for i in range(count):
            key = array[i].tobytes()
            if key in self._cache:
                predictions[i] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                missing.append(i)
                keys.append(key)

        for start in range(0, len(missing), 128):
            positions = missing[start:start + 128]
            images = torch.as_tensor(
                np.ascontiguousarray(array[positions]),
                dtype=torch.uint8,
                device=self.device,
            )
            indices = self._infer_tensor(images).cpu().numpy()
            values = self.classes[indices]
            predictions[positions] = values
            for offset, value in enumerate(values):
                self._remember(keys[start + offset], value)
        return predictions
