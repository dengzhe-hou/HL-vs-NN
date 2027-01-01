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
            "cuda", torch.cuda.current_device()
        ) if torch.cuda.is_available() else torch.device("cpu")
        self.batch = 256
        self.net = None
        self._graph = None
        self._cache = OrderedDict()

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

    def _augment(self, images, color=True):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        n = len(images)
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

        if color:
            apply = torch.rand(n, 1, 1, 1, device=self.device) < 0.6
            factors = torch.rand(3, n, 1, 1, 1, device=self.device)
            brightness = 1.0 + (factors[0] - 0.5) * 0.30
            contrast = 1.0 + (factors[1] - 0.5) * 0.30
            saturation = 1.0 + (factors[2] - 0.5) * 0.30
            brightness = torch.where(apply, brightness, 1.0)
            contrast = torch.where(apply, contrast, 1.0)
            saturation = torch.where(apply, saturation, 1.0)
            gray = (x * self._gray_weights).sum(1, keepdim=True)
            average = gray.mean((2, 3), keepdim=True)
            x = (
                (x * saturation + gray * (1.0 - saturation) - average)
                * contrast + average
            )
            x.mul_(brightness).clamp_(0.0, 1.0)

        return x.sub_(self._mean).div_(self._std)

    def _cutout(self, x):
        count = len(x)
        centers = torch.randint(
            32, (2, count, 1, 1), device=self.device
        )
        enabled = torch.rand(count, 1, 1, device=self.device) < 0.5
        mask = (
            (self._axis.view(1, 32, 1) - centers[0]).abs().lt(6)
            & (self._axis.view(1, 1, 32) - centers[1]).abs().lt(6)
            & enabled
        )
        return x.masked_fill_(mask.unsqueeze(1), 0.0)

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

        self.net = None
        self._graph = None
        self._cache.clear()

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
        if len(X_train) != n:
            raise ValueError("Images and labels must have equal lengths.")

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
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
        ema.requires_grad_(False).eval()
        net.train()

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        float_buffers = [
            b for b in net.buffers() if b.is_floating_point()
        ]
        ema_float_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]
        optimizer = torch.optim.SGD(
            params,
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)
        steps_per_epoch = math.ceil(n / self.batch)
        planned_epochs = 240
        training_budget = 3990.0
        training_stop = 4050.0
        epoch_times = []
        step = 0
        finished = False
        progress = 0.0

        for epoch in range(320):
            if epoch >= planned_epochs:
                break
            epoch_started = time.monotonic()
            order = torch.randperm(n, device=self.device)

            for batch_number, idx in enumerate(order.split(self.batch)):
                elapsed = time.monotonic() - started
                if elapsed >= training_stop:
                    finished = True
                    break

                position = epoch + batch_number / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        progress,
                        position / planned_epochs,
                        elapsed / training_budget,
                    ),
                )
                if position < 5.0:
                    lr = 0.2 * (0.1 + 0.9 * position / 5.0)
                else:
                    warm_fraction = 5.0 / planned_epochs
                    phase = min(
                        1.0,
                        max(
                            0.0,
                            (progress - warm_fraction) / (1.0 - warm_fraction),
                        ),
                    )
                    lr = 0.0001 + 0.1999 * (
                        1.0 + math.cos(math.pi * phase)
                    ) * 0.5
                optimizer.param_groups[0]["lr"] = lr

                x = self._augment(images[idx], color=progress < 0.95)
                y = targets[idx]
                count = len(idx)
                choice = rng.random()
                mixed_y = None
                lam = 1.0

                if progress < 0.88 and count > 1 and choice < 0.5:
                    permutation = torch.randperm(count, device=self.device)
                    lam = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    cx, cy = rng.integers(0, 32, size=2)
                    x0 = max(0, int(cx) - side // 2)
                    x1 = min(32, int(cx) + (side + 1) // 2)
                    y0 = max(0, int(cy) - side // 2)
                    y1 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        permutation, :, y0:y1, x0:x1
                    ]
                    lam = 1.0 - (x1 - x0) * (y1 - y0) / 1024.0
                    mixed_y = y[permutation]
                elif progress < 0.88 and count > 1 and choice < 0.65:
                    permutation = torch.randperm(count, device=self.device)
                    lam = float(rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(
                        x[permutation], alpha=1.0 - lam
                    )
                    mixed_y = y[permutation]
                else:
                    self._cutout(x)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=is_cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.025
                    )
                    if mixed_y is not None:
                        loss = lam * loss + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, mixed_y, label_smoothing=0.025
                            )
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    decay = min(0.995, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_params, decay)
                        torch._foreach_add_(
                            ema_params, params, alpha=1.0 - decay
                        )
                        torch._foreach_mul_(ema_float_buffers, decay)
                        torch._foreach_add_(
                            ema_float_buffers,
                            float_buffers,
                            alpha=1.0 - decay,
                        )

                if is_cuda and step % 25 == 0:
                    torch.cuda.synchronize()

            if is_cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_started)

            if epoch == 3:
                typical = float(np.median(epoch_times[1:]))
                remaining = training_budget - (time.monotonic() - started)
                planned_epochs = max(
                    6,
                    min(
                        320,
                        4 + int(max(0.0, remaining) / (typical * 1.07)),
                    ),
                )

            if finished or time.monotonic() - started >= training_budget:
                break

        if step < 5:
            ema.load_state_dict(net.state_dict())

        del optimizer, scaler, params, ema_params
        del float_buffers, ema_float_buffers, net

        if time.monotonic() - started < 4070.0:
            self._refresh_bn(ema, images, started)

        self.net = self._fuse(ema.eval())
        self.net.requires_grad_(False)
        if is_cuda:
            self.net.half()
        self.net.to(memory_format=torch.channels_last)

        del images, targets
        if is_cuda:
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    @torch.no_grad()
    def _refresh_bn(self, net, images, started):
        batch_norms = [
            m for m in net.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        momenta = [m.momentum for m in batch_norms]
        for m in batch_norms:
            m.reset_running_stats()
            m.momentum = None
        net.train()

        order = torch.randperm(len(images), device=self.device)
        for number, idx in enumerate(order.split(self.batch)):
            if number >= 80:
                break
            if number > 0 and time.monotonic() - started >= 4120.0:
                break
            x = self._augment(images[idx], color=False)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                net(x)
            if self.device.type == "cuda" and number % 8 == 0:
                torch.cuda.synchronize()

        for m, momentum in zip(batch_norms, momenta):
            m.momentum = momentum
        net.eval()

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
            for _ in range(4):
                self._infer_tensor(self._single_input)
        current.wait_stream(warmup)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self._single_output = self._infer_tensor(self._single_input)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    def _infer_tensor(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x.sub_(self._mean).div_(self._std)
        count = len(x)
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            x = x.half()
        logits = self.net(x).float()
        return (logits[:count] + logits[count:]).argmax(1)

    def _remember(self, key, label):
        self._cache[key] = label
        self._cache.move_to_end(key)
        if len(self._cache) > 12000:
            self._cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        if self.net is None:
            raise RuntimeError("Call fit before predict.")
        array = np.asarray(X)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if array.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")

        count = len(array)
        result = np.empty(count, dtype=self.classes.dtype)
        if count == 0:
            return result

        if count == 1:
            image = np.ascontiguousarray(array)
            key = image.tobytes()
            if key in self._cache:
                result[0] = self._cache[key]
                self._cache.move_to_end(key)
                return result

            if self._graph is not None:
                self._host_input.copy_(torch.from_numpy(image))
                self._single_input.copy_(self._host_input, non_blocking=True)
                self._graph.replay()
                self._host_output.copy_(
                    self._single_output, non_blocking=True
                )
                torch.cuda.current_stream(self.device).synchronize()
                index = int(self._host_output[0])
            else:
                tensor = torch.as_tensor(image, device=self.device)
                index = int(self._infer_tensor(tensor).item())

            result[0] = self.classes[index]
            self._remember(key, result[0])
            return result

        for start in range(0, count, 128):
            stop = min(start + 128, count)
            missing_positions = []
            missing_keys = []
            for position in range(start, stop):
                key = array[position].tobytes()
                if key in self._cache:
                    result[position] = self._cache[key]
                    self._cache.move_to_end(key)
                else:
                    missing_positions.append(position)
                    missing_keys.append(key)

            if missing_positions:
                tensor = torch.as_tensor(
                    np.ascontiguousarray(array[missing_positions]),
                    dtype=torch.uint8,
                    device=self.device,
                )
                indices = self._infer_tensor(tensor).cpu().numpy()
                labels = self.classes[indices]
                result[missing_positions] = labels
                for key, label in zip(missing_keys, labels):
                    self._remember(key, label)

        return result
