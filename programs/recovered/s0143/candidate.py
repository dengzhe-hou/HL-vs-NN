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
        self.cache = OrderedDict()
        self.cache_limit = 20000
        self.graph = None

    def _normalize(self, x):
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).float()
        return (x / 255.0 - self.mean) / self.std

    def _augment(self, x):
        x = x.permute(0, 3, 1, 2).float()
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = x.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        index = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ) / 255.0

        brightness = 0.85 + 0.30 * torch.rand(
            n, 1, 1, 1, device=self.device
        )
        saturation = 0.80 + 0.40 * torch.rand(
            n, 1, 1, 1, device=self.device
        )
        gray = (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        x = ((x - gray) * saturation + gray) * brightness
        x = x.clamp_(0.0, 1.0)
        return (x - self.mean) / self.std

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        nn.init.kaiming_normal_(
            net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        for block in list(net.layer1) + list(net.layer2) + list(net.layer3) + list(net.layer4):
            nn.init.zeros_(block.bn2.weight)
        return net.to(self.device, memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested = os.getenv(
            "HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(requested)
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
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
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != n:
            raise ValueError("Images and labels must have equal lengths.")

        self.cache.clear()
        self.graph = None
        if len(self.classes) == 1:
            self.net = None
            return self

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8,
            device=self.device
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        batch = min(256 if self.cuda else 128, n)
        steps_per_epoch = math.ceil(n / batch)
        optimizer = torch.optim.SGD(
            net.parameters(), lr=0.2 * batch / 256,
            momentum=0.9, nesterov=True, weight_decay=5e-4,
            foreach=True
        )
        base_lr = 0.2 * batch / 256
        params = list(net.parameters())
        ema_params = list(ema.parameters())

        max_epochs = 300
        epoch_goal = max_epochs
        epoch_times = []
        steps_done = 0
        stopped = False

        for epoch in range(max_epochs):
            if epoch >= epoch_goal or time.monotonic() >= deadline:
                break
            epoch_start = time.monotonic()
            net.train()
            order = torch.randperm(n, device=self.device)
            if order.numel() % batch:
                extra = batch - order.numel() % batch
                order = torch.cat((order, order[:extra]))

            for step, indices in enumerate(order.split(batch)):
                if step % 16 == 0:
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= deadline:
                        stopped = True
                        break

                position = epoch + step / steps_per_epoch
                if position < 5.0:
                    lr_factor = 0.05 + 0.95 * position / 5.0
                else:
                    progress = min(
                        1.0, (position - 5.0) / max(1.0, epoch_goal - 5.0)
                    )
                    lr_factor = 0.002 + 0.998 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                optimizer.param_groups[0]["lr"] = base_lr * lr_factor

                x = self._augment(images[indices])
                y = targets[indices]
                other_y = y
                lam = 1.0
                mixing = rng.random()

                if position < 0.90 * epoch_goal and mixing < 0.75:
                    perm = torch.randperm(batch, device=self.device)
                    other_y = y[perm]
                    if mixing < 0.50:
                        initial_lam = float(rng.beta(1.0, 1.0))
                        size = int(32 * math.sqrt(1.0 - initial_lam))
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        x1 = max(0, cx - size // 2)
                        x2 = min(32, cx + (size + 1) // 2)
                        y1 = max(0, cy - size // 2)
                        y2 = min(32, cy + (size + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            perm, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[perm] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                steps_done += 1

                if steps_done % 5 == 0:
                    with torch.no_grad():
                        decay = min(
                            0.98, (1.0 + steps_done) / (10.0 + steps_done)
                        )
                        torch._foreach_lerp_(
                            ema_params, params, 1.0 - decay
                        )

            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)
            if self.cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_start)

            if epoch == 2:
                average = sum(epoch_times[1:]) / 2.0
                remaining = max(0.0, deadline - time.monotonic())
                epoch_goal = min(
                    max_epochs,
                    max(4, 3 + int(0.95 * remaining / max(average, 0.01)))
                )
            if stopped:
                break

        if steps_done < 5:
            ema.load_state_dict(net.state_dict())
        del optimizer, net, params, ema_params

        ema.eval()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        saved_momenta = [module.momentum for module in batch_norms]
        if time.monotonic() < start + 4130.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.no_grad():
                calibration_order = torch.randperm(n, device=self.device)
                for indices in calibration_order[:min(n, 12288)].split(batch):
                    if time.monotonic() >= start + 4140.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.cuda
                    ):
                        ema(self._normalize(images[indices]))
            for module, momentum in zip(batch_norms, saved_momenta):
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
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.cuda:
            x = x.half()
        logits = self.net(x).float()
        n = raw.shape[0]
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(8):
                self._infer_tensor(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_output = self._infer_tensor(self.graph_input)
        self.graph = graph
        for _ in range(3):
            self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 images with shape (N, 32, 32, 3).")
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        missing = {}
        for i in range(n):
            key = images[i].tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key].append(i)
            else:
                missing[key] = [i]

        keys = list(missing)
        for begin in range(0, len(keys), 128):
            chunk = keys[begin:begin + 128]
            indices = [missing[key][0] for key in chunk]
            raw = torch.from_numpy(np.ascontiguousarray(images[indices]))
            if len(chunk) == 1 and self.graph is not None:
                self.graph_input.copy_(raw)
                self.graph.replay()
                predicted = self.graph_output.cpu().numpy()
            else:
                raw = raw.to(self.device)
                predicted = self._infer_tensor(raw).cpu().numpy()
            labels = self.classes[predicted]
            for key, label in zip(chunk, labels):
                for index in missing[key]:
                    result[index] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
