import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


def _make_network(num_classes):
    net = resnet18(weights=None, num_classes=num_classes)
    net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    net.maxpool = nn.Identity()
    for module in net.modules():
        if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
            nn.init.zeros_(module.bn2.weight)
    return net


def _fuse_network(net):
    fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
    net.conv1 = fuse(net.conv1, net.bn1)
    net.bn1 = nn.Identity()
    for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
        for block in stage:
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


class Classifier:
    def __init__(self):
        self.batch = 256
        self.max_epochs = 240
        self.cache_limit = 12000
        self.cache = OrderedDict()
        self.graph = None

    def _augment(self, raw):
        x = raw.permute(0, 3, 1, 2).float().div_(255.0)
        n = x.shape[0]
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        brightness = 1.0 + 0.4 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        contrast = 1.0 + 0.4 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        saturation = 1.0 + 0.4 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        x = x * brightness
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = (x - gray) * saturation + gray
        grayscale = torch.rand(n, 1, 1, 1, device=self.device) < 0.03
        x = torch.where(grayscale, gray, x).clamp_(0, 1)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def _update_ema(self):
        decay = min(0.995, (1.0 + self.ema_updates) / (10.0 + self.ema_updates))
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        torch._foreach_mul_(self.ema_float_buffers, decay)
        torch._foreach_add_(
            self.ema_float_buffers, self.train_float_buffers, alpha=1.0 - decay
        )
        for destination, source in self.integer_buffer_pairs:
            destination.copy_(source)
        self.ema_updates += 1

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_cuda = self.device.type == "cuda"
        self.cache.clear()
        self.graph = None

        if self.use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            free_memory, total_memory = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(0.1 * total_memory))
            allocation_limit = min(
                total_memory - reserve, free_memory - reserve
            )
            if allocation_limit <= 0:
                raise RuntimeError("Insufficient GPU memory after reservation.")
            torch.cuda.set_per_process_memory_fraction(
                allocation_limit / total_memory
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X_train = np.asarray(X_train)
        labels_input = np.asarray(y_train).reshape(-1)
        if (
            X_train.ndim != 4
            or X_train.shape[1:] != (32, 32, 3)
            or X_train.dtype != np.uint8
            or len(X_train) != len(labels_input)
            or len(X_train) == 0
        ):
            raise ValueError("Expected nonempty uint8 NHWC 32x32 RGB images.")

        self.classes, encoded = np.unique(labels_input, return_inverse=True)
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )

        net = _make_network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _make_network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        self.train_parameters = list(net.parameters())
        self.ema_parameters = list(ema.parameters())
        train_buffers = dict(net.named_buffers())
        ema_buffers = dict(ema.named_buffers())
        self.train_float_buffers = []
        self.ema_float_buffers = []
        self.integer_buffer_pairs = []
        for name, buffer in train_buffers.items():
            if buffer.is_floating_point():
                self.train_float_buffers.append(buffer)
                self.ema_float_buffers.append(ema_buffers[name])
            else:
                self.integer_buffer_pairs.append((ema_buffers[name], buffer))
        self.ema_updates = 0

        decayed = [p for p in net.parameters() if p.ndim > 1]
        undecayed = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [
                {"params": decayed, "weight_decay": 5e-4},
                {"params": undecayed, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_cuda)
        batch_size = self.batch if self.use_cuda else 128
        steps_per_epoch = math.ceil(len(images) / batch_size)
        planned_epochs = self.max_epochs
        epoch_times = []
        global_step = 0
        stop = False
        net.train()

        for epoch in range(self.max_epochs):
            epoch_start = time.monotonic()
            if epoch >= planned_epochs or epoch_start >= deadline - 3.0:
                break

            order = torch.randperm(len(images), device=self.device)
            for batch_index, indices in enumerate(order.split(batch_size)):
                if time.monotonic() >= deadline - 3.0:
                    stop = True
                    break

                position = epoch + batch_index / steps_per_epoch
                warmup = min(5.0, planned_epochs * 0.1)
                if position < warmup:
                    learning_rate = 0.2 * (0.1 + 0.9 * position / warmup)
                else:
                    progress = min(
                        1.0,
                        (position - warmup) / max(1.0, planned_epochs - warmup),
                    )
                    learning_rate = 0.0002 + 0.1998 * (
                        1.0 + math.cos(math.pi * progress)
                    ) * 0.5
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices])
                y = targets[indices]
                permutation = torch.randperm(len(indices), device=self.device)
                y_other = y[permutation]
                mixing = self.rng.random()
                lam = 1.0

                if mixing < 0.5:
                    sampled_lam = float(self.rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled_lam))
                    center_x, center_y = self.rng.integers(0, 32, size=2)
                    x1 = max(0, int(center_x) - side // 2)
                    x2 = min(32, int(center_x) + (side + 1) // 2)
                    y1 = max(0, int(center_y) - side // 2)
                    y2 = min(32, int(center_y) + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                elif mixing < 0.75:
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.1)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y_other, label_smoothing=0.1
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                global_step += 1
                if global_step % 5 == 0:
                    self._update_ema()

            if self.use_cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)

            if epoch >= 2 and not stop:
                recent_time = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, deadline - time.monotonic() - 8.0)
                affordable = epoch + 1 + int(remaining / (recent_time * 1.04))
                if epoch == 2:
                    planned_epochs = max(
                        epoch + 2, min(self.max_epochs, affordable)
                    )
                elif affordable < planned_epochs:
                    planned_epochs = max(epoch + 1, affordable)
            if stop:
                break

        self._update_ema()
        self.net = _fuse_network(ema.eval())
        if self.use_cuda:
            self.net.half()
        self.net.requires_grad_(False)
        self.train_parameters = []
        self.ema_parameters = []
        self.train_float_buffers = []
        self.ema_float_buffers = []
        self.integer_buffer_pairs = []
        del optimizer, scaler, net, images, targets
        if self.use_cuda:
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _forward_images(self, raw):
        dtype = torch.float16 if self.use_cuda else torch.float32
        x = raw.permute(0, 3, 1, 2).to(dtype=dtype).div_(255.0)
        x = (x - self.mean.to(dtype)) / self.std.to(dtype)
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        n = raw.shape[0]
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._forward_images(self.graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output = self._forward_images(self.graph_input)
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_input_array = self.host_input.numpy()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3) or X.dtype != np.uint8:
            raise ValueError("Expected uint8 NHWC 32x32 RGB images.")
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(X), dtype=self.classes.dtype)
        missing = OrderedDict()
        for i, image in enumerate(X):
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key][1].append(i)
            else:
                missing[key] = (image, [i])

        items = list(missing.items())
        for begin in range(0, len(items), 128):
            chunk = items[begin:begin + 128]
            if len(chunk) == 1 and self.graph is not None:
                np.copyto(self.host_input_array[0], chunk[0][1][0])
                self.graph_input.copy_(self.host_input, non_blocking=True)
                self.graph.replay()
                predictions = self.graph_output.cpu().numpy()
            else:
                raw = torch.as_tensor(
                    np.stack([entry[1][0] for entry in chunk]),
                    device=self.device,
                )
                predictions = self._forward_images(raw).cpu().numpy()

            for (key, (_, positions)), prediction in zip(chunk, predictions):
                label = self.classes[int(prediction)]
                result[positions] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
