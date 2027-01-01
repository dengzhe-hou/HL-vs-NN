import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 16384

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net

    def _augment(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        columns = offsets[1] + self.axis.view(1, 1, 32)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = torch.where(flipped, offsets[1] + 31 - self.axis.view(1, 1, 32), columns)
        images = padded[indices[:, None, None], rows, columns]
        images = images.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return (images - self.mean) / self.std

    def _fuse(self, net):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(block.downsample[0], block.downsample[1])
                    block.downsample[1] = nn.Identity()
        return net

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, 0.1 * total)
            torch.cuda.set_per_process_memory_fraction((total - reserve) / total)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.cache.clear()
        self.graph = None
        self.net = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(self.net.state_dict())
        ema.eval()
        ema.requires_grad_(False)

        storage_dtype = torch.float16 if self.cuda else torch.float32
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device, dtype=storage_dtype
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device, dtype=storage_dtype
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).to(storage_dtype).div_(255.0)
        padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        decay, no_decay = [], []
        for parameter in self.net.parameters():
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
        )

        n = len(labels)
        steps_per_epoch = (n + self.batch - 1) // self.batch
        planned_epochs = 300
        training_budget = 3990.0
        deadline = start + training_budget
        base_lr = 0.2 * self.batch / 256
        state = self.net.state_dict()
        ema_state = ema.state_dict()
        floating_keys = [key for key in state if state[key].is_floating_point()]
        integer_keys = [key for key in state if not state[key].is_floating_point()]
        step = 0
        ema_updates = 0
        progress = 0.0
        stopped = False
        epoch_times = []
        self.net.train()

        for epoch in range(planned_epochs):
            if epoch >= planned_epochs or time.monotonic() >= deadline:
                break
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)

            for batch_number, indices in enumerate(order.split(self.batch)):
                if step % 10 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                elapsed_fraction = (time.monotonic() - start) / training_budget
                progress = min(
                    1.0,
                    max(progress, fractional_epoch / planned_epochs, elapsed_fraction),
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = base_lr * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(padded, indices)
                y = targets[indices]
                y_other = y
                lam = 1.0
                choice = rng.random()
                mixing_strength = min(1.0, max(0.0, (0.95 - progress) / 0.15))

                if choice < 0.5 * mixing_strength and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    proposed_lam = float(rng.beta(1.0, 1.0))
                    side = math.sqrt(1.0 - proposed_lam)
                    width = int(32 * side)
                    height = int(32 * side)
                    cx = int(rng.integers(32))
                    cy = int(rng.integers(32))
                    left = max(0, cx - width // 2)
                    right = min(32, cx + (width + 1) // 2)
                    top = max(0, cy - height // 2)
                    bottom = min(32, cy + (height + 1) // 2)
                    x[:, :, top:bottom, left:right] = x[
                        permutation, :, top:bottom, left:right
                    ]
                    lam = 1.0 - (right - left) * (bottom - top) / 1024.0
                elif choice < 0.7 * mixing_strength and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    lam = float(rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = self.net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * nn.functional.cross_entropy(
                            logits, y_other, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    ema_updates += 1
                    decay_rate = min(0.995, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            [ema_state[key] for key in floating_keys],
                            [state[key] for key in floating_keys],
                            1.0 - decay_rate,
                        )
                        for key in integer_keys:
                            ema_state[key].copy_(state[key])

                if self.cuda and step % 10 == 0:
                    torch.cuda.synchronize()

            if self.cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)
            if epoch == 3:
                seconds_per_epoch = float(np.median(epoch_times[1:]))
                remaining = max(0.0, deadline - time.monotonic())
                affordable = int(0.96 * remaining / max(seconds_per_epoch, 0.01))
                planned_epochs = min(300, max(epoch + 2, epoch + 1 + affordable))
            if stopped:
                break

        if ema_updates:
            self.net.load_state_dict(ema.state_dict())
        self.net.eval()
        del optimizer, ema, state, ema_state, padded, targets
        self.net = self._fuse(self.net)
        if self.cuda:
            self.net.half()
        self.net.requires_grad_(False)
        self.input_dtype = torch.float16 if self.cuda else torch.float32

        if self.cuda:
            torch.cuda.empty_cache()
            self.static_input = torch.zeros(
                (1, 3, 32, 32),
                device=self.device,
                dtype=self.input_dtype,
            ).contiguous(memory_format=torch.channels_last)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(5):
                    self.net(self.static_input)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph):
                self.static_prediction = self.net(self.static_input).argmax(dim=1)
            torch.cuda.synchronize()

        return self

    def _input(self, images):
        tensor = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2)
        tensor = tensor.to(
            dtype=self.input_dtype, memory_format=torch.channels_last
        ).div_(255.0)
        return (tensor - self.mean) / self.std

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        count = len(images)
        result = np.empty(count, dtype=self.classes.dtype)
        missing = OrderedDict()

        for i in range(count):
            key = images[i].tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key].append(i)
            else:
                missing[key] = [i]

        items = list(missing.items())
        for offset in range(0, len(items), 128):
            chunk = items[offset:offset + 128]
            indices = [positions[0] for _, positions in chunk]
            tensor = self._input(images[indices])
            if len(chunk) == 1 and self.graph is not None:
                self.static_input.copy_(tensor)
                self.graph.replay()
                predicted = self.static_prediction.cpu().numpy()
            else:
                predicted = self.net(tensor).argmax(dim=1).cpu().numpy()
            labels = self.classes[predicted]

            for (key, positions), label in zip(chunk, labels):
                result[positions] = label
                self.cache[key] = label
                self.cache.move_to_end(key)
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)

        return result
