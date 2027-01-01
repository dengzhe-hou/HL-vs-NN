import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.skip = None
        if stride != 1 or inputs != outputs:
            self.skip = nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return h + shortcut


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        layers = []
        inputs = 32
        for stage, width in enumerate((64, 128, 256)):
            for block in range(4):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Block(inputs, width, stride))
                inputs = width
        self.layers = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(inputs)
        self.fc = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                       nonlinearity="relu")

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.relu(self.norm(x), inplace=True).mean((2, 3))
        return self.fc(x)


class Classifier:
    def _augment(self, padded, ids, axis, rng, progress):
        size = ids.numel()
        shape = (size, 1, 1)
        offsets = torch.randint(9, (2, size, 1, 1), device=self.device)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(shape, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[ids[:, None, None], rows, cols].float()
        x = (x - self.mean) * self.inv_std
        gain = torch.empty((size, 1, 1, 3), device=self.device).uniform_(0.84, 1.16)
        bias = torch.empty_like(gain).uniform_(-0.16, 0.16)
        x = x * gain + bias

        ratio = 1.0
        if progress < 0.90 and rng.random() < 0.45:
            side = int(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(0, 32, size=2)
            top, bottom = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            left, right = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            ratio = 1.0 - (bottom - top) * (right - left) / 1024.0
        elif rng.random() < 0.75:
            centers = torch.randint(32, (2, size, 1, 1), device=self.device)
            side = int(rng.integers(7, 17))
            dy = axis.view(1, 32, 1) - centers[0]
            dx = axis - centers[1]
            mask = ((dy + side // 2 >= 0) & (dy + side // 2 < side) &
                    (dx + side // 2 >= 0) & (dx + side // 2 < side))
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2), float(ratio)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        sample = images[::8].float()
        var, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = var.clamp_min(1.0).rsqrt()
        del sample
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del images
        count = len(targets)
        batch = min(256, count)
        steps = math.ceil(count / batch)
        net = _Network(len(self.classes)).to(device=self.device,
                                             memory_format=torch.channels_last)
        ema = _Network(len(self.classes)).to(device=self.device,
                                             memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        weights = [p for p in net.parameters() if p.ndim > 1]
        biases = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.1, momentum=0.9, nesterov=True, fused=gpu)
        source = [p.detach() for p in net.parameters()]
        average = list(ema.parameters())
        source_buffers = [b for b in net.buffers() if b.is_floating_point()]
        average_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        axis = torch.arange(32, device=self.device)
        limit = steps * 220
        total = limit
        step = 0
        duration = None
        finished = False
        while not finished:
            order = torch.randperm(count, device=self.device)
            for ids in order.split(batch):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if step:
                        measured = (now - previous) / 16
                        duration = measured if duration is None else (
                            0.85 * duration + 0.15 * measured)
                        remaining = deadline - now
                        if remaining <= max(2.0, 17 * duration):
                            finished = True
                            break
                        total = min(limit, step + max(1, int(remaining / duration)))
                    previous = now
                progress = max(step / max(1, total), 0.0)
                warm = min(4 * steps, max(16, int(total * 0.04)))
                if step < warm:
                    factor = 0.08 + 0.92 * step / warm
                else:
                    phase = (step - warm) / max(1, total - warm)
                    factor = 0.003 + 0.997 * (1 + math.cos(math.pi * phase)) / 2
                for group in optimizer.param_groups:
                    group["lr"] = 0.16 * batch / 256 * factor
                x, ratio = self._augment(padded, ids, axis, rng, progress)
                y = targets[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=0.04)
                    if ratio < 1:
                        other = F.cross_entropy(logits.float(), y.roll(1),
                                                label_smoothing=0.04)
                        loss = ratio * loss + (1 - ratio) * other
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0 or step == 1:
                    window = min(step, max(5, min(3 * steps, total * 0.024)))
                    alpha = min(1.0, 5.0 / window)
                    torch._foreach_lerp_(average, source, alpha)
                    torch._foreach_lerp_(average_buffers, source_buffers, alpha)
                if step >= limit:
                    finished = True
                    break
        self.net = ema.eval()
        if gpu:
            self.net.half()
        self.graph = None
        if gpu:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._infer(self.single)
        return self

    def _infer(self, images):
        x = (images.float() - self.mean) * self.inv_std
        if self.device.type == "cuda":
            x = x.half()
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        first, second = self.net(x).float().chunk(2, dim=0)
        return (first + second).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return self.classes[:0].copy()
        outputs = []
        for i in range(len(images)):
            image = torch.from_numpy(np.ascontiguousarray(images[i:i + 1]))
            if self.graph is not None and image.dtype == torch.uint8:
                self.single.copy_(image)
                self.graph.replay()
                result = self.single_result
            else:
                result = self._infer(image.to(self.device))
            outputs.append(result.item())
        return self.classes[outputs]
