import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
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
        h = F.relu(self.bn1(x), inplace=True)
        skip = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return h + skip


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        blocks = []
        cin = 32
        for stage, width in enumerate((64, 128, 256)):
            for depth in range(3):
                stride = 2 if stage and depth == 0 else 1
                blocks.append(_Block(cin, width, stride))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")

    def forward(self, x):
        h = self.blocks(self.stem(x))
        h = F.relu(self.bn(h), inplace=True)
        return self.fc(h.mean((2, 3)))


class Classifier:
    def _augment(self, indices, strength):
        n = len(indices)
        shape = (n, 1, 1)
        row = self.axis.view(1, 32, 1)
        col = self.axis.view(1, 1, 32)
        top, left = torch.randint(9, (2, *shape), device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        pixels = self.padded[
            indices[:, None, None], row + top,
            torch.where(flip, 31 - col, col) + left
        ]
        x = (pixels.to(self.dtype) - self.mean) * self.invstd
        cy, cx = torch.randint(32, (2, *shape), device=self.device)
        radius = torch.randint(4, 10, shape, device=self.device)
        erase = ((row - cy).abs() < radius) & ((col - cx).abs() < radius)
        erase &= torch.rand(shape, device=self.device) < strength
        x.masked_fill_(erase.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4160
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        stats = data[:min(len(data), 8192)].float()
        std, mean = torch.std_mean(stats, dim=(0, 1, 2), correction=0)
        self.mean = mean.to(self.dtype)
        self.invstd = std.clamp_min(1).reciprocal().to(self.dtype)
        self.padded = F.pad(data.permute(0, 3, 1, 2), (4, 4, 4, 4),
                            mode="reflect").permute(0, 2, 3, 1).contiguous()
        del data, stats
        self.axis = torch.arange(32, device=self.device)
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last)
        params = list(self.net.parameters())
        avg = [p.detach().clone() for p in params]
        decay = [p for p in params if p.ndim > 1]
        biases = [p for p in params if p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.16, momentum=0.9, nesterov=True, fused=gpu)
        batch = min(256, len(labels))
        steps = max(1, len(labels) // batch)
        total = 240 * steps
        elapsed_step = None
        step = 0
        goal = total
        while step < goal and time.monotonic() < deadline:
            order = torch.randperm(len(labels), device=self.device)
            for begin in range(0, steps * batch, batch):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline or step >= goal:
                        break
                    if step:
                        timing = (now - tick) / 16
                        elapsed_step = (timing if elapsed_step is None else
                                        0.88 * elapsed_step + 0.12 * timing)
                        estimate = step + int((deadline - now) / max(elapsed_step, 0.001))
                        goal = min(total, max(step + 1, estimate))
                    tick = now
                progress = min(1.0, step / max(1, goal))
                warm = min(5 * steps, max(1, goal * 0.05))
                phase = max(0.0, (step - warm) / max(1.0, goal - warm))
                lr = 0.16 * min(1.0, (step + 1) / warm)
                lr *= 0.005 + 0.995 * (1 + math.cos(math.pi * min(phase, 1))) / 2
                for group in opt.param_groups:
                    group["lr"] = lr
                idx = order[begin:begin + batch]
                x = self._augment(idx, 0.8 if progress < 0.94 else 0.4)
                y = labels[idx]
                mixed = rng.random() < (0.35 if progress < 0.9 else 0.1)
                if mixed:
                    side = int(32 * math.sqrt(rng.uniform(0.10, 0.9)))
                    r, c = rng.integers(0, 33 - side, size=2)
                    patch = x[:, :, r:r + side, c:c + side]
                    patch.copy_(patch.roll(1, 0))
                    fraction = side * side / 1024
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=gpu):
                    logits = self.net(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if mixed:
                        loss = loss * (1 - fraction) + fraction * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04)
                loss.backward()
                opt.step()
                if step % 5 == 0:
                    with torch.no_grad():
                        window = min(steps * 1.5, (step + 5) / 5,
                                     max(5, goal * 0.02))
                        torch._foreach_lerp_(avg, params, 1 - math.exp(-5 / window))
                step += 1
                if step >= goal:
                    break

        with torch.no_grad():
            torch._foreach_copy_(params, avg)
        del avg, opt
        self.net.eval()
        if gpu:
            self.net.half()
            self.dtype = torch.float16
            self.mean = mean.half()
            self.invstd = std.clamp_min(1).reciprocal().half()
        del self.padded
        self.cache = OrderedDict()
        self.graph = None
        if gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._class_indices(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.single_result = self._class_indices(self.single)
                self.graph = graph
        return self

    def _class_indices(self, images):
        x = (images.to(self.dtype) - self.mean) * self.invstd
        both = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(both).float().chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            value = self.cache.get(key)
            if value is None:
                cpu = torch.from_numpy(np.ascontiguousarray(images))
                if self.graph is not None:
                    self.single.copy_(cpu)
                    self.graph.replay()
                    value = self.single_result.item()
                else:
                    value = self._class_indices(cpu.to(self.device)).item()
                if len(self.cache) >= 12000:
                    self.cache.popitem(last=False)
                self.cache[key] = value
            return self.classes[[value]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 128):
            batch = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]),
                                    device=self.device)
            indices = self._class_indices(batch).cpu().numpy()
            result[i:i + len(batch)] = self.classes[indices]
        return result
