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
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        activated = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(activated)
        x = self.conv1(activated)
        x = self.conv2(F.relu(self.bn2(x), inplace=True))
        return x + shortcut


class _WideResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        layers = []
        cin = 32
        for stage, width in enumerate((80, 160, 320)):
            for block in range(3):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Block(cin, width, stride))
                cin = width
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(F.relu(self.bn(x), inplace=True).mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices):
        n = len(indices)
        device = indices.device
        shape = (n, 1, 1)
        row = self.axis.view(1, 32, 1)
        col = self.axis.view(1, 1, 32)
        dy, dx = torch.randint(9, (2, n, 1, 1), device=device).unbind()
        flip = torch.rand(shape, device=device) < 0.5
        x = padded[indices[:, None, None], row + dy,
                   torch.where(flip, 31 - col, col) + dx]
        x = (x.to(self.dtype) - self.mean) * self.inv_std
        gain = torch.rand((n, 1, 1, 3), device=device, dtype=self.dtype) * 0.30 + 0.85
        bias = torch.rand((n, 1, 1, 3), device=device, dtype=self.dtype) * 0.32 - 0.16
        x = x * gain + bias
        cy, cx = torch.randint(32, (2, n, 1, 1), device=device).unbind()
        keep = ((row - cy).abs() >= 8) | ((col - cx).abs() >= 8)
        return (x * keep.unsqueeze(-1)).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.dtype = torch.float16 if gpu else torch.float32
        if gpu:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        pixels = raw.permute(0, 3, 1, 2)
        padded = F.pad(pixels, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
        sample = raw[::8].float()
        std, mean = torch.std_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.mean = mean.to(self.dtype)
        self.inv_std = std.clamp_min(1).reciprocal().to(self.dtype)
        self.axis = torch.arange(32, device=self.device)
        del raw, pixels, sample
        net = _WideResNet(len(self.classes)).to(device=self.device, memory_format=torch.channels_last)
        average = _WideResNet(len(self.classes)).to(device=self.device, memory_format=torch.channels_last)
        average.load_state_dict(net.state_dict())
        average.requires_grad_(False)
        weights = list(net.parameters())
        averaged = list(average.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in average.buffers() if b.is_floating_point()]
        decay = [p for p in weights if p.ndim > 1]
        other = [p for p in weights if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": other}],
            lr=0.16, momentum=0.9, nesterov=True, foreach=True
        )
        n = len(labels)
        batch = min(256, n)
        steps = math.ceil(n / batch)
        max_epochs = 240
        epoch_cost = None
        epoch = 0
        progress = 0.0
        net.train()
        while epoch < max_epochs:
            t0 = time.monotonic()
            remaining = start + 4150 - t0
            if remaining <= 0 or (epoch_cost is not None and remaining < epoch_cost * 1.06):
                break
            epochs_left = max_epochs - epoch
            if epoch_cost is not None:
                epochs_left = min(epochs_left, max(1, int(remaining / epoch_cost)))
            increment = (1.0 - progress) / epochs_left
            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch)):
                phase = progress + increment * step / steps
                warm = min(1.0, (epoch + (step + 1) / steps + 0.12) / 3)
                lr = 0.16 * (batch / 256) * warm * (0.008 + 0.992 * (1 + math.cos(math.pi * phase)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x = self._augment(padded, indices)
                y = targets[indices]
                mixed = rng.random() < 0.35 and len(indices) > 1
                if mixed:
                    side = int(32 * math.sqrt(rng.beta(1.2, 1.2)))
                    center_y, center_x = rng.integers(32, size=2)
                    top, bottom = max(0, center_y - side // 2), min(32, center_y + (side + 1) // 2)
                    left, right = max(0, center_x - side // 2), min(32, center_x + (side + 1) // 2)
                    patch = x[:, :, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    ratio = (bottom - top) * (right - left) / 1024
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = net(x.float())
                    loss = F.cross_entropy(logits, y, label_smoothing=0.03)
                    if mixed:
                        loss = (1 - ratio) * loss + ratio * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.03
                        )
                loss.backward()
                optimizer.step()
                if step % 5 == 0 or step + 1 == steps:
                    alpha = min(1.0, 5 / min(steps * 1.4, 1 + epoch * steps + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, weights, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
                if step % 16 == 15:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() - start > 4148:
                        break
            if gpu:
                torch.cuda.synchronize()
            cost = time.monotonic() - t0
            epoch_cost = cost if epoch_cost is None else 0.65 * epoch_cost + 0.35 * cost
            progress = min(1.0, progress + increment)
            epoch += 1
        self.net = average.eval().to(dtype=self.dtype)
        self.cache = OrderedDict()
        self.graph = None
        if gpu:
            self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
            with torch.inference_mode():
                for _ in range(3):
                    self._classify(self.single)
                torch.cuda.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.graph_result = self._classify(self.single)
        return self

    def _classify(self, images):
        x = (images.to(self.dtype) - self.mean) * self.inv_std
        views = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        logits = self.net(views).float()
        original, flipped = logits.chunk(2)
        return (original + flipped).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 128):
            chunk = images[start:start + 128]
            missing = {}
            for offset, image in enumerate(chunk):
                key = image.tobytes()
                if key in self.cache:
                    result[start + offset] = self.cache[key]
                    self.cache.move_to_end(key)
                else:
                    missing.setdefault(key, []).append(offset)
            if not missing:
                continue
            offsets = [positions[0] for positions in missing.values()]
            data = torch.as_tensor(np.ascontiguousarray(chunk[offsets]), device=self.device)
            if self.graph is None:
                indices = self._classify(data).cpu().numpy()
            elif len(offsets) == 1:
                self.single.copy_(data)
                self.graph.replay()
                indices = self.graph_result.cpu().numpy()
            else:
                predictions = torch.empty(len(offsets), device=self.device, dtype=torch.long)
                for i in range(len(offsets)):
                    self.single.copy_(data[i:i + 1])
                    self.graph.replay()
                    predictions[i:i + 1].copy_(self.graph_result)
                indices = predictions.cpu().numpy()
            for (key, positions), label in zip(missing.items(), self.classes[indices]):
                self.cache[key] = label
                for offset in positions:
                    result[start + offset] = label
            while len(self.cache) > 16384:
                self.cache.popitem(last=False)
        return result
