import math
import time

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
        self.skip = None
        if cin != cout or stride != 1:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        residual = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return residual + h


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        blocks = []
        cin = 48
        for width, stride in ((64, 1), (128, 2), (256, 2), (384, 2)):
            blocks.extend((_Block(cin, width, stride), _Block(width, width, 1)))
            cin = width
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.relu(self.bn(x), inplace=True).mean((2, 3))
        return self.fc(x)


class Classifier:
    def _augment(self, images, indices, erase):
        n = indices.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis[:, None]
        flipped = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flipped, 31 - axis, axis)
        x = images[indices[:, None, None], rows, cols].float()
        x = (x - self.mean) * self.invstd
        scales = 0.85 + 0.30 * torch.rand((n, 1, 1, 3), device=self.device)
        shifts = 0.16 * torch.randn((n, 1, 1, 3), device=self.device)
        x = x * scales + shifts
        if erase:
            center = torch.randint(32, (2, n, 1, 1), device=self.device)
            mask = ((axis[:, None] - center[0]).abs() < 6) & (
                (axis - center[1]).abs() < 6
            )
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, math.ceil(total * 0.10))
            budget = free - reserve
            if budget <= 0:
                raise RuntimeError("Insufficient free GPU memory for training")
            torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total))
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.axis = torch.arange(32, device=self.device)
        sample = images[::8].float()
        std, mean = torch.std_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.mean = mean
        self.invstd = std.clamp_min(1).reciprocal()
        del sample
        images = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        images = images.permute(0, 2, 3, 1).contiguous()
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.net.train()
        params = list(self.net.parameters())
        decay = [p for p in params if p.ndim > 1]
        nodecay = [p for p in params if p.ndim == 1]
        batch = 256 if gpu else 64
        peak_lr = 0.1 * batch / 128
        optimizer = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": nodecay}],
            lr=peak_lr, momentum=0.9, nesterov=True, fused=gpu,
        )
        ema = [p.detach().clone() for p in params]
        steps_per_epoch = math.ceil(len(labels) / batch)
        max_steps = steps_per_epoch * 220
        step = 0
        progress = 0.0
        stop = False
        while not stop:
            order = torch.randperm(len(labels), device=self.device)
            for indices in order.split(batch):
                if step % 8 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                    progress = max(elapsed / 4110.0, step / max_steps)
                    if progress >= 1:
                        stop = True
                        break
                    warm = min(1.0, (step + 1) / (2 * steps_per_epoch), progress / 0.04)
                    warm = max(0.05, warm)
                    cosine = (1 + math.cos(math.pi * progress)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = peak_lr * warm * (0.004 + 0.996 * cosine)
                use_cutmix = progress < 0.92 and rng.random() < 0.4 and len(indices) > 1
                x = self._augment(images, indices, not use_cutmix and rng.random() < 0.7)
                y = targets[indices]
                if use_cutmix:
                    side = int(round(32 * math.sqrt(rng.random())))
                    cy, cx = rng.integers(0, 32, size=2)
                    y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
                    x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
                    patch = x[:, :, y0:y1, x0:x1]
                    patch.copy_(patch.roll(1, dims=0))
                    fraction = ((y1 - y0) * (x1 - x0)) / 1024.0
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, enabled=gpu, dtype=torch.bfloat16):
                    logits = self.net(x)
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=0.05)
                    if use_cutmix:
                        mixed = F.cross_entropy(logits.float(), y.roll(1), label_smoothing=0.05)
                        loss = loss.lerp(mixed, fraction)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 4 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema, params, max(0.025, 4 / step))
        with torch.no_grad():
            if step >= 4:
                torch._foreach_copy_(params, ema)
        self.net.eval()
        self.graph = None
        if gpu:
            self.net.half()
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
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
        x = ((images.float() - self.mean) * self.invstd).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        views = torch.cat((x, x.flip((3,))), dim=0).contiguous(memory_format=torch.channels_last)
        left, right = self.net(views).float().chunk(2)
        return (left + right).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(X)), non_blocking=True)
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]

        result = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 128):
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 128]), device=self.device
            )
            indices = torch.empty(len(images), dtype=torch.long, device=self.device)
            for i in range(len(images)):
                image = images[i:i + 1]
                if self.graph is None:
                    prediction = self._infer(image)
                else:
                    self.single.copy_(image)
                    self.graph.replay()
                    prediction = self.single_result
                indices[i:i + 1].copy_(prediction)
            result[start:start + len(images)] = self.classes[indices.cpu().numpy()]
        return result
