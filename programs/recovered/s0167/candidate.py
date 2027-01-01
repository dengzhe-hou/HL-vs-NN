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
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        h = F.silu(self.bn1(x))
        residual = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        return residual + self.conv2(F.silu(self.bn2(h)))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, 1, 1, bias=False)
        blocks = []
        cin = 48
        for stage, width in enumerate((64, 128, 256)):
            for j in range(3):
                blocks.append(_Block(cin, width, 2 if stage and j == 0 else 1))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(F.silu(self.norm(x)).mean((2, 3)))


class Classifier:
    def _augment(self, images, ids, cutmix):
        device = ids.device
        b = len(ids)
        axis = self.axis
        shifts = torch.randint(-4, 5, (2, b, 1, 1), device=device)
        rows = axis.view(1, 32, 1) + shifts[0]
        flip = torch.rand((b, 1, 1), device=device) < 0.5
        cols = torch.where(flip, 31 - axis, axis) + shifts[1]
        rows = 31 - (31 - rows.abs()).abs()
        cols = 31 - (31 - cols.abs()).abs()
        x = images[ids[:, None, None], rows, cols].to(self.dtype)
        gain = torch.empty((b, 1, 1, 3), device=device, dtype=self.dtype).uniform_(0.85, 1.15)
        bias = torch.empty((b, 1, 1, 1), device=device, dtype=self.dtype).uniform_(-0.22, 0.22)
        x = (x - self.mean) * self.invstd * gain + bias
        center = torch.randint(32, (2, b, 1, 1), device=device)
        if cutmix:
            side = torch.sqrt(torch.rand((b, 1, 1), device=device)) * 32
        else:
            side = torch.randint(5, 17, (b, 1, 1), device=device)
        mask = ((axis.view(1, 32, 1) - center[0]).abs() < side / 2) & (
            (axis - center[1]).abs() < side / 2)
        if cutmix:
            x = torch.where(mask[..., None], x.roll(1, 0), x)
            ratio = mask.float().mean((1, 2))
        else:
            x.masked_fill_(mask[..., None], 0)
            ratio = torch.zeros(b, device=device)
        return x.permute(0, 3, 1, 2), ratio

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        sample = images[::8].float()
        self.mean = sample.mean((0, 1, 2)).to(self.dtype)
        self.invstd = sample.std((0, 1, 2), unbiased=False).clamp_min(1).reciprocal().to(self.dtype)
        del sample
        self.axis = torch.arange(32, device=self.device)
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last)
        params = list(self.net.parameters())
        ema = [p.detach().clone() for p in params]
        opt = torch.optim.SGD(
            [{"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in params if p.ndim == 1]}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda)
        b = min(256, len(labels))
        total_epochs = 240
        times = []
        step = 0
        self.net.train()
        for epoch in range(240):
            tick = time.monotonic()
            if times:
                estimated = float(np.median(times[-5:]))
                remaining = 4140 - (tick - start)
                if remaining < estimated * 1.02:
                    break
                total_epochs = min(240, epoch + max(1, int(remaining / estimated)))
            progress = epoch / max(1, total_epochs - 1)
            lr = 0.16 * min(1.0, (epoch + 1) / 5) * (
                0.012 + 0.988 * (1 + math.cos(math.pi * progress)) / 2)
            for group in opt.param_groups:
                group["lr"] = lr
            order = torch.randperm(len(labels), device=self.device)
            if len(order) % b:
                order = torch.cat((order, order[:b - len(order) % b]))
            for ids in order.split(b):
                mix = rng.random() < (0.45 if progress < 0.9 else 0.15)
                x, ratio = self._augment(images, ids, mix)
                y = targets[ids]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = self.net(x)
                logp = logits.float().log_softmax(1)
                hard = logp.gather(1, y[:, None]).flatten()
                if mix:
                    other = logp.gather(1, y.roll(1)[:, None]).flatten()
                    hard = torch.lerp(hard, other, ratio)
                loss = -0.96 * hard.mean() - 0.04 * logp.mean()
                loss.backward()
                opt.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema, params, max(0.025, 5 / step))
                if step % 25 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() - start >= 4140:
                        break
            if cuda:
                torch.cuda.synchronize()
            times.append(time.monotonic() - tick)
            if epoch + 1 >= total_epochs or time.monotonic() - start >= 4140:
                break
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, ema)
            self.net.eval()
            if cuda:
                self.net.to(dtype=torch.float16)
                self.dtype = torch.float16
            self.mean = self.mean.to(self.dtype)
            self.invstd = self.invstd.to(self.dtype)
            self.graph = None
            if cuda:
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
        x = ((images.to(self.dtype) - self.mean) * self.invstd).permute(0, 3, 1, 2)
        logits = self.net(torch.cat((x, x.flip((3,))), 0)).float()
        a, b = logits.chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(X) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(X)))
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(0, len(X), 128):
            images = torch.as_tensor(np.ascontiguousarray(X[i:i + 128]), device=self.device)
            result[i:i + len(images)] = self.classes[self._infer(images).cpu().numpy()]
        return result
