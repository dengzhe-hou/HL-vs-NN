import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.projection = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.AvgPool2d(stride), nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.gate = None
        if attention:
            hidden = max(16, cout // 8)
            self.gate = nn.Sequential(
                nn.Linear(cout, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, cout)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        nn.init.constant_(self.bn2.weight, 0.5)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            scale = self.gate(h.mean((2, 3))).sigmoid() * 2
            h = h * scale[:, :, None, None]
        return F.relu(h + self.projection(x), inplace=True)


class _Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = [
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.ReLU(inplace=True)
        ]
        cin = 48
        for stage, width in enumerate((48, 112, 256, 448)):
            for block in range(3 if stage == 2 else 2):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Residual(cin, width, stride, stage >= 2))
                cin = width
        self.features = nn.Sequential(*layers)
        self.classify = nn.Linear(cin, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")

    def forward(self, x):
        return self.classify(self.features(x).mean((2, 3)))


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if gpu else "cpu")
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.graph = None
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.mean = torch.tensor([129.31, 124.02, 112.27], device=self.device)
        self.scale = torch.tensor([1 / 68.21, 1 / 65.41, 1 / 70.41], device=self.device)
        self.net = _Net(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        regularized = [p for p in self.net.parameters() if p.ndim > 1]
        plain = [p for p in self.net.parameters() if p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": regularized, "weight_decay": 0.00045}, {"params": plain}],
            lr=0.1, momentum=0.9, nesterov=True, fused=gpu,
        )
        n = len(labels)
        batch = min(256 if gpu else 64, n)
        steps = math.ceil(n / batch)
        axis = torch.arange(32, device=self.device)
        yy, xx = axis.view(1, 32, 1), axis.view(1, 1, 32)
        shape = (batch, 1, 1)
        epoch = 0
        horizon = 250
        epoch_time = None
        average = None
        floats = [v for v in self.net.state_dict().values() if v.is_floating_point()]
        while epoch < horizon and time.monotonic() < deadline:
            tick = time.monotonic()
            order = torch.randperm(n, device=self.device)
            if n % batch:
                order = torch.cat([order, order[:batch - n % batch]])
            for step, ids in enumerate(order.view(steps, batch)):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
                position = epoch + step / steps
                warm = min(5, horizon * 0.055)
                progress = min(1.0, position / horizon)
                if position < warm:
                    factor = 0.08 + 0.92 * position / warm
                else:
                    phase = (position - warm) / max(1.0, horizon - warm)
                    factor = 0.004 + 0.996 * (0.5 + 0.5 * math.cos(math.pi * phase))
                for group in opt.param_groups:
                    group["lr"] = 0.095 * (batch / 128) * factor

                offsets = torch.randint(-4, 5, (2,) + shape, device=self.device)
                flip = torch.rand(shape, device=self.device) < 0.5
                rows = yy + offsets[0]
                cols = torch.where(flip, 31 - xx, xx) + offsets[1]
                if rng.random() < 0.28:
                    shear = torch.rand(shape, device=self.device) * 0.48 - 0.24
                    if rng.random() < 0.5:
                        cols = cols + ((yy - 15.5) * shear).round().long()
                    else:
                        rows = rows + ((xx - 15.5) * shear).round().long()
                rows, cols = rows.abs(), cols.abs()
                rows = torch.minimum(rows, 62 - rows)
                cols = torch.minimum(cols, 62 - cols)
                x = images[ids[:, None, None], rows, cols].float()
                x.sub_(self.mean).mul_(self.scale)
                color = torch.rand((2, batch, 1, 1, 3), device=self.device)
                x.mul_(0.78 + 0.44 * color[0]).add_(0.52 * color[1] - 0.26)
                y = targets[ids]
                mode = rng.random()
                strength = min(1.0, (1 - progress) / 0.12)
                weight = 1.0
                if mode < 0.48 * strength:
                    side = max(1, round(32 * math.sqrt(rng.beta(1, 1))))
                    cy, cx = rng.integers(32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom = min(32, cy - side // 2 + side)
                    right = min(32, cx - side // 2 + side)
                    patch = x[:, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    weight -= (bottom - top) * (right - left) / 1024
                elif mode < 0.60 * strength:
                    weight = float(rng.beta(0.18, 0.18))
                    x.lerp_(x.roll(1, 0), 1 - weight)
                else:
                    centers = torch.randint(32, (2,) + shape, device=self.device)
                    half = int(rng.integers(4, 9))
                    mask = ((yy - centers[0]).abs() < half) & ((xx - centers[1]).abs() < half)
                    x.masked_fill_(mask[..., None], 0)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x.permute(0, 3, 1, 2))
                logp = F.log_softmax(logits.float(), dim=1)
                loss = -logp.gather(1, y[:, None]).mean()
                if weight < 1:
                    alternate = -logp.gather(1, y.roll(1)[:, None]).mean()
                    loss = weight * loss + (1 - weight) * alternate
                (0.965 * loss - 0.035 * logp.mean()).backward()
                opt.step()
                if progress >= 0.62 and step % 8 == 0:
                    with torch.no_grad():
                        if average is None:
                            average = [v.clone() for v in floats]
                        else:
                            alpha = 1 - math.exp(-8 / (steps * min(4, max(1, horizon * 0.025))))
                            torch._foreach_lerp_(average, floats, alpha)
            if gpu:
                torch.cuda.synchronize()
            epoch += 1
            now = time.monotonic()
            duration = now - tick
            epoch_time = duration if epoch_time is None else 0.75 * epoch_time + 0.25 * duration
            if epoch <= 5 or epoch % 4 == 0:
                horizon = min(250, epoch + int(max(0, deadline - now) / (1.006 * epoch_time)))
        with torch.no_grad():
            if average is not None:
                torch._foreach_copy_(floats, average)
        del average, opt
        self.net.requires_grad_(False).eval()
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
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = ((images.float() - self.mean) * self.scale).permute(0, 3, 1, 2)
        if x.is_cuda:
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        upper = padded[:, :, :32, 1:33]
        lower = padded[:, :, 4:, 3:35]
        views = torch.cat((x, x.flip((3,)), upper, upper.flip((3,)), lower, lower.flip((3,))))
        pred = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        a, b, c, d, e, f = pred.chunk(6)
        return (2 * (a + b) + c + d + e + f).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(images)))
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 48):
            part = torch.as_tensor(np.ascontiguousarray(images[i:i + 48]), device=self.device)
            result[i:i + len(part)] = self.classes[self._infer(part).cpu().numpy()]
        return result
