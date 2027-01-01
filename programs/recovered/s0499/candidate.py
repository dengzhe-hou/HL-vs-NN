import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        if stride == 1 and inputs == outputs:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = [
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        ]
        inputs = 64
        for stage, width in enumerate((64, 128, 256, 384)):
            layers.append(_Block(inputs, width, 1 if stage == 0 else 2))
            layers.append(_Block(width, width, 1))
            inputs = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, _Block):
                nn.init.constant_(module.bn2.weight, 0.5)

    def forward(self, x):
        return self.head(self.body(x).mean(dim=(2, 3)))


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        n = len(targets)
        batch = min(256 if gpu else 64, n)
        steps = (n + batch - 1) // batch
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.graph = None
        self.mean = torch.tensor([0.5071, 0.4867, 0.4408], device=self.device)
        self.inv_std = torch.tensor([1 / 0.2675, 1 / 0.2565, 1 / 0.2761],
                                    device=self.device)
        axis = torch.arange(32, device=self.device)
        yy = axis.view(1, 32, 1)
        xx = axis.view(1, 1, 32)
        decay, plain = [], []
        for param in self.net.parameters():
            (decay if param.ndim > 1 else plain).append(param)
        opt = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": plain}],
            lr=0.1, momentum=0.9, nesterov=True, fused=gpu,
        )
        peak_lr = 0.1 * batch / 128
        epoch_seconds = None
        horizon = 240
        average = None
        epoch = 0
        while epoch < horizon:
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)
            if n % batch:
                order = torch.cat((order, order[:batch - n % batch]))
            complete = True
            for step, ids in enumerate(order.view(steps, batch)):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        complete = False
                        break
                position = epoch + step / steps
                warmup = min(5.0, horizon * 0.06)
                if position < warmup:
                    factor = 0.08 + 0.92 * position / warmup
                else:
                    progress = (position - warmup) / max(1.0, horizon - warmup)
                    factor = 0.002 + 0.998 * (1 + math.cos(math.pi * progress)) / 2
                for group in opt.param_groups:
                    group["lr"] = peak_lr * factor

                shape = (batch, 1, 1)
                offsets = torch.randint(-4, 5, (2,) + shape, device=self.device)
                rows = (yy + offsets[0]).abs()
                rows = torch.minimum(rows, 62 - rows)
                flip = torch.rand(shape, device=self.device) < 0.5
                cols = (torch.where(flip, 31 - xx, xx) + offsets[1]).abs()
                cols = torch.minimum(cols, 62 - cols)
                x = images[ids[:, None, None], rows, cols].float().mul_(1 / 255)
                x.sub_(self.mean).mul_(self.inv_std)
                color = torch.rand((2, batch, 1, 1, 3), device=self.device)
                x.mul_(color[0] * 0.32 + 0.84).add_(color[1] * 0.44 - 0.22)
                y = targets[ids]
                mode = rng.random()
                strength = min(1.0, (horizon - position) / max(1, 0.15 * horizon))
                if mode < 0.45 * strength:
                    side = int(32 * math.sqrt(rng.beta(1.0, 1.0)))
                    cy, cx = rng.integers(0, 32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom = min(32, cy + (side + 1) // 2)
                    right = min(32, cx + (side + 1) // 2)
                    patch = x[:, top:bottom, left:right]
                    patch.copy_(patch.roll(1, dims=0))
                    weight = 1 - (bottom - top) * (right - left) / 1024
                elif mode < 0.58 * strength:
                    weight = float(rng.beta(0.2, 0.2))
                    x.lerp_(x.roll(1, dims=0), 1 - weight)
                else:
                    centers = torch.randint(32, (2,) + shape, device=self.device)
                    mask = ((yy - centers[0]).abs() < 6) & ((xx - centers[1]).abs() < 6)
                    x.masked_fill_(mask.unsqueeze(-1), 0)
                    weight = 1.0
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x.permute(0, 3, 1, 2))
                logits = logits.float()
                loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                if weight < 1:
                    loss = weight * loss + (1 - weight) * F.cross_entropy(
                        logits, y.roll(1), label_smoothing=0.04
                    )
                loss.backward()
                opt.step()
            if gpu:
                torch.cuda.synchronize()
            if not complete:
                break
            epoch += 1
            elapsed = time.monotonic() - epoch_start
            epoch_seconds = (elapsed if epoch_seconds is None else
                             0.75 * epoch_seconds + 0.25 * elapsed)
            if epoch <= 5 or epoch % 5 == 0:
                remaining = max(0, deadline - time.monotonic())
                horizon = min(240, epoch + int(remaining / (epoch_seconds * 1.012)))
            if epoch >= 0.78 * horizon:
                with torch.no_grad():
                    state = self.net.state_dict()
                    if average is None:
                        average = {k: v.clone() for k, v in state.items()
                                   if v.is_floating_point()}
                    else:
                        for k, v in average.items():
                            v.lerp_(state[k], 0.25)
        if average is not None:
            self.net.load_state_dict(average, strict=False)
        self.net.eval()
        self.net.requires_grad_(False)
        if gpu:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            self.net.half()
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self.device)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(warm)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._infer(self.single)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = (images.float() * (1 / 255) - self.mean) * self.inv_std
        if x.is_cuda:
            x = x.half()
        pair = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(pair).float().chunk(2)
        return (a + b).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X).reshape(-1, 32, 32, 3)
        out = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            image = torch.from_numpy(np.ascontiguousarray(X[i:i + 1]))
            if self.graph is not None:
                self.single.copy_(image)
                self.graph.replay()
                result = self.single_result
            else:
                result = self._infer(image.to(self.device))
            out[i] = self.classes[result.item()]
        return out
