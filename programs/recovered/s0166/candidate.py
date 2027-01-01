import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, inputs, width, stride, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, width, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.skip = nn.Identity() if inputs == width and stride == 1 else nn.Sequential(
            nn.AvgPool2d(stride, stride),
            nn.Conv2d(inputs, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )
        self.gate = None
        if attention:
            hidden = max(16, width // 8)
            self.gate = nn.Sequential(
                nn.Linear(width, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, width),
            )

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            scale = self.gate(h.mean((2, 3))).sigmoid()
            h = h * (2 * scale[:, :, None, None])
        return F.silu(h + self.skip(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        blocks = []
        inputs = 48
        for stage, (width, depth) in enumerate(((48, 2), (112, 2), (224, 3), (384, 2))):
            for block in range(depth):
                stride = 2 if stage > 0 and block == 0 else 1
                blocks.append(_Residual(inputs, width, stride, stage >= 2))
                inputs = width
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, _Residual):
                nn.init.constant_(module.bn2.weight, 0.6)
                if module.gate is not None:
                    nn.init.zeros_(module.gate[-1].weight)
                    nn.init.zeros_(module.gate[-1].bias)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean((2, 3)))

    def fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.stem[0] = fuse(self.stem[0], self.stem[1])
        self.stem[1] = nn.Identity()
        for block in self.body:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn1 = nn.Identity()
            block.bn2 = nn.Identity()
            if isinstance(block.skip, nn.Sequential):
                block.skip[1] = fuse(block.skip[1], block.skip[2])
                block.skip[2] = nn.Identity()


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        self.mean = torch.tensor([0.5071, 0.4867, 0.4408], device=self.device)
        self.inv = torch.tensor([1 / 0.2675, 1 / 0.2565, 1 / 0.2761], device=self.device)
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.graph = None
        count = len(labels)
        batch = min(256 if gpu else 64, count)
        steps = (count + batch - 1) // batch
        decay = [p for p in self.net.parameters() if p.ndim > 1]
        plain = [p for p in self.net.parameters() if p.ndim == 1]
        peak_lr = 0.16 * batch / 256
        optimizer = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": plain}],
            lr=peak_lr, momentum=0.9, nesterov=True, fused=gpu,
        )
        axis = torch.arange(32, device=self.device)
        yy, xx = axis.view(1, 32, 1), axis.view(1, 1, 32)
        sample_shape = (batch, 1, 1)
        training_start = time.monotonic()
        duration = max(1.0, deadline - training_start)
        average = None
        state = [t for t in self.net.state_dict().values() if t.is_floating_point()]
        stop = False
        for epoch in range(240):
            order = torch.randperm(count, device=self.device)
            extra = steps * batch - count
            if extra:
                order = torch.cat((order, order[:extra]))
            for step, ids in enumerate(order.view(steps, batch)):
                if step % 12 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        stop = True
                        break
                position = epoch + step / steps
                progress = min(1.0, max(position / 240, (time.monotonic() - training_start) / duration))
                warm = min(1.0, max(position / 4, progress / 0.045))
                factor = (0.04 + 0.96 * warm) * (0.003 + 0.997 * (1 + math.cos(math.pi * progress)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = peak_lr * factor

                offsets = torch.randint(-4, 5, (2,) + sample_shape, device=self.device)
                flip = torch.rand(sample_shape, device=self.device) < 0.5
                rows = (yy + offsets[0]).abs()
                cols = (torch.where(flip, 31 - xx, xx) + offsets[1]).abs()
                rows = torch.minimum(rows, 62 - rows)
                cols = torch.minimum(cols, 62 - cols)
                x = images[ids[:, None, None], rows, cols].float().mul_(1 / 255)
                if rng.random() < 0.35:
                    gray = x.mean(dim=3, keepdim=True)
                    saturation = torch.rand((batch, 1, 1, 1), device=self.device) * 0.9 + 0.5
                    x = gray + (x - gray) * saturation
                x.sub_(self.mean).mul_(self.inv)
                color = torch.rand((2, batch, 1, 1, 3), device=self.device)
                x.mul_(color[0] * 0.36 + 0.82).add_(color[1] * 0.42 - 0.21)

                mode = rng.random()
                strength = min(1.0, (1 - progress) / 0.12)
                fraction = 0.0
                if mode < 0.48 * strength:
                    side = int(32 * math.sqrt(rng.random()))
                    cy, cx = rng.integers(0, 32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom, right = min(32, cy + (side + 1) // 2), min(32, cx + (side + 1) // 2)
                    patch = x[:, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    fraction = (bottom - top) * (right - left) / 1024
                elif mode < 0.61 * strength:
                    fraction = float(rng.beta(0.2, 0.2))
                    x.lerp_(x.roll(1, 0), fraction)
                else:
                    centers = torch.randint(32, (2,) + sample_shape, device=self.device)
                    mask = ((yy - centers[0]).abs() <= 6) & ((xx - centers[1]).abs() <= 6)
                    x.masked_fill_(mask.unsqueeze(-1), 0)

                y = labels[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, enabled=gpu, dtype=torch.bfloat16):
                    logits = self.net(x.permute(0, 3, 1, 2))
                logp = logits.float().log_softmax(dim=1)
                hard = logp.gather(1, y[:, None]).mean()
                if fraction:
                    hard = hard.lerp(logp.gather(1, y.roll(1)[:, None]).mean(), fraction)
                loss = -0.965 * hard - 0.035 * logp.mean()
                loss.backward()
                optimizer.step()
                if progress >= 0.68 and step % 16 == 0:
                    if average is None:
                        average = [t.clone() for t in state]
                    else:
                        torch._foreach_lerp_(average, state, 1 - math.exp(-16 / (3 * steps)))
            if stop:
                break

        if average is not None:
            torch._foreach_copy_(state, average)
        self.net.eval().requires_grad_(False)
        self.net.fuse()
        if gpu:
            self.net.half()
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(warm)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result = self._infer(self.single)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = ((images.float() * (1 / 255) - self.mean) * self.inv).permute(0, 3, 1, 2)
        if x.is_cuda:
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x, padded[:, :, :32, :32], padded[:, :, 4:, 4:]]
        stacked = torch.cat(views, 0)
        paired = torch.cat((stacked, stacked.flip((3,))), 0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(paired).float()
        orig, flipped = logits.chunk(2)
        center, first, second = (orig + flipped).chunk(3)
        return (2 * center + first + second).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(images)))
            self.graph.replay()
            return self.classes[self.result.cpu().numpy()]

        indices = torch.empty(len(images), dtype=torch.long, device=self.device)
        for offset in range(0, len(images), 48):
            data = torch.as_tensor(
                np.ascontiguousarray(images[offset:offset + 48]), device=self.device
            )
            for i in range(len(data)):
                image = data[i:i + 1]
                if self.graph is None:
                    result = self._infer(image)
                else:
                    self.single.copy_(image)
                    self.graph.replay()
                    result = self.result
                indices[offset + i:offset + i + 1].copy_(result)
        return self.classes[indices.cpu().numpy()]
