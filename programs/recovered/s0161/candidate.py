import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, inputs, width, stride, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, width, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.shortcut = nn.Identity() if stride == 1 and inputs == width else nn.Sequential(
            nn.AvgPool2d(stride, stride),
            nn.Conv2d(inputs, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )
        self.gate = None
        if attention:
            hidden = max(16, width // 16)
            self.gate = nn.Sequential(
                nn.Linear(width, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, width)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        residual = F.relu(self.bn1(self.conv1(x)), inplace=True)
        residual = self.bn2(self.conv2(residual))
        if self.gate is not None:
            scale = 2 * self.gate(residual.mean((2, 3))).sigmoid()
            residual = residual * scale[:, :, None, None]
        return F.relu(residual + self.shortcut(x), inplace=True)


class _ResNet(nn.Module):
    def __init__(self, classes, widths, attention):
        super().__init__()
        inputs = widths[0]
        layers = [
            nn.Conv2d(3, inputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(inputs),
            nn.ReLU(inplace=True),
        ]
        for stage, width in enumerate(widths):
            layers.append(_ResidualBlock(inputs, width, 2 if stage else 1, False))
            layers.append(_ResidualBlock(width, width, 1, attention and stage >= 2))
            inputs = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, _ResidualBlock):
                nn.init.constant_(module.bn2.weight, 0.5)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Classifier:
    def _train_member(self, images, targets, member, deadline, rng):
        widths = (48, 96, 192, 384) if member == 0 else (48, 128, 256, 384)
        model = _ResNet(len(self.classes), widths, member == 1).to(
            device=self.device, memory_format=torch.channels_last
        )
        batch = min(256 if self.gpu else 64, len(targets))
        steps = (len(targets) + batch - 1) // batch
        decayed = [p for p in model.parameters() if p.ndim > 1]
        plain = [p for p in model.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": decayed, "weight_decay": 0.0005}, {"params": plain}],
            lr=0.1, momentum=0.9, nesterov=True, fused=self.gpu,
        )
        axis = torch.arange(32, device=self.device)
        rows = axis.view(1, 32, 1)
        cols = axis.view(1, 1, 32)
        shape = (batch, 1, 1)
        begin = time.monotonic()
        duration = max(1.0, deadline - begin)
        average = None
        for epoch in range(220):
            order = torch.randperm(len(targets), device=self.device)
            if len(targets) % batch:
                order = torch.cat((order, order[:batch - len(targets) % batch]))
            for step, ids in enumerate(order.view(steps, batch)):
                if step % 12 == 0:
                    if self.gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        break
                position = epoch + step / steps
                progress = min(1.0, max(position / 220, (time.monotonic() - begin) / duration))
                warm = min(1.0, position / 3.0, progress / 0.035)
                rate = 0.002 + 0.998 * (1 + math.cos(math.pi * progress)) / 2
                lr = (0.1 * batch / 128) * rate * (0.08 + 0.92 * warm)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                offset = torch.randint(-4, 5, (2,) + shape, device=self.device)
                yy = (rows + offset[0]).abs()
                flip = torch.rand(shape, device=self.device) < 0.5
                xx = (torch.where(flip, 31 - cols, cols) + offset[1]).abs()
                x = images[ids[:, None, None], torch.minimum(yy, 62 - yy),
                           torch.minimum(xx, 62 - xx)].float()
                x.sub_(self.mean).mul_(self.scale)
                color = torch.rand((2, batch, 1, 1, 3), device=self.device)
                x.mul_(color[0] * 0.36 + 0.82).add_(color[1] * 0.48 - 0.24)
                labels = targets[ids]
                mode = rng.random()
                mixing = min(1.0, (1 - progress) / 0.14)
                weight = 1.0
                if mode < (0.45 + 0.07 * member) * mixing:
                    side = round(32 * math.sqrt(rng.random()))
                    cy, cx = rng.integers(32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom = min(32, cy + (side + 1) // 2)
                    right = min(32, cx + (side + 1) // 2)
                    patch = x[:, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    weight -= (bottom - top) * (right - left) / 1024
                elif mode < 0.62 * mixing:
                    weight = float(rng.beta(0.25, 0.25))
                    x.lerp_(x.roll(1, 0), 1 - weight)
                else:
                    centers = torch.randint(32, (2,) + shape, device=self.device)
                    mask = ((rows - centers[0]).abs() <= 6) & ((cols - centers[1]).abs() <= 6)
                    x.masked_fill_(mask.unsqueeze(-1), 0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                    scores = model(x.permute(0, 3, 1, 2))
                log_probs = F.log_softmax(scores.float(), dim=1)
                target_loss = log_probs.gather(1, labels[:, None]).mean()
                if weight < 1:
                    paired = log_probs.gather(1, labels.roll(1)[:, None]).mean()
                    target_loss = weight * target_loss + (1 - weight) * paired
                loss = -0.96 * target_loss - 0.04 * log_probs.mean()
                loss.backward()
                optimizer.step()
            else:
                if progress >= 0.78:
                    with torch.no_grad():
                        state = model.state_dict()
                        if average is None:
                            average = {k: v.clone() for k, v in state.items()
                                       if v.is_floating_point()}
                        else:
                            for key, value in average.items():
                                value.lerp_(state[key], 0.30)
                continue
            break
        if average is not None:
            model.load_state_dict(average, strict=False)
        model.eval().requires_grad_(False)
        return model.half() if self.gpu else model

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")
        self.models = []
        self.graph = None
        if self.gpu:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        self.mean = torch.tensor([0.5071, 0.4867, 0.4408], device=self.device) * 255
        self.scale = 1 / (torch.tensor([0.2675, 0.2565, 0.2761], device=self.device) * 255)
        first_deadline = start + (1960 if self.gpu else 4130)
        self.models.append(self._train_member(images, targets, 0, first_deadline, rng))
        if self.gpu:
            self.models.append(self._train_member(images, targets, 1, start + 4130, rng))
        del images, targets
        if self.gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result = self._infer(self.single)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = ((images.float() - self.mean) * self.scale).permute(0, 3, 1, 2)
        if self.gpu:
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        upper = padded[:, :, :32, :32]
        lower = padded[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), upper, lower.flip((3,))), dim=0)
        total = None
        for model in self.models:
            center, mirror, left, right = model(views).float().chunk(4, dim=0)
            scores = center + mirror + 0.35 * (left + right)
            total = scores if total is None else total + scores
        return total.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(images)))
            self.graph.replay()
            return self.classes[self.result.cpu().numpy()]

        output = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            chunk = torch.as_tensor(np.ascontiguousarray(images[start:start + 64]),
                                    device=self.device)
            indices = torch.empty(len(chunk), dtype=torch.long, device=self.device)
            for i in range(len(chunk)):
                image = chunk[i:i + 1]
                if self.graph is not None:
                    self.single.copy_(image)
                    self.graph.replay()
                    indices[i:i + 1].copy_(self.result)
                else:
                    indices[i:i + 1].copy_(self._infer(image))
            output[start:start + len(chunk)] = self.classes[indices.cpu().numpy()]
        return output
