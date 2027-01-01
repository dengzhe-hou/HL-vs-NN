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
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.shortcut(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            _Block(48, 48, 1),
            _Block(48, 96, 2),
            _Block(96, 96, 1),
            _Block(96, 192, 2),
            _Block(192, 192, 1),
            _Block(192, 320, 2),
            _Block(320, 320, 1),
        )
        self.head = nn.Linear(320, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                        nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


class Classifier:
    def _augment(self, padded, indices):
        batch = indices.numel()
        shape = (batch, 1, 1)
        offsets = torch.randint(9, (2, batch, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(shape, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = padded[indices[:, None, None], rows, cols].to(self.dtype)
        x = (x - self.mean) * self.scale
        color_shape = (batch, 1, 1, 3)
        gain = torch.empty(color_shape, device=self.device,
                           dtype=self.dtype).uniform_(0.85, 1.15)
        shift = torch.empty_like(gain).uniform_(-0.15, 0.15)
        return x.mul_(gain).add_(shift)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.asarray(X_train), device=self.device)
        n = len(targets)
        self.axis = torch.arange(32, device=self.device)
        sample = images[::max(1, n // 4096)].float()
        std, mean = torch.std_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.mean = mean.to(self.dtype)
        self.scale = std.clamp_min(1).reciprocal().to(self.dtype)
        del sample
        border = torch.arange(-4, 36, device=self.device)
        border = torch.where(border > 31, 62 - border, border.abs())
        padded = images.index_select(1, border).index_select(2, border)
        del images

        net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last)
        weights = [p for p in net.parameters() if p.ndim > 1]
        biases = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.1, momentum=0.9, nesterov=True, foreach=True)
        batch = min(256, n)
        steps = math.ceil(n / batch)
        epoch_cap = 240
        budget = 4130.0
        elapsed = time.monotonic() - start
        ema = None
        finished = False
        net.train()
        for epoch in range(epoch_cap):
            order = torch.randperm(n, device=self.device)
            for step, idx in enumerate(order.split(batch)):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                    if elapsed >= budget:
                        finished = True
                        break
                position = epoch + step / steps
                progress = min(1.0, max(position / epoch_cap, elapsed / budget))
                warmup = min(1.0, (1 + position) / 5)
                lr = (0.18 * batch / 256) * warmup * (
                    0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(padded, idx)
                y = targets[idx]
                aug = rng.random()
                fraction = 0.0
                if aug < 0.42 and progress < 0.92:
                    side = int(32 * math.sqrt(rng.beta(1.0, 1.0)))
                    cy, cx = rng.integers(0, 32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom = min(32, cy + (side + 1) // 2)
                    right = min(32, cx + (side + 1) // 2)
                    region = x[:, top:bottom, left:right]
                    region.copy_(region.roll(1, 0))
                    fraction = (bottom - top) * (right - left) / 1024
                elif aug < 0.56 and progress < 0.92:
                    fraction = float(rng.beta(0.2, 0.2))
                    x.lerp_(x.roll(1, 0), fraction)
                else:
                    centers = torch.randint(32, (2, len(idx), 1, 1),
                                            device=self.device)
                    cut = ((self.axis[:, None] - centers[0]).abs() < 5) & (
                        (self.axis - centers[1]).abs() < 5)
                    x.masked_fill_(cut.unsqueeze(-1), 0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type,
                                    dtype=torch.bfloat16, enabled=cuda):
                    logits = net(x.permute(0, 3, 1, 2)).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if fraction:
                        other = F.cross_entropy(logits, y.roll(1),
                                                label_smoothing=0.04)
                        loss = loss.lerp(other, fraction)
                loss.backward()
                optimizer.step()

            if progress >= 0.65:
                state = [v for v in net.state_dict().values()
                         if v.is_floating_point()]
                if ema is None:
                    ema = [v.clone() for v in state]
                else:
                    torch._foreach_lerp_(ema, state, 0.2)
            if finished:
                break

        if ema is not None:
            torch._foreach_copy_(state, ema)
        self.net = net.eval().requires_grad_(False).to(dtype=self.dtype)
        self.graph = None
        if cuda:
            self._prepare_graph()
        return self

    def _classify_one(self, image):
        x = (image.to(self.dtype) - self.mean) * self.scale
        views = torch.stack((x, x.flip((1,))), dim=0).permute(0, 3, 1, 2)
        return self.net(views).float().sum(dim=0).argmax()

    @torch.inference_mode()
    def _prepare_graph(self):
        self.input_buffer = torch.zeros((32, 32, 3), dtype=torch.uint8,
                                        device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._classify_one(self.input_buffer)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output_buffer = self._classify_one(self.input_buffer)

    @torch.inference_mode()
    def predict(self, X):
        array = np.ascontiguousarray(X)
        if array.ndim == 3:
            array = array[None]
        images = torch.as_tensor(array, device=self.device)
        result = torch.empty(len(images), dtype=torch.long, device=self.device)
        for i, image in enumerate(images.unbind()):
            if self.graph is None:
                result[i].copy_(self._classify_one(image))
            else:
                self.input_buffer.copy_(image)
                self.graph.replay()
                result[i].copy_(self.output_buffer)
        return self.classes[result.cpu().numpy()]
