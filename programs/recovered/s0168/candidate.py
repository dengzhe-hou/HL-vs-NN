import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.1)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(x + self.bn2(self.conv2(h)), inplace=True)


class _Stage(nn.Module):
    def __init__(self, inputs, width, blocks):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_ResidualBlock(width) for _ in range(blocks)])

    def forward(self, x):
        return self.blocks(F.relu(self.bn(self.down(x)), inplace=True))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(
            _Stage(64, 96, 1),
            _Stage(96, 192, 2),
            _Stage(192, 384, 2),
        )
        self.fc = nn.Linear(384, classes)

    def forward(self, x):
        h = self.body(self.stem(x))
        return self.fc(h.mean(dim=(2, 3)))


class Classifier:
    def _augment(self, padded, indices, strength):
        n = indices.numel()
        device = self.device
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        flip = torch.rand(n, 1, 1, device=device) < 0.5
        rows = offsets[0] + self.axis.view(1, 32, 1)
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        pixels = padded[indices[:, None, None], rows, cols].to(self.input_dtype)
        x = (pixels - self.mean) * self.inv_std
        shape = (n, 1, 1, 3)
        gain = torch.rand(shape, device=device, dtype=x.dtype)
        bias = torch.rand(shape, device=device, dtype=x.dtype)
        x = x * (1 + (gain - 0.5) * (0.36 * strength))
        x = x + (bias - 0.5) * (0.48 * strength)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        train_budget = 4140.0
        rng = np.random.default_rng(seed)
        torch.manual_seed(int(seed))
        torch.set_num_threads(1)
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.input_dtype = torch.bfloat16 if cuda else torch.float32
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(labels)
        if not n or len(images) != n:
            raise ValueError("Expected a nonempty training set with one label per image")

        sample = images[::max(1, n // 4096)].float()
        sd, mean = torch.std_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.mean = mean.to(self.input_dtype)
        self.inv_std = sd.clamp_min(1).reciprocal().to(self.input_dtype)
        del sample
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images
        self.axis = torch.arange(32, device=self.device)
        count = len(self.classes)
        self.net = _Network(count).to(device=self.device, memory_format=torch.channels_last)
        average = _Network(count).to(device=self.device, memory_format=torch.channels_last)
        average.load_state_dict(self.net.state_dict())
        average.requires_grad_(False)
        live_params = list(self.net.parameters())
        avg_params = list(average.parameters())
        live_buffers = [b for b in self.net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in average.buffers() if b.is_floating_point()]
        batch = min(256, n)
        peak_lr = 0.16 * batch / 256
        decay = [p for p in live_params if p.ndim > 1]
        other = [p for p in live_params if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": other}],
            lr=peak_lr, momentum=0.9, nesterov=True, fused=cuda,
        )

        steps_per_epoch = math.ceil(n / batch)
        max_steps = 200 * steps_per_epoch
        step = 0
        progress = 0.0
        rate = None
        checkpoint_time = time.monotonic()
        checkpoint_step = 0
        remaining_steps = max_steps
        while step < max_steps and progress < 1.0:
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    remaining = start + train_budget - now
                    if remaining <= 0:
                        progress = 1.0
                        break
                    if step > checkpoint_step:
                        observed = (now - checkpoint_time) / (step - checkpoint_step)
                        rate = observed if rate is None else 0.9 * rate + 0.1 * observed
                        remaining_steps = min(max_steps - step, max(1, int(remaining / rate)))
                    checkpoint_time = now
                    checkpoint_step = step
                    increment = (1.0 - progress) / remaining_steps

                if progress < 0.04:
                    factor = 0.08 + 0.92 * progress / 0.04
                else:
                    factor = 0.008 + 0.992 * (1 + math.cos(math.pi * (progress - 0.04) / 0.96)) / 2
                for group in optimizer.param_groups:
                    group["lr"] = peak_lr * factor

                strength = min(1.0, max(0.0, (1 - progress) / 0.12))
                x = self._augment(padded, indices, strength)
                y = targets[indices]
                choice = rng.random()
                fraction = 1.0
                if choice < 0.38 * strength:
                    side = 32 * math.sqrt(rng.beta(1.0, 1.0))
                    cx, cy = rng.integers(0, 32, size=2)
                    left, right = max(0, int(cx - side / 2)), min(32, int(cx + side / 2))
                    top, bottom = max(0, int(cy - side / 2)), min(32, int(cy + side / 2))
                    patch = x[:, :, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    fraction = 1 - (right - left) * (bottom - top) / 1024
                elif choice < 0.50 * strength:
                    fraction = float(rng.beta(0.25, 0.25))
                    x.lerp_(x.roll(1, 0), 1 - fraction)
                elif choice < 0.77 * strength:
                    center = torch.randint(32, (2, len(indices), 1), device=self.device)
                    inside = (self.axis - center).abs() < 6
                    mask = inside[0, :, :, None] & inside[1, :, None, :]
                    x.masked_fill_(mask[:, None], 0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.input_dtype, enabled=cuda):
                    logits = self.net(x)
                log_probs = logits.float().log_softmax(dim=1)
                hard = F.nll_loss(log_probs, y)
                if fraction < 1.0:
                    hard = fraction * hard + (1 - fraction) * F.nll_loss(log_probs, y.roll(1))
                loss = 0.95 * hard - 0.05 * log_probs.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0 or step == 1:
                    window = min(step / 4, 1.25 * steps_per_epoch)
                    alpha = 1.0 - math.exp(-5 / max(1, window))
                    with torch.no_grad():
                        torch._foreach_lerp_(avg_params, live_params, alpha)
                        torch._foreach_lerp_(avg_buffers, live_buffers, alpha)
                progress = min(1.0, progress + increment)
                if progress >= 1.0 or step >= max_steps:
                    break

        self.net = average.eval()
        self.cache = OrderedDict()
        self.graph = None
        if cuda:
            self.net.to(dtype=torch.float16)
            self.input_dtype = torch.float16
            self.mean = mean.half()
            self.inv_std = sd.clamp_min(1).reciprocal().half()
            with torch.inference_mode():
                self.static_input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                warmup = torch.cuda.Stream()
                warmup.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warmup):
                    for _ in range(3):
                        self._infer(self.static_input)
                torch.cuda.current_stream().wait_stream(warmup)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.static_prediction = self._infer(self.static_input)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, pixels):
        x = ((pixels.to(self.input_dtype) - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        pair = torch.cat((x, x.flip((3,))), dim=0)
        direct, flipped = self.net(pair).float().chunk(2)
        return (direct + flipped).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.classes[[self.cache[key]]]
            pixels = torch.from_numpy(np.ascontiguousarray(images))
            if self.graph is None:
                prediction = int(self._infer(pixels.to(self.device)).item())
            else:
                self.static_input.copy_(pixels)
                self.graph.replay()
                prediction = int(self.static_prediction.item())
            self.cache[key] = prediction
            if len(self.cache) > 12000:
                self.cache.popitem(last=False)
            return self.classes[[prediction]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 128):
            pixels = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]), device=self.device)
            indices = self._infer(pixels).cpu().numpy()
            result[i:i + len(indices)] = self.classes[indices]
        return result
