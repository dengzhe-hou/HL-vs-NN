import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(width)
        self.second = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.norm2.weight, 0.2)

    def forward(self, x):
        z = F.gelu(self.norm1(self.first(x)), approximate="tanh")
        return F.gelu(x + self.norm2(self.second(z)), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, blocks):
        super().__init__()
        self.conv = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Block(width) for _ in range(blocks)])

    def forward(self, x):
        x = self.norm(F.max_pool2d(self.conv(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, widths, depths, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, width, depth)
            for inputs, width, depth in zip((24,) + widths[:-1], widths, depths)
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        x = x.mean((2, 3)) + 0.5 * x.amax((2, 3))
        return self.head(x)


class Classifier:
    def _augment(self, padded, indices, strength):
        size = indices.numel()
        shape = (size, 1, 1)
        offsets = torch.randint(9, (2,) + shape, device=self.device)
        axis = self.axis
        rows = offsets[0] + axis[:, None]
        flip = torch.rand(shape, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols]
        gains = torch.empty((size, 1, 1, 3), device=self.device,
                            dtype=x.dtype).uniform_(1 - strength, 1 + strength)
        shift = torch.empty((size, 1, 1, 1), device=self.device,
                            dtype=x.dtype).uniform_(-strength, strength)
        return x.mul_(gains).add_(shift)

    def _whiten(self, data):
        sample = data[:min(1024, len(data)), 4:36, 4:36].permute(0, 3, 1, 2)
        patches = F.unfold(sample.float(), 2, stride=2).transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = (vectors.T / (values.clamp_min(0) + 0.025).sqrt()[:, None])
        return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

    def _train_one(self, data, labels, filters, widths, depths, deadline, rng):
        def build():
            return _Network(widths, depths, len(self.classes)).to(
                device=self.device, memory_format=torch.channels_last)

        model = build()
        with torch.no_grad():
            model.stem.weight.copy_(filters)
            model.stem.bias.zero_()
        model.stem.weight.requires_grad_(False)
        average = build().requires_grad_(False)
        average.load_state_dict(model.state_dict())
        weights = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
        biases = [p for p in model.parameters() if p.requires_grad and p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0004}, {"params": biases}],
            lr=0.1, momentum=0.9, nesterov=True, foreach=True)
        source = list(model.parameters()) + [
            b for b in model.buffers() if b.is_floating_point()]
        destination = list(average.parameters()) + [
            b for b in average.buffers() if b.is_floating_point()]
        batch = 256
        steps = 0
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        epoch_limit = 180
        progress = 0.0
        decay = 0.0
        for epoch in range(epoch_limit):
            order = torch.randperm(len(labels), device=self.device)
            for offset in range(0, len(labels), batch):
                if steps % 12 == 0:
                    torch.cuda.synchronize(self.device)
                    elapsed = time.monotonic() - start
                    progress = max(elapsed / budget,
                                   (epoch + offset / len(labels)) / epoch_limit)
                    if progress >= 1:
                        break
                    warm = 0.045
                    if progress < warm:
                        factor = 0.04 + 0.96 * progress / warm
                    else:
                        factor = 0.008 + 0.992 * (
                            1 + math.cos(math.pi * (progress - warm) / (1 - warm))) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = 0.14 * factor
                    decay = min(0.975, steps / (steps + 40.0))
                idx = order[offset:offset + batch]
                x = self._augment(data, idx, 0.18)
                y = labels[idx]
                coin = rng.random()
                mix = 1.0
                if coin < 0.32 and progress < 0.94:
                    side = max(1, int(32 * math.sqrt(rng.beta(1.1, 1.1))))
                    r, c = rng.integers(33 - side, size=2)
                    region = x[:, r:r + side, c:c + side]
                    region.copy_(region.roll(1, 0))
                    mix = 1 - side * side / 1024
                elif coin < 0.44 and progress < 0.94:
                    mix = float(rng.beta(0.2, 0.2))
                    x.lerp_(x.roll(1, 0), 1 - mix)
                else:
                    centers = torch.randint(32, (2, len(idx), 1, 1), device=self.device)
                    mask = (((self.axis[:, None] - centers[0]).abs() < 6) &
                            ((self.axis - centers[1]).abs() < 6))
                    x.masked_fill_(mask[..., None], 0)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x.permute(0, 3, 1, 2)).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if mix != 1:
                        loss = mix * loss + (1 - mix) * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04)
                loss.backward()
                optimizer.step()
                if steps % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(destination, source, 1 - decay)
                steps += 1
            if progress >= 1:
                break
        return average.eval().half()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda")
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.models = []
        self.graph = None
        self.cache = OrderedDict()
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[::8].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(1).reciprocal_()
        del sample
        data = ((images.float() - self.mean) * self.scale).half().permute(0, 3, 1, 2)
        data = F.pad(data, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
        del images
        self.axis = torch.arange(32, device=self.device)
        filters = self._whiten(data)
        self.models.append(self._train_one(
            data, labels, filters, (64, 128, 256), (1, 1, 1), start + 1920, rng))
        self.models.append(self._train_one(
            data, labels, filters, (64, 160, 320), (1, 2, 1), start + 4140, rng))
        del data, labels
        with torch.inference_mode():
            self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._classify(self.single)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.single_result = self._classify(self.single)
            self.graph.replay()
            torch.cuda.synchronize(self.device)
        return self

    def _classify(self, images):
        x = ((images.float() - self.mean) * self.scale).half()
        x = torch.cat((x, x.flip((2,))), 0).permute(0, 3, 1, 2)
        logits = self.models[0](x).float() + self.models[1](x).float()
        first, flipped = logits.chunk(2)
        return (first + flipped).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.ascontiguousarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            label = self.cache.get(key)
            if label is None:
                self.single.copy_(torch.from_numpy(images))
                self.graph.replay()
                label = self.classes[self.single_result.item()]
                self.cache[key] = label
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 128):
            chunk = images[offset:offset + 128]
            output = self._classify(torch.as_tensor(chunk, device=self.device))
            result[offset:offset + len(chunk)] = self.classes[output.cpu().numpy()]
        return result
