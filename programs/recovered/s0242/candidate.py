import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.2)

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.conv = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = self.bn(F.max_pool2d(self.conv(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _ClassifierNet(nn.Module):
    def __init__(self, widths, depths, classes, smooth_pool):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, width, depth)
            for inputs, width, depth in zip((24,) + widths[:-1], widths, depths)
        ])
        self.smooth_pool = smooth_pool
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        pooled = x.mean((2, 3))
        if self.smooth_pool:
            pooled = pooled + 0.5 * F.avg_pool2d(x, 2, stride=1).amax((2, 3))
        else:
            pooled = pooled + 0.5 * x.amax((2, 3))
        return self.head(pooled)


class Classifier:
    def _filters(self, data):
        sample = data[:1024, 4:36, 4:36].permute(0, 3, 1, 2)
        patches = F.unfold(sample.float(), 2, stride=2).transpose(1, 2).reshape(-1, 12)
        patches -= patches.mean(0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = vectors.T * (values.clamp_min(0) + 0.025).rsqrt()[:, None]
        return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

    def _crop(self, data, idx, warp):
        count = len(idx)
        device = data.device
        if warp:
            params = torch.rand(count, 5, device=device)
            angle = (params[:, 0] - 0.5) * 0.36
            scale = 0.8 * (0.88 + 0.24 * params[:, 1])
            horizontal = torch.where(params[:, 2] < 0.5, -scale, scale)
            cosine, sine = angle.cos(), angle.sin()
            theta = torch.stack((
                cosine * horizontal, -sine * scale, 0.35 * (params[:, 3] - 0.5),
                sine * horizontal, cosine * scale, 0.35 * (params[:, 4] - 0.5)
            ), 1).reshape(count, 2, 3)
            grid = F.affine_grid(theta, (count, 3, 32, 32), align_corners=False)
            x = F.grid_sample(data[idx].permute(0, 3, 1, 2).float(), grid,
                              padding_mode="reflection", align_corners=False)
            x = x.permute(0, 2, 3, 1).contiguous().half()
        else:
            offsets = torch.randint(9, (2, count, 1, 1), device=device)
            flip = torch.rand(count, 1, 1, device=device) < 0.5
            rows = offsets[0] + self.axis[:, None]
            cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
            x = data[idx[:, None, None], rows, cols]
        gain = torch.empty(count, 1, 1, 3, device=device, dtype=x.dtype).uniform_(0.82, 1.18)
        shift = torch.empty(count, 1, 1, 1, device=device, dtype=x.dtype).uniform_(-0.18, 0.18)
        return x.mul_(gain).add_(shift)

    def _augment(self, data, idx, rng, progress, second):
        x = self._crop(data, idx, rng.random() < (0.32 if second else 0.12))
        coin = rng.random()
        mixing = 1.0
        if coin < 0.32 and progress < 0.94:
            side = max(1, int(32 * math.sqrt(rng.beta(1.1, 1.1))))
            row, col = rng.integers(33 - side, size=2)
            patch = x[:, row:row + side, col:col + side]
            patch.copy_(patch.roll(1, 0))
            mixing = 1.0 - side * side / 1024.0
        elif coin < 0.42 and progress < 0.94:
            mixing = float(rng.beta(0.2, 0.2))
            x.lerp_(x.roll(1, 0), 1.0 - mixing)
        elif coin < 0.94:
            centers = torch.randint(32, (2, len(idx), 1, 1), device=data.device)
            radius = int(rng.integers(5, 9))
            mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius)
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2), mixing

    def _train(self, data, labels, filters, deadline, rng, second):
        widths = (64, 160, 320) if second else (64, 128, 256)
        depths = (1, 2, 1) if second else (1, 1, 1)

        def build():
            return _ClassifierNet(widths, depths, len(self.classes), second).to(
                device=data.device, memory_format=torch.channels_last)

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
            [{"params": weights, "weight_decay": 0.00045}, {"params": biases}],
            lr=0.14, momentum=0.9, nesterov=True, fused=True)

        def averaged_tensors(net):
            return list(net.parameters()) + [b for b in net.buffers() if b.is_floating_point()]

        source = averaged_tensors(model)
        destination = averaged_tensors(average)
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        steps = 0
        batch = 256
        max_epochs = 220
        steps_per_epoch = math.ceil(len(labels) / batch)
        done = False
        for _ in range(max_epochs):
            order = torch.randperm(len(labels), device=data.device)
            for idx in order.split(batch):
                if steps % 12 == 0:
                    torch.cuda.synchronize()
                    progress = max((time.monotonic() - start) / budget,
                                   steps / (steps_per_epoch * max_epochs))
                    if progress >= 1.0:
                        done = True
                        break
                    warm = 0.045
                    if progress < warm:
                        factor = 0.04 + 0.96 * progress / warm
                    else:
                        factor = 0.006 + 0.497 * (
                            1 + math.cos(math.pi * (progress - warm) / (1 - warm)))
                    for group in optimizer.param_groups:
                        group["lr"] = 0.14 * factor
                    decay = min(0.978, steps / (steps + 40.0))
                x, mix = self._augment(data, idx, rng, progress, second)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if mix != 1.0:
                        other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = mix * loss + (1.0 - mix) * other
                loss.backward()
                optimizer.step()
                if steps % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(destination, source, 1.0 - decay)
                steps += 1
            if done:
                break
        return average.eval().half()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(0.89)
        self.models = []
        self.graph = None
        self.cache = OrderedDict()
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(ids, device="cuda", dtype=torch.long)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device="cuda")
        sample = images[::8].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(1).reciprocal_()
        del sample
        normalized = images.float().sub_(self.mean).mul_(self.scale).half()
        del images
        data = F.pad(normalized.permute(0, 3, 1, 2), (4, 4, 4, 4),
                     mode="reflect").permute(0, 2, 3, 1).contiguous()
        del normalized
        self.axis = torch.arange(32, device="cuda")
        filters = self._filters(data)
        self.models.append(self._train(data, labels, filters, start + 1880, rng, False))
        self.models.append(self._train(data, labels, filters, start + 4140, rng, True))
        del data, labels
        with torch.inference_mode():
            self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device="cuda")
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
            torch.cuda.synchronize()
        return self

    def _classify(self, images):
        x = ((images.float() - self.mean) * self.scale).half().permute(0, 3, 1, 2)
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = (x, pad[:, :, :32, :32], pad[:, :, 4:36, 4:36],
                 pad[:, :, :32, 4:36], pad[:, :, 4:36, :32])
        views = torch.cat(crops, dim=0)
        views = torch.cat((views, views.flip((3,))), dim=0).contiguous(
            memory_format=torch.channels_last)
        scores = self.models[0](views).float() + self.models[1](views).float()
        scores = scores.reshape(2, 5, len(images), len(self.classes)).mean(0)
        return (scores[0] + scores[1:].mean(0)).argmax(1)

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
        for offset in range(0, len(images), 32):
            chunk = torch.as_tensor(images[offset:offset + 32], device="cuda")
            result[offset:offset + len(chunk)] = self.classes[self._classify(chunk).cpu().numpy()]
        return result
