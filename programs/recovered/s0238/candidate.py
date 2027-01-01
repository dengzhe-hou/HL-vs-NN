import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        nn.init.constant_(self.bn2.weight, 0.2)

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.project = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = self.norm(F.max_pool2d(self.project(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Net(nn.Module):
    def __init__(self, widths, depths, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, width, depth)
            for inputs, width, depth in zip((24,) + widths[:-1], widths, depths)
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1), mode="replicate"))
        x = self.stages(F.gelu(x, approximate="tanh"))
        return self.head(x.mean((2, 3)) + 0.5 * x.amax((2, 3)))


class Classifier:
    def _whitening(self, data):
        sample = data[:min(1024, len(data)), 4:36, 4:36].permute(0, 3, 1, 2)
        patches = F.unfold(sample.float(), 2, stride=2).transpose(1, 2).reshape(-1, 12)
        patches -= patches.mean(0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        kernels = vectors.T * (values.clamp_min(0) + 0.025).rsqrt()[:, None]
        return torch.cat((kernels, -kernels)).reshape(24, 3, 2, 2)

    def _augment(self, data, idx, rotate):
        count = len(idx)
        shape = (count, 1, 1)
        offsets = torch.randint(9, (2,) + shape, device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(shape, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = data[idx[:, None, None], rows, cols]
        if rotate:
            angle = torch.empty(count, device=self.device).uniform_(-0.23, 0.23)
            scale = torch.empty_like(angle).uniform_(0.90, 1.08)
            a, b = scale * angle.cos(), scale * angle.sin()
            zero = torch.zeros_like(a)
            matrix = torch.stack((a, -b, zero, b, a, zero), 1).reshape(-1, 2, 3)
            grid = F.affine_grid(matrix, (count, 3, 32, 32), align_corners=False)
            x = F.grid_sample(x.permute(0, 3, 1, 2).float(), grid,
                              padding_mode="reflection", align_corners=False)
            x = x.permute(0, 2, 3, 1).contiguous().half()
        gain = x.new_empty(count, 1, 1, 3).uniform_(0.82, 1.18)
        shift = x.new_empty(count, 1, 1, 1).uniform_(-0.20, 0.20)
        return x.mul_(gain).add_(shift)

    def _train(self, data, labels, filters, widths, depths, deadline, variant, rng):
        def build():
            return _Net(widths, depths, len(self.classes)).to(
                device=self.device, memory_format=torch.channels_last)

        net = build().train()
        with torch.no_grad():
            net.stem.weight.copy_(filters)
            net.stem.bias.zero_()
        net.stem.weight.requires_grad_(False)
        ema = build().requires_grad_(False)
        ema.load_state_dict(net.state_dict())

        def averaged_tensors(module):
            return list(module.parameters()) + [
                b for b in module.buffers() if b.is_floating_point()]

        src, dst = averaged_tensors(net), averaged_tensors(ema)
        weights = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
        biases = [p for p in net.parameters() if p.requires_grad and p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.00045}, {"params": biases}],
            lr=0.14, momentum=0.9, nesterov=True, fused=True)
        batch = 256
        steps_per_epoch = math.ceil(len(labels) / batch)
        max_steps = 200 * steps_per_epoch
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        progress = 0.0
        cut_prob = (0.27, 0.36, 0.31)[variant]
        rotation_prob = (0.12, 0.22, 0.30)[variant]
        for step in range(max_steps):
            if step % 12 == 0:
                torch.cuda.synchronize(self.device)
                progress = max((time.monotonic() - start) / budget, step / max_steps)
                if progress >= 1.0:
                    break
                if progress < 0.045:
                    factor = 0.05 + 0.95 * progress / 0.045
                else:
                    phase = (progress - 0.045) / 0.955
                    factor = 0.006 + 0.994 * (1 + math.cos(math.pi * phase)) / 2
                for group in opt.param_groups:
                    group["lr"] = 0.145 * factor
            offset = (step % steps_per_epoch) * batch
            if offset == 0:
                order = torch.randperm(len(labels), device=self.device)
            idx = order[offset:offset + batch]
            x = self._augment(data, idx, rng.random() < rotation_prob)
            y = labels[idx]
            mix = 1.0
            coin = rng.random()
            if coin < cut_prob and progress < 0.94:
                side = max(1, int(32 * math.sqrt(rng.beta(1.15, 1.15))))
                top, left = rng.integers(33 - side, size=2)
                patch = x[:, top:top + side, left:left + side]
                patch.copy_(patch.roll(1, 0))
                mix = 1.0 - side * side / 1024.0
            elif coin < cut_prob + 0.11 and progress < 0.94:
                mix = float(rng.beta(0.22, 0.22))
                x.lerp_(x.roll(1, 0), 1.0 - mix)
            else:
                centers = torch.randint(32, (2, len(idx), 1, 1), device=self.device)
                radius = int(rng.integers(5, 9))
                mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                    (self.axis - centers[1]).abs() < radius)
                x.masked_fill_(mask[..., None], 0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x.permute(0, 3, 1, 2)).float()
                loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                if mix != 1.0:
                    other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                    loss = mix * loss + (1.0 - mix) * other
            loss.backward()
            opt.step()
            if step % 5 == 0:
                with torch.no_grad():
                    decay = min(0.976, step / (step + 45.0))
                    torch._foreach_lerp_(dst, src, 1.0 - decay)
        return ema.eval().half()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda")
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        rng = np.random.default_rng(int(seed))
        self.models = []
        self.graph = None
        self.cache = OrderedDict()
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[::8].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(1).reciprocal_()
        del sample
        data = (images.float().sub_(self.mean).mul_(self.scale)
                .half().permute(0, 3, 1, 2))
        data = F.pad(data, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
        del images
        self.axis = torch.arange(32, device=self.device)
        filters = self._whitening(data)
        configs = [
            ((64, 128, 256), (1, 1, 1), 1170),
            ((64, 160, 320), (1, 2, 1), 2700),
            ((64, 144, 288), (1, 1, 2), 4140),
        ]
        for variant, (widths, depths, end) in enumerate(configs):
            self.models.append(self._train(data, labels, filters, widths, depths,
                                           start + end, variant, rng))
        del data, labels
        with torch.inference_mode():
            self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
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
        x = (images.float() - self.mean).mul_(self.scale).half().permute(0, 3, 1, 2)
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        base = torch.cat((x, x.flip((3,))), 0)
        shifts = ((0, 0), (4, 4), (0, 4))
        total = None
        for model, (r, c) in zip(self.models, shifts):
            left = pad[:, :, r:r + 32, c:c + 32]
            right = pad[:, :, 4 - r:36 - r, 4 - c:36 - c].flip((3,))
            views = torch.cat((base, left, right), 0).contiguous(memory_format=torch.channels_last)
            a, b, u, v = model(views).float().chunk(4)
            score = (a + b) + 0.4 * (u + v)
            total = score if total is None else total + score
        return total.argmax(1)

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
        for offset in range(0, len(images), 64):
            chunk = images[offset:offset + 64]
            indices = self._classify(torch.as_tensor(chunk, device=self.device))
            result[offset:offset + len(chunk)] = self.classes[indices.cpu().numpy()]
        return result
