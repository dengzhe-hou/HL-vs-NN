import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.project = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.4)

    def forward(self, x):
        x = F.gelu(self.norm(F.max_pool2d(self.project(x), 2)), approximate="tanh")
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Network(nn.Module):
    def __init__(self, widths, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=True)
        self.blocks = nn.Sequential(*[
            _Stage(cin, cout) for cin, cout in zip((24,) + widths[:-1], widths)
        ])
        self.head = nn.Linear(widths[-1], classes, bias=False)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1), mode="replicate")),
                   approximate="tanh")
        x = self.blocks(x)
        x = (x.mean((2, 3)) + torch.amax(x, dim=(2, 3))) * 0.5
        return self.head(x)


class Classifier:
    @staticmethod
    def _whiten(images, mean, inv_std):
        x = (images[:min(1024, len(images))].float() - mean) * inv_std
        patches = F.unfold(x.permute(0, 3, 1, 2), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        covariance = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.015).rsqrt()[:, None]
        return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

    def _augment(self, padded, indices, cut):
        device = indices.device
        n = len(indices)
        shape = (n, 1, 1)
        offset = torch.randint(9, (2, n, 1, 1), device=device)
        axis = self._axis
        flipped = torch.rand(shape, device=device) < 0.5
        rows = offset[0] + axis.view(1, 32, 1)
        cols = offset[1] + torch.where(flipped, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols].to(torch.float16)
        gain = torch.empty((n, 1, 1, 3), device=device, dtype=x.dtype).uniform_(0.86, 1.14)
        bias = torch.empty((n, 1, 1, 3), device=device, dtype=x.dtype).uniform_(-0.23, 0.23)
        x = ((x - self._mean16) * self._scale16) * gain + bias
        centers = torch.randint(32, (2, n, 1, 1), device=device)
        vertical = (axis.view(1, 32, 1) - centers[0]).abs() < cut
        horizontal = (axis - centers[1]).abs() < cut
        return x.masked_fill_((vertical & horizontal).unsqueeze(-1), 0).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4150.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
        self._graph = None
        self._models = []
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=device)
        targets = torch.as_tensor(encoded.reshape(-1), dtype=torch.long, device=device)
        sample = images[::max(1, len(images) // 4096)].float()
        variance, self._mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self._scale = variance.clamp_min(1).rsqrt()
        del sample
        self._mean16 = self._mean.half()
        self._scale16 = self._scale.half()
        self._axis = torch.arange(32, device=device)
        filters = self._whiten(images, self._mean, self._scale)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images
        widths_list = [(64, 160, 320), (64, 192, 320), (64, 160, 384)]
        batch = 256
        batches = math.ceil(len(targets) / batch)
        rng = np.random.default_rng(int(seed))
        for member, widths in enumerate(widths_list):
            member_start = time.monotonic()
            remaining = deadline - member_start
            if remaining < 60 and self._models:
                break
            budget = remaining / (len(widths_list) - member)
            stop_at = member_start + budget
            net = _Network(widths, len(self.classes)).to(device, memory_format=torch.channels_last)
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            average = _Network(widths, len(self.classes)).to(device, memory_format=torch.channels_last)
            average.load_state_dict(net.state_dict())
            average.requires_grad_(False)
            decay_params = [p for name, p in net.named_parameters()
                            if p.ndim > 1 and name != "stem.weight"]
            other_params = [p for p in net.parameters() if p.ndim == 1]
            groups = [dict(params=decay_params, weight_decay=0.00045),
                      dict(params=other_params), dict(params=[net.stem.weight])]
            optimizer = torch.optim.SGD(groups, lr=0.1, momentum=0.9, nesterov=True, fused=True)
            source = list(net.parameters())
            destination = list(average.parameters())
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            avg_buffers = [b for b in average.buffers() if b.is_floating_point()]
            peak_lr = (0.11, 0.105, 0.11)[member]
            epoch_limit = 170
            step = 0
            for epoch in range(epoch_limit):
                order = torch.randperm(len(targets), device=device)
                for indices in order.split(batch):
                    if step % 12 == 0:
                        torch.cuda.synchronize()
                        now = time.monotonic()
                        progress = max(step / (epoch_limit * batches),
                                       (now - member_start) / max(1.0, budget - 3.0))
                        if progress >= 1.0:
                            break
                        warmup = min(1.0, (step + 12) / (4 * batches),
                                     (progress + 0.003) / 0.045)
                        cosine = (1.0 + math.cos(math.pi * progress)) * 0.5
                        lr = peak_lr * (0.02 + 0.98 * cosine) * warmup
                        for group in optimizer.param_groups[:2]:
                            group["lr"] = lr
                        optimizer.param_groups[2]["lr"] = lr * 0.035
                    x = self._augment(padded, indices, (6, 7, 6)[member])
                    y = targets[indices]
                    mix = 1.0
                    if rng.random() < 0.30:
                        mix = float(rng.beta(0.35, 0.35))
                        mix = max(mix, 1.0 - mix)
                        x = torch.lerp(x, x.roll(1, 0), 1.0 - mix)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = net(x).float()
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if mix < 1.0:
                            loss = mix * loss + (1.0 - mix) * F.cross_entropy(
                                logits, y.roll(1), label_smoothing=0.035)
                    loss.backward()
                    optimizer.step()
                    if step % 5 == 0:
                        with torch.no_grad():
                            fraction = max(0.028, 5.0 / (step + 5))
                            torch._foreach_lerp_(destination, source, fraction)
                            torch._foreach_lerp_(avg_buffers, buffers, max(0.08, fraction))
                    step += 1
                if progress >= 1.0 or time.monotonic() >= stop_at:
                    break
            self._models.append(average.eval().half())
            del optimizer, net, source, destination, buffers, avg_buffers, groups
            del decay_params, other_params
        with torch.inference_mode():
            self._single = torch.zeros((1, 32, 32, 3), device=device, dtype=torch.uint8)
            for _ in range(3):
                self._forward(self._single)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._answer = self._forward(self._single)
            self._graph = graph
        return self

    def _forward(self, images):
        x = (images.half() - self._mean16) * self._scale16
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        scores = self._models[0](x).float()
        for net in self._models[1:]:
            scores.add_(net(x))
        direct, flipped = scores.chunk(2)
        return (direct + flipped).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        data = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(data) == 1:
            self._single.copy_(torch.from_numpy(np.ascontiguousarray(data)))
            self._graph.replay()
            return self.classes[self._answer.cpu().numpy()]
        answers = np.empty(len(data), dtype=self.classes.dtype)
        for start in range(0, len(data), 128):
            chunk = np.ascontiguousarray(data[start:start + 128])
            indices = self._forward(torch.as_tensor(chunk, device=self._single.device))
            answers[start:start + len(chunk)] = self.classes[indices.cpu().numpy()]
        return answers
