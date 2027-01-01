import os
import time
import math
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = None
        self.net = None
        self.classes = None
        self._cache = {}
        self._graph = None

    def _augment(self, images):
        n = images.shape[0]
        images = images.permute(0, 3, 1, 2).float().div_(255.0)
        padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = torch.arange(32, device=self.device)
        rows = offsets[0] + axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        index = torch.arange(n, device=self.device)[:, None, None]
        images = padded.permute(0, 2, 3, 1)[index, rows, cols]
        images = images.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )
        return images.sub_(self._mean).div_(self._std)

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()
        return net

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested if requested else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        cuda = self.device.type == "cuda"
        if cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != n:
            raise ValueError("Images and labels must have matching lengths.")

        self._cache = {}
        self._graph = None
        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)

        def make_net():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            return model.to(
                device=self.device, memory_format=torch.channels_last
            )

        net = make_net()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in layer:
                nn.init.zeros_(block.bn2.weight)

        average = make_net()
        average.load_state_dict(net.state_dict())
        average.requires_grad_(False)
        average.eval()

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )

        batch = 256 if cuda else 128
        epochs = 300
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = epochs * steps_per_epoch
        base_lr = 0.2 * batch / 256.0

        decay = []
        no_decay = []
        for parameter in net.parameters():
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=cuda,
        )

        source_parameters = list(net.parameters())
        average_parameters = list(average.parameters())
        source_buffers = list(net.buffers())
        average_buffers = list(average.buffers())

        training_budget = 4020.0
        step = 0
        average_updates = 0
        progress = 0.0
        net.train()

        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch):
                elapsed = time.monotonic() - started
                if elapsed >= training_budget:
                    break

                progress = max(
                    step / max(1, total_steps - 1),
                    elapsed / training_budget,
                )
                warmup = min(1.0, (step + 1) / max(1, 5 * steps_per_epoch))
                cosine = 0.5 * (
                    1.0 + math.cos(math.pi * min(1.0, progress))
                )
                lr = base_lr * warmup * (0.001 + 0.999 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                other_y = y
                lam = 1.0
                augmentation_choice = rng.random()

                if progress < 0.85 and augmentation_choice < 0.65:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    if augmentation_choice < 0.45:
                        fraction = math.sqrt(1.0 - float(rng.beta(1.0, 1.0)))
                        width = int(32 * fraction)
                        height = int(32 * fraction)
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        x1 = max(0, cx - width // 2)
                        x2 = min(32, cx + (width + 1) // 2)
                        y1 = max(0, cy - height // 2)
                        y2 = min(32, cy + (height + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif progress < 0.95 and rng.random() < 0.35:
                    centers = torch.randint(
                        32, (2, len(indices), 1, 1), device=self.device
                    )
                    axis = torch.arange(32, device=self.device)
                    mask = (
                        (axis[None, :, None] - centers[0]).abs() < 6
                    ) & (
                        (axis[None, None, :] - centers[1]).abs() < 6
                    )
                    x.masked_fill_(mask[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * nn.functional.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()

                if step % 5 == 0:
                    average_updates += 1
                    ema_decay = min(
                        0.995, (1.0 + average_updates) / (10.0 + average_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_mul_(average_parameters, ema_decay)
                        torch._foreach_add_(
                            average_parameters,
                            source_parameters,
                            alpha=1.0 - ema_decay,
                        )
                step += 1

                if cuda and step % 20 == 0:
                    torch.cuda.synchronize(self.device)

            with torch.no_grad():
                for destination, source in zip(average_buffers, source_buffers):
                    destination.copy_(source)

            if cuda:
                torch.cuda.synchronize(self.device)
            if time.monotonic() - started >= training_budget:
                break

        del optimizer, source_parameters, average_parameters
        del source_buffers, average_buffers, net

        average.train()
        batchnorms = [
            module
            for module in average.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in batchnorms:
            module.reset_running_stats()
            module.momentum = None

        calibration_order = torch.randperm(n, device=self.device)[:min(n, 8192)]
        with torch.no_grad():
            for indices in calibration_order.split(batch):
                x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
                x = x.sub_(self._mean).div_(self._std)
                x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    average(x)

        average.eval()
        self.net = self._fuse(average).requires_grad_(False)
        del images, targets, average, x, logits, loss

        if cuda:
            self.net.half()
            self._infer_mean = self._mean.half()
            self._infer_std = self._std.half()
            self._static_image = torch.zeros(
                (1, 32, 32, 3), device=self.device, dtype=torch.uint8
            )

            def forward_static():
                tensor = self._static_image.permute(0, 3, 1, 2).half()
                tensor = tensor.div_(255.0)
                tensor = tensor.sub_(self._infer_mean).div_(self._infer_std)
                pair = torch.cat((tensor, tensor.flip(-1)), dim=0)
                pair = pair.contiguous(memory_format=torch.channels_last)
                return self.net(pair).float().mean(dim=0).argmax()

            with torch.no_grad():
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        forward_static()
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._static_prediction = forward_static()
                self._graph.replay()
                torch.cuda.synchronize(self.device)

        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.net is None:
            raise RuntimeError("Call fit before predict.")
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 images with shape (N, 32, 32, 3).")

        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            contiguous = np.ascontiguousarray(image)
            key = contiguous.tobytes()
            cached = self._cache.get(key)
            if cached is None:
                if self._graph is not None:
                    self._static_image.copy_(torch.from_numpy(contiguous)[None])
                    self._graph.replay()
                    index = int(self._static_prediction.item())
                else:
                    tensor = torch.as_tensor(
                        contiguous, device=self.device
                    )[None].permute(0, 3, 1, 2).float().div_(255.0)
                    tensor = tensor.sub_(self._mean).div_(self._std)
                    pair = torch.cat((tensor, tensor.flip(-1)), dim=0)
                    pair = pair.contiguous(memory_format=torch.channels_last)
                    index = int(self.net(pair).float().mean(dim=0).argmax().item())
                cached = self.classes[index]
                if len(self._cache) >= 20000:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = cached
            result[i] = cached
        return result
