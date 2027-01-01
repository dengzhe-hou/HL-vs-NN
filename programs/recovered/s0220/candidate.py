import time
import math
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.net = None
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_model(self, num_classes):
        model = resnet18(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        for module in model.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return model

    def _normalize(self, images):
        images = images.permute(0, 3, 1, 2).to(
            dtype=torch.float32, memory_format=torch.channels_last
        )
        return (images * (1.0 / 255.0) - self.mean) / self.std

    def _augment(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = self._axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        images = padded[indices[:, None, None], rows, cols]
        return self._normalize(images)

    @torch.no_grad()
    def _update_ema(self, model, decay):
        torch._foreach_mul_(self._ema_parameters, decay)
        torch._foreach_add_(
            self._ema_parameters, self._train_parameters, alpha=1.0 - decay
        )
        for destination, source in zip(self.ema.buffers(), model.buffers()):
            destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        if len(encoded) == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have the same length.")
        if len(self.classes) == 1:
            self.net = None
            return self

        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.mean = torch.tensor(
            (0.4914, 0.4822, 0.4465), device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            (0.2470, 0.2435, 0.2616), device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        padding_index = torch.arange(-4, 36, device=self.device)
        padding_index = torch.where(
            padding_index < 0, -padding_index, padding_index
        )
        padding_index = torch.where(
            padding_index > 31, 62 - padding_index, padding_index
        )
        padded = images[:, padding_index][:, :, padding_index].contiguous()

        model = self._make_model(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema = self._make_model(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema.load_state_dict(model.state_dict())
        self.ema.requires_grad_(False)
        self.ema.eval()
        self._train_parameters = list(model.parameters())
        self._ema_parameters = list(self.ema.parameters())

        batch_size = 256 if use_cuda else 64
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.2,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        max_epochs = 240
        training_seconds = 4020.0
        total_steps = max_epochs * math.ceil(len(encoded) / batch_size)
        warmup_steps = 5 * math.ceil(len(encoded) / batch_size)
        step = 0
        ema_updates = 0
        progress = 0.0
        stop = False
        model.train()

        for epoch in range(max_epochs):
            order = torch.randperm(len(encoded), device=self.device)
            for indices in order.split(batch_size):
                elapsed = time.monotonic() - started
                progress = min(
                    1.0, max(step / max(1, total_steps - 1), elapsed / training_seconds)
                )
                if elapsed >= training_seconds:
                    stop = True
                    break

                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                learning_rate = (
                    0.2 * warmup * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                inputs = self._augment(padded, indices)
                labels = targets[indices]
                second_labels = labels
                mixture = 1.0
                n = len(indices)

                if progress < 0.90 and n > 1:
                    choice = rng.random()
                    if choice < 0.5:
                        permutation = torch.randperm(n, device=self.device)
                        second_labels = labels[permutation]
                        mixture = float(rng.beta(1.0, 1.0))
                        cut_size = int(32 * math.sqrt(1.0 - mixture))
                        center_x = int(rng.integers(32))
                        center_y = int(rng.integers(32))
                        x1 = max(0, center_x - cut_size // 2)
                        x2 = min(32, center_x + (cut_size + 1) // 2)
                        y1 = max(0, center_y - cut_size // 2)
                        y2 = min(32, center_y + (cut_size + 1) // 2)
                        inputs[:, :, y1:y2, x1:x2] = inputs[
                            permutation, :, y1:y2, x1:x2
                        ]
                        mixture = 1.0 - ((x2 - x1) * (y2 - y1) / 1024.0)
                    elif choice < 0.75:
                        permutation = torch.randperm(n, device=self.device)
                        second_labels = labels[permutation]
                        mixture = float(rng.beta(0.2, 0.2))
                        inputs = (
                            inputs * mixture
                            + inputs[permutation] * (1.0 - mixture)
                        )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if use_cuda else torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(inputs)
                    loss = nn.functional.cross_entropy(
                        logits, labels, label_smoothing=0.05
                    )
                    if mixture < 1.0:
                        loss = mixture * loss + (1.0 - mixture) * (
                            nn.functional.cross_entropy(
                                logits, second_labels, label_smoothing=0.05
                            )
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 4 == 0:
                    ema_updates += 1
                    decay = min(0.992, (1.0 + ema_updates) / (10.0 + ema_updates))
                    self._update_ema(model, decay)

                if use_cuda and step % 32 == 0:
                    torch.cuda.synchronize()

            if use_cuda:
                torch.cuda.synchronize()
            if stop:
                break

        if ema_updates == 0:
            self.ema.load_state_dict(model.state_dict())

        self.net = self.ema
        del self.ema
        del self._ema_parameters
        del self._train_parameters
        del optimizer, scaler, model, padded
        self.net.eval()

        if time.monotonic() - started < 4120:
            batch_norms = [
                module for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            old_momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_order = torch.randperm(
                len(encoded), device=self.device
            )[:min(8192, len(encoded))]
            with torch.inference_mode():
                for indices in calibration_order.split(batch_size):
                    inputs = self._normalize(images[indices])
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16 if use_cuda else torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(inputs)
                    if use_cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() - started > 4140:
                        break
            for module, momentum in zip(batch_norms, old_momenta):
                module.momentum = momentum
            self.net.eval()

        del images, targets
        self._fuse_batch_norm()
        if use_cuda:
            self.net.half()
        self.net.requires_grad_(False)
        self._prepare_inference()
        return self

    def _fuse_batch_norm(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4
        ):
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

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.net(self._normalize(self._graph_input).half())
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            normalized = self._normalize(self._graph_input).half()
            self._graph_output = self.net(normalized).argmax(dim=1)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        if self._graph is not None:
            for i in range(n):
                image = torch.from_numpy(np.array(images[i:i + 1], copy=True))
                self._graph_input.copy_(image)
                self._graph.replay()
                result[i] = self.classes[int(self._graph_output.item())]
        else:
            for i in range(n):
                image = torch.as_tensor(
                    np.ascontiguousarray(images[i:i + 1]),
                    dtype=torch.uint8,
                    device=self.device,
                )
                normalized = self._normalize(image)
                if self.device.type == "cuda":
                    normalized = normalized.half()
                prediction = self.net(normalized).argmax(dim=1).item()
                result[i] = self.classes[int(prediction)]
        return result
