import math
import time

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.batch = 256
        self.net = None
        self._graph = None

    @staticmethod
    def _make_net(n_classes):
        net = resnet18(
            weights=None,
            num_classes=n_classes,
            zero_init_residual=True,
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net

    def _augment(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        n = x.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flipped,
            31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32),
        )
        x = x.permute(0, 2, 3, 1)[self._indices[:n], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return x.sub_(self._mean).div_(self._std)

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fuse_conv_bn_eval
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
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self._graph = None
        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)
        self._indices = torch.arange(
            self.batch, device=self.device
        ).view(-1, 1, 1)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        net = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        float_buffers = [
            b for b in net.buffers() if b.is_floating_point()
        ]
        ema_float_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]
        optimizer = torch.optim.SGD(
            params,
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)
        steps_per_epoch = math.ceil(n / self.batch)
        planned_epochs = 220
        training_budget = 4020.0
        hard_training_stop = 4090.0
        epoch_times = []
        step = 0
        finished = False

        for epoch in range(260):
            epoch_started = time.monotonic()
            if epoch >= planned_epochs:
                break
            order = torch.randperm(n, device=self.device)

            for batch_number, idx in enumerate(order.split(self.batch)):
                elapsed = time.monotonic() - started
                if elapsed >= hard_training_stop:
                    finished = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                nominal_progress = epoch_position / planned_epochs
                timed_progress = elapsed / training_budget
                progress = min(1.0, max(nominal_progress, timed_progress))
                if epoch_position < 5.0:
                    learning_rate = 0.2 * (0.1 + 0.9 * epoch_position / 5.0)
                else:
                    warm_fraction = 5.0 / planned_epochs
                    cosine_position = max(
                        0.0, (progress - warm_fraction) / (1.0 - warm_fraction)
                    )
                    learning_rate = 0.0002 + 0.1998 * (
                        1.0 + math.cos(math.pi * cosine_position)
                    ) * 0.5
                optimizer.param_groups[0]["lr"] = learning_rate

                x = self._augment(images[idx])
                y = targets[idx]
                count = len(idx)
                mix_choice = rng.random()
                mixed_y = None
                lam = 1.0

                if progress < 0.85 and count > 1 and mix_choice < 0.5:
                    permutation = torch.randperm(count, device=self.device)
                    lam = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    center_x = int(rng.integers(32))
                    center_y = int(rng.integers(32))
                    x0 = max(0, center_x - side // 2)
                    x1 = min(32, center_x + (side + 1) // 2)
                    y0 = max(0, center_y - side // 2)
                    y1 = min(32, center_y + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        permutation, :, y0:y1, x0:x1
                    ]
                    lam = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
                    mixed_y = y[permutation]
                elif progress < 0.85 and count > 1 and mix_choice < 0.7:
                    permutation = torch.randperm(count, device=self.device)
                    lam = float(rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                    mixed_y = y[permutation]
                elif rng.random() < 0.5:
                    centers = torch.randint(
                        32, (2, count, 1, 1), device=self.device
                    )
                    yy = self._axis.view(1, 32, 1)
                    xx = self._axis.view(1, 1, 32)
                    mask = (
                        (yy - centers[0]).abs().lt(4)
                        & (xx - centers[1]).abs().lt(4)
                    )
                    x.masked_fill_(mask.unsqueeze(1), 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=is_cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if mixed_y is not None:
                        loss = loss * lam + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, mixed_y, label_smoothing=0.05
                            )
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    decay = min(0.99, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_params, decay)
                        torch._foreach_add_(
                            ema_params, params, alpha=1.0 - decay
                        )
                        torch._foreach_mul_(ema_float_buffers, decay)
                        torch._foreach_add_(
                            ema_float_buffers,
                            float_buffers,
                            alpha=1.0 - decay,
                        )

                if is_cuda and step % 50 == 0:
                    torch.cuda.synchronize()

            if is_cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_started)

            if epoch == 3:
                typical_epoch = float(np.median(epoch_times[1:]))
                remaining = training_budget - (time.monotonic() - started)
                planned_epochs = max(
                    6,
                    min(
                        260,
                        4 + int(max(0.0, remaining) / (typical_epoch * 1.06)),
                    ),
                )

            if finished or time.monotonic() - started >= training_budget:
                break

        if step < 5:
            ema.load_state_dict(net.state_dict())
        self.net = self._fuse(ema.eval())
        self.net.requires_grad_(False)
        if is_cuda:
            self.net.half()
        self.net.to(memory_format=torch.channels_last)

        del optimizer, scaler, params, ema_params
        del float_buffers, ema_float_buffers, net, images, targets
        if is_cuda:
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _prepare_graph(self):
        self._single_input = torch.empty(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        self._single_input.zero_()
        current_stream = torch.cuda.current_stream()
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(current_stream)

        with torch.inference_mode(), torch.cuda.stream(warmup_stream):
            for _ in range(4):
                self._infer_tensor(self._single_input)
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self._single_output = self._infer_tensor(self._single_input)
        self._graph.replay()
        torch.cuda.synchronize()

    def _infer_tensor(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = x.sub_(self._mean).div_(self._std)
        count = x.shape[0]
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            x = x.half()
        logits = self.net(x).float()
        return (logits[:count] + logits[count:]).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        if self.net is None:
            raise RuntimeError("Call fit before predict.")
        array = np.asarray(X)
        if array.ndim == 3:
            array = array[None]
        count = len(array)
        if count == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if count == 1 and self._graph is not None:
            cpu_input = torch.from_numpy(np.ascontiguousarray(array))
            self._single_input.copy_(cpu_input)
            self._graph.replay()
            indices = self._single_output.cpu().numpy()
            return self.classes[indices]

        predictions = np.empty(count, dtype=self.classes.dtype)
        for start in range(0, count, 128):
            stop = min(start + 128, count)
            images = torch.as_tensor(
                np.ascontiguousarray(array[start:stop]),
                dtype=torch.uint8,
                device=self.device,
            )
            indices = self._infer_tensor(images).cpu().numpy()
            predictions[start:stop] = self.classes[indices]
        return predictions
