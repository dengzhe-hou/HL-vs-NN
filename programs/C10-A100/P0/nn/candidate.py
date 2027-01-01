import os
import time

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = os.getenv("HL_DEVICE", "cpu")
        self.epochs = int(os.getenv("HL_EPOCHS", "200"))
        self.batch = int(os.getenv("HL_BATCH", "128"))
        self.lr = float(os.getenv("HL_LR", "0.1"))

    def tensor(self, images):
        return torch.as_tensor(images, device=self.device).permute(0, 3, 1, 2).float() / 255

    def augment(self, images):
        padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
        n = len(images)
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = torch.arange(32, device=self.device)
        rows = offset[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offset[1] + torch.where(flip, 31 - axis, axis)
        idx = torch.arange(n, device=self.device)[:, None, None]
        return padded.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        torch.manual_seed(seed)
        self.classes, labels = np.unique(y_train, return_inverse=True)
        net = resnet18(weights=None, num_classes=len(self.classes))
        net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        self.net = net.to(self.device).train()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.lr, momentum=0.9,
                                    weight_decay=5e-4, nesterov=True)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.epochs)
        images = torch.as_tensor(X_train, device=self.device)
        targets = torch.as_tensor(labels, device=self.device)
        start = time.monotonic()
        for epoch in range(self.epochs):
            order = torch.randperm(len(labels), device=self.device)
            for i in order.split(self.batch):
                optimizer.zero_grad(set_to_none=True)
                logits = net(self.augment(self.tensor(images[i])))
                loss = nn.functional.cross_entropy(logits, targets[i])
                loss.backward()
                optimizer.step()
            schedule.step()
            if images.is_cuda:
                torch.cuda.synchronize()
            print("epoch", epoch + 1, "elapsed", time.monotonic() - start, flush=True)
        net.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        outputs = [self.net(self.tensor(X[i:i + self.batch])).argmax(1).cpu().numpy()
                   for i in range(0, len(X), self.batch)]
        return self.classes[np.concatenate(outputs)]
