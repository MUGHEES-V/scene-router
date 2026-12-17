"""The networks: the teacher (a large frozen DINOv2 with a linear head) and the student (EfficientNet-B0)."""
from __future__ import annotations

import torch
from torch import nn

N_CLASSES = 3
DINOV2_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"     # facebook/dinov2-large at a fixed revision


class Student(nn.Module):
    """EfficientNet-B0 of torchvision with a new 3-way output. `pretrained` loads the ImageNet weights; `tiny` builds a
    very small network of the same input and output, used by the tests."""

    def __init__(self, pretrained: bool = True, tiny: bool = False):
        super().__init__()
        if tiny:
            self.net = nn.Sequential(nn.Conv2d(3, 8, 3, stride=4, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, N_CLASSES))
            return
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        self.net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, N_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Teacher(nn.Module):
    """DINOv2 ViT-L/14 with a linear head on [class token, mean patch token]. The backbone is never trained. The head
    reads features standardised with the mean and spread of the training photos."""

    def __init__(self, backbone: nn.Module | None = None, dim: int = 1024):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.register_buffer("mean", torch.zeros(2 * dim))
        self.register_buffer("scale", torch.ones(2 * dim))
        self.head = nn.Linear(2 * dim, N_CLASSES)

    @staticmethod
    def load_backbone(name: str = "facebook/dinov2-large", revision: str = DINOV2_REVISION) -> nn.Module:
        from transformers import AutoModel
        return AutoModel.from_pretrained(name, revision=revision).eval().requires_grad_(False)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)

    def read(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head((feats.float() - self.mean) / self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.read(self.features(x))


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor,
                      weight: float = 0.5, temperature: float = 2.0) -> torch.Tensor:
    """(1 - weight) * cross-entropy on the hard label + weight * T^2 * KL(teacher softmax || student softmax) at
    temperature T. With weight 0 it is the ordinary cross-entropy."""
    ce = nn.functional.cross_entropy(student_logits, labels)
    if weight == 0:
        return ce
    t = temperature
    kl = nn.functional.kl_div(nn.functional.log_softmax(student_logits.float() / t, dim=1),
                              nn.functional.softmax(teacher_logits.float() / t, dim=1), reduction="batchmean")
    return (1 - weight) * ce + weight * t * t * kl
