"""Компактный детектор FCOS: residual-backbone, FPN и три головы предсказаний."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvNormAct(in_ch, out_ch, 3, stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch and stride == 1 else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv2(self.conv1(x)) + self.skip(x))


class TinyResidualBackbone(nn.Module):
    """Backbone из четырёх стадий в стиле ResNet с 64, 128, 256 и 512 выходными каналами."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvNormAct(3, 32, 3, 2), ConvNormAct(32, 64, 3, 2))
        self.stage2 = nn.Sequential(ResidualBlock(64, 64), ResidualBlock(64, 64))
        self.stage3 = nn.Sequential(ResidualBlock(64, 128, 2), ResidualBlock(128, 128))
        self.stage4 = nn.Sequential(ResidualBlock(128, 256, 2), ResidualBlock(256, 256))
        self.stage5 = nn.Sequential(ResidualBlock(256, 512, 2), ResidualBlock(512, 512))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c3 = self.stage3(self.stage2(x))  # шаг карты признаков: 8 пикселей
        c4 = self.stage4(c3)              # шаг карты признаков: 16 пикселей
        c5 = self.stage5(c4)              # шаг карты признаков: 32 пикселя
        return c3, c4, c5


class ResNet18Backbone(nn.Module):
    """Стадии готовой TorchVision ResNet-18 для эксперимента с transfer learning."""
    def __init__(self, pretrained: bool = False):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        network = resnet18(weights=weights)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        c3 = self.layer2(x)  # шаг 8, 128 каналов
        c4 = self.layer3(c3) # шаг 16, 256 каналов
        c5 = self.layer4(c4) # шаг 32, 512 каналов
        return c3, c4, c5


class PredictionTower(nn.Module):
    def __init__(self, channels: int, depth: int = 4):
        super().__init__()
        self.layers = nn.Sequential(*[ConvNormAct(channels, channels, 3) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class FCOS(nn.Module):
    """Одноклассовый anchor-free FCOS. Возвращает исходные предсказания карт признаков."""
    strides = (8, 16, 32, 64, 128)
    size_ranges = ((0, 64), (64, 128), (128, 256), (256, 512), (512, 1e8))

    def __init__(self, num_classes: int = 1, channels: int = 128,
                 backbone: str = "tiny", pretrained_backbone: bool = False):
        super().__init__()
        self.num_classes = num_classes
        if backbone == "tiny":
            self.backbone = TinyResidualBackbone()
        elif backbone == "resnet18":
            self.backbone = ResNet18Backbone(pretrained=pretrained_backbone)
        else:
            raise ValueError(f"Не поддерживается backbone: {backbone}")
        self.backbone_name = backbone
        self.pretrained_backbone = pretrained_backbone
        self.lateral3 = nn.Conv2d(128, channels, 1)
        self.lateral4 = nn.Conv2d(256, channels, 1)
        self.lateral5 = nn.Conv2d(512, channels, 1)
        self.output3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.output4 = nn.Conv2d(channels, channels, 3, padding=1)
        self.output5 = nn.Conv2d(channels, channels, 3, padding=1)
        self.p6 = nn.Conv2d(512, channels, 3, stride=2, padding=1)
        self.p7 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.cls_tower = PredictionTower(channels)
        self.box_tower = PredictionTower(channels)
        self.cls_logits = nn.Conv2d(channels, num_classes, 3, padding=1)
        self.box_pred = nn.Conv2d(channels, 4, 3, padding=1)
        self.center_pred = nn.Conv2d(channels, 1, 3, padding=1)
        self.scales = nn.Parameter(torch.ones(len(self.strides)))
        self._initialize(skip_backbone=pretrained_backbone)

    def _initialize(self, skip_backbone: bool = False) -> None:
        for name, module in self.named_modules():
            if skip_backbone and name.startswith("backbone."):
                continue
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Начальная вероятность редкого класса стабилизирует обучение focal loss с нуля.
        nn.init.constant_(self.cls_logits.bias, -4.595)

    def forward(self, images: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        c3, c4, c5 = self.backbone(images)
        p5 = self.lateral5(c5)
        p4 = self.lateral4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p3, p4, p5 = self.output3(p3), self.output4(p4), self.output5(p5)
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))
        outputs = []
        for i, feature in enumerate((p3, p4, p5, p6, p7)):
            box_features = self.box_tower(feature)
            outputs.append({
                "cls": self.cls_logits(self.cls_tower(feature)),
                "ltrb": F.relu(self.box_pred(box_features) * self.scales[i]),
                "center": self.center_pred(box_features),
            })
        return outputs
