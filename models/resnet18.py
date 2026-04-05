"""
ResNet models for Tiny ImageNet classification using PyTorch.
Optimized for 64x64 input images.
Supports ResNet18, ResNet34, ResNet50.
"""

import torch
import torch.nn as nn
from torchvision import models


class ResNetTiny(nn.Module):
    def __init__(
        self, 
        model_name: str = "resnet18",
        num_classes: int = 200, 
        pretrained: bool = False,
        dropout: float = 0.0
    ):
        super(ResNetTiny, self).__init__()
        
        model_funcs = {
            "resnet18": models.resnet18,
            "resnet34": models.resnet34,
            "resnet50": models.resnet50,
        }
        
        if model_name not in model_funcs:
            raise ValueError(f"model_name must be one of {list(model_funcs.keys())}")
        
        if pretrained:
            self.model = model_funcs[model_name](pretrained=True)
        else:
            self.model = model_funcs[model_name](pretrained=False)
        
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        
        if pretrained:
            with torch.no_grad():
                if pretrained:
                    original_model = model_funcs[model_name](pretrained=True)
                    self.model.conv1.weight.data = original_model.conv1.weight.data[:, :, 2:5, 2:5]
        
        in_features = self.model.fc.in_features
        
        if dropout > 0:
            self.model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes)
            )
        else:
            self.model.fc = nn.Linear(in_features, num_classes)
        
        self.model_name = model_name
    
    def forward(self, x):
        return self.model(x)


def resnet18(num_classes: int = 200, pretrained: bool = False, dropout: float = 0.0) -> ResNetTiny:
    return ResNetTiny("resnet18", num_classes, pretrained, dropout)


def resnet34(num_classes: int = 200, pretrained: bool = False, dropout: float = 0.0) -> ResNetTiny:
    return ResNetTiny("resnet34", num_classes, pretrained, dropout)


def resnet50(num_classes: int = 200, pretrained: bool = False, dropout: float = 0.0) -> ResNetTiny:
    return ResNetTiny("resnet50", num_classes, pretrained, dropout)


if __name__ == "__main__":
    for name in ["resnet18", "resnet34", "resnet50"]:
        model = ResNetTiny(name, num_classes=200)
        x = torch.randn(2, 3, 64, 64)
        output = model(x)
        num_params = sum(p.numel() for p in model.parameters())
        print(f"{name}: {num_params:,} params, output shape: {output.shape}")
