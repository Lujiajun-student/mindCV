# ResNet Tiny ImageNet 训练项目

本项目使用 PyTorch 在 Tiny ImageNet 数据集上训练 ResNet 模型，支持 ResNet18、ResNet34、ResNet50。

## 项目结构

```
mindCV/
├── models/
│   ├── __init__.py
│   └── resnet18.py          # 适配 64x64 图像的 ResNet 模型
├── tiny_imagenet_200/
│   └── dataset_loader.py    # Tiny ImageNet 数据加载器
├── configs/
│   └── resnet18_tiny_imagenet_gpu.yaml
├── train_resnet18_tiny_imagenet.py  # 训练脚本
└── README.md
```

## ResNet 对 Tiny ImageNet 的适配

### 问题分析

Tiny ImageNet 数据集的图像尺寸为 **64x64**，而标准 ResNet 是针对 224x224 图像设计的。直接使用标准 ResNet 会导致严重的信息丢失问题：

| 层 | 标准 ResNet | 64x64 输入特征图尺寸 |
|----|--------------|---------------------|
| 输入 | - | 64x64 |
| conv1 (7x7, stride=2) | 下采样 | 32x32 |
| maxpool (stride=2) | 下采样 | **16x16** |
| layer1 | - | 16x16 |
| layer2 (stride=2) | 下采样 | 8x8 |
| layer3 (stride=2) | 下采样 | 4x4 |
| layer4 (stride=2) | 下采样 | **2x2** |

**问题**：最终特征图只有 2x2，信息丢失严重，导致准确率很低（约 35-46%）。

### 解决方案

修改 ResNet 的第一层卷积和最大池化层：

1. **conv1**: 将 7x7 stride=2 改为 **3x3 stride=1**
2. **maxpool**: 移除（使用 Identity）

修改后的特征图尺寸：

| 层 | 修改后 ResNet | 64x64 输入特征图尺寸 |
|----|----------------|---------------------|
| 输入 | - | 64x64 |
| conv1 (3x3, stride=1) | 保持不变 | 64x64 |
| maxpool (Identity) | 跳过 | 64x64 |
| layer1 | - | 64x64 |
| layer2 (stride=2) | 下采样 | 32x32 |
| layer3 (stride=2) | 下采样 | 16x16 |
| layer4 (stride=2) | 下采样 | **8x8** |

**效果**：最终特征图从 2x2 增大到 8x8，保留了更多信息。

### 代码实现

```python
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
        
        if pretrained:
            self.model = model_funcs[model_name](pretrained=True)
        else:
            self.model = model_funcs[model_name](pretrained=False)
        
        # 修改第一层卷积：7x7 stride=2 -> 3x3 stride=1
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        
        # 移除最大池化层
        self.model.maxpool = nn.Identity()
        
        # 如果使用预训练权重，从原始7x7卷积中提取中心3x3部分
        if pretrained:
            with torch.no_grad():
                original_model = model_funcs[model_name](pretrained=True)
                self.model.conv1.weight.data = original_model.conv1.weight.data[:, :, 2:5, 2:5]
        
        # 修改分类层
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)
```

经过处理，模型的准确率依然不高。而本机显卡性能有限，上Resnet50较为困难，因此改为Resnet34模型。

ResNet34 在 Tiny ImageNet 上从初始 ~50% 提升到 ~60% 准确率，主要进行了以下优化：

### 1. 网络架构修改

| 修改项 | 原始 ResNet | 修改后 | 效果 |
|--------|------------|--------|------|
| conv1 | 7×7, stride=2 | 3×3, stride=1 | 保留更多空间信息 |
| maxpool | 3×3, stride=2 | 移除          | 避免过早下采样 |
| 最终特征图 | 2×2 | 8×8 | 特征图增大16倍 |

### 2. 预训练权重迁移

- 使用 ImageNet 预训练权重初始化
- 裁剪 conv1 权重，从 7×7 提取中心 3×3 部分
- 迁移学习加速收敛，提升泛化能力

### 3. 数据增强策略

```python
# 训练集增强
RandomResizedCrop(64, scale=(0.08, 1.0))  # 随机裁剪缩放
RandomHorizontalFlip(p=0.5)                # 水平翻转

# 验证集增强
Resize(72) + CenterCrop(64)
```

### 4. 训练优化配置

| 优化项 | 配置 | 作用 |
|--------|------|------|
| 优化器 | SGD + Nesterov (momentum=0.9) | 稳定的梯度更新 |
| 学习率调度 | CosineAnnealingLR | 学习率自适应 |
| 权重衰减 | 1e-4 | 防止过拟合 |
| 混合精度 | AMP | 加速训练 |
| 标准化 | ImageNet 均值/方差 | 加速收敛 |

### 5. 模型选择

| 模型 | 准确率 | 说明 |
|------|--------|------|
| ResNet18 | ~35-46% | 容量不足 |
| **ResNet34** | **~50-60%** | 平衡性能与效率 |
| ResNet50 | ~55-62% | 训练速度较慢 |

## 数据集信息

- **名称**: Tiny ImageNet
- **来源**: Hugging Face
- **训练集**: 100,000 张图像
- **验证集**: 10,000 张图像
- **类别数**: 200
- **图像尺寸**: 64x64

## 模型对比

| 模型 | 参数量 | 推荐场景 |
|------|--------|---------|
| ResNet18 | ~11M | 快速实验 |
| ResNet34 | ~21M | 平衡性能 |
| **ResNet50** | ~23M | 最佳性能 |

## 训练配置

| 参数 | 值 |
|------|-----|
| 模型 | ResNet34 |
| 优化器 | SGD + Nesterov |
| 学习率 | 0.1 |
| 训练轮数 | 80 |
| 批次大小 | 128 |
| 学习率调度 | CosineAnnealingLR |
| 数据增强 | RandomResizedCrop + RandomHorizontalFlip |
| 混合精度 | 开启 |
| 预训练权重 | ImageNet默认权重 |

## 使用方法

### 安装依赖

```bash
pip install torch torchvision datasets
```

### 开始训练

```bash


# 使用 ResNet18
python train_resnet18_tiny_imagenet.py --model resnet18

# 使用 ResNet34
python train_resnet18_tiny_imagenet.py --model resnet34

# 使用 ResNet50
python train_resnet18_tiny_imagenet.py --model resnet50
```

### 自定义参数

```bash
# 使用 AdamW 优化器
python train_resnet18_tiny_imagenet.py --optimizer adamw --lr 0.001

# 调整训练轮数和学习率
python train_resnet18_tiny_imagenet.py --epochs 100 --lr 0.05

# 添加 dropout 防止过拟合
python train_resnet18_tiny_imagenet.py --dropout 0.5

# 不使用预训练权重
python train_resnet18_tiny_imagenet.py --pretrained False
```

### 恢复训练

```bash
python train_resnet18_tiny_imagenet.py --resume ./ckpt/checkpoint_epoch_50.pth
```

## 模型保存

- `best_model.pth`: 验证准确率最高的模型
- `checkpoint_epoch_N.pth`: 每 N 个 epoch 保存的检查点
