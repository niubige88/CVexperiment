# 实验七：ResNet-18 残差网络与迁移学习

#### 202410315001 陈俊

> **文件说明**
> 本实验的代码在 `test7.py` 文件中，
> 实验运行结果和可视化图像保存在 `images` 文件夹中。

## 一、实验目的

掌握残差网络（ResNet）的基本结构与残差连接原理，理解 BasicBlock 中恒等映射、跳跃连接和降采样投影的作用；基于 ImageNet 预训练的 ResNet-18 在 Fashion-MNIST 服装分类任务上完成迁移学习，比较使用预训练权重与不使用预训练权重时的收敛速度和分类精度，理解预训练特征对目标任务性能的影响。

**实验环境**：Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），conda 环境 `cvexp`，Python 3.10.22，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124，CUDA 12.4 运行时，NumPy 2.2.5，Matplotlib 3.10.9，scikit-learn 1.7.1，seaborn 0.13.2。

## 二、实验内容

### 1. 导入必要库

- `torch`、`torch.nn`、`torch.nn.functional`：PyTorch 核心库、网络层和函数式接口
- `torch.optim`：优化器，本实验使用 Adam
- `torch.utils.data.Subset`：按索引抽取数据子集，减少训练成本
- `torchvision.datasets`、`torchvision.transforms`、`torchvision.models`：Fashion-MNIST 数据加载、预处理和官方预训练模型
- `torchsummary`：打印模型结构与参数量
- `matplotlib.pyplot`、`seaborn`、`sklearn.metrics`：损失/准确率曲线、混淆矩阵可视化
- `numpy`、`json`、`os`、`time`：数值计算、结果保存与计时

```python
import os
import json
import time
from contextlib import redirect_stdout
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Subset
from torchvision import datasets, transforms, models
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
```

### 2. 设置超参数和设备

- `batch_size = 16`：每次训练处理 16 个样本，适配 8 GB 显存的 RTX4060
- `epochs = 10`：训练 10 轮
- `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`：优先使用 GPU 加速

```python
batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 3. 加载数据

ResNet-18 的标准输入为 224×224 三通道图像。Fashion-MNIST 原始图像为 28×28 单通道，因此先缩放到 224×224、复制为三通道，再转换为张量。通过 `Subset` 按 1/n 的比例随机抽取训练集和测试集，固定随机种子保证可复现。

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

def make_loaders(n, seed=42):
    rng = np.random.default_rng(seed)
    train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
    test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)
    train_loader = torch.utils.data.DataLoader(
        Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(
        Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
```

Fashion-MNIST 的 10 个类别依次为：T-shirt（T 恤）、Trouser（裤子）、Pullover（套头衫）、Dress（连衣裙）、Coat（外套）、Sandal（凉鞋）、Shirt（衬衫）、Sneaker（运动鞋）、Bag（包）、Ankle boot（短靴）。实验中类别标签用 0–9 表示。

### 4. 导入官方模型

加载 ImageNet 预训练的 ResNet-18，将末端全连接层替换为输出 10 类的新线性层。全部参数参与训练，使用 Adam 优化器。为了观察模型结构，使用 `summary` 打印各层输出尺寸和参数量。

```python
def build_model(use_pretrained=True, seed=SEED):
    torch.manual_seed(seed)
    weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)
```

ResNet-18 的主体由 1 个 7×7 卷积层、1 个最大池化层、4 个阶段共 8 个 BasicBlock、全局平均池化层和全连接层组成。每个 BasicBlock 包含两个 3×3 卷积、BatchNorm 和 ReLU，并通过跳跃连接将输入与卷积输出相加；当通道数或特征图尺寸发生变化时，跳跃连接使用 1×1 卷积进行投影，以匹配维度。

### 5. 训练及测试

主实验在 1/5 的 Fashion-MNIST 数据上训练预训练 ResNet-18，学习率取较小的 1e-5，以保护预训练特征。每个 epoch 训练结束后在测试集上计算平均损失、准确率和预测结果。

```python
def train_model(use_pretrained, lr, n, name, save_summary=False):
    train_loader, test_loader = make_loaders(n)
    model = build_model(use_pretrained)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    if save_summary:
        with open('images/resnet18_summary.txt', 'w', encoding='utf-8') as f:
            with redirect_stdout(f):
                summary(model, input_size=(3, 224, 224))

    accs, losses = [], []
    for epoch in range(epochs):
        model.train()
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total_loss = 0, 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                total_loss += F.cross_entropy(out, y).item()
                preds = out.argmax(1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        acc = correct / len(test_loader.dataset)
        avg_loss = total_loss / len(test_loader)
        accs.append(acc)
        losses.append(avg_loss)
        print(f'Epoch [{epoch + 1}/{epochs}] '
              f'Loss: {avg_loss:.4f}  Acc: {acc:.4f}')
```

### 6. 可视化

训练结束后绘制主实验的损失/准确率曲线，并根据最后一轮的预测结果计算混淆矩阵。

```python
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), main_result['losses'], 'o-')
plt.title('Test Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), main_result['accs'], 's-')
plt.title('Test Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.tight_layout()
plt.savefig('images/main_loss_acc.png', dpi=200)

cm = confusion_matrix(main_result['labels'], main_result['preds'])
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[str(i) for i in range(10)],
            yticklabels=[str(i) for i in range(10)])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix of ResNet-18 (1/5 data)')
plt.tight_layout()
plt.savefig('images/resnet18_confusion_matrix.png', dpi=200)
```

### 7. 迁移学习对比

在 1/10 数据上分别训练“使用预训练权重”和“不使用预训练权重”的 ResNet-18。参考实验设置，有预训练权重时使用较小的学习率 1e-4，无预训练权重时使用较大的学习率 1e-3，训练轮数均为 10。

```python
no_pretrain = train_model(use_pretrained=False, lr=1e-3, n=10,
                          name='无预训练权重 ResNet-18（1/10 数据）')
pretrain = train_model(use_pretrained=True, lr=1e-4, n=10,
                       name='有预训练权重 ResNet-18（1/10 数据）')
```

将两组实验的损失和准确率曲线画在同一张图中进行对比。

## 三、实验结果与分析

### 1. 模型结构分析

ResNet-18 的输入为 3×224×224，主体结构可以概括为表 7-1。

**表 7-1 ResNet-18 的主要阶段**

| 阶段 | 模块 | 输出尺寸 |
|---|---|---|
| 输入 | — | 3×224×224 |
| Stem | 7×7 卷积（stride=2）+ MaxPool | 64×112×112 → 64×56×56 |
| Layer1 | 2×BasicBlock，64 通道 | 64×56×56 |
| Layer2 | 2×BasicBlock，128 通道 | 128×28×28 |
| Layer3 | 2×BasicBlock，256 通道 | 256×14×14 |
| Layer4 | 2×BasicBlock，512 通道 | 512×7×7 |
| Head | AdaptiveAvgPool + Linear | 10 |

ResNet-18 共有 11,181,642 个参数。每个 BasicBlock 包含两个 3×3 卷积、BatchNorm 和 ReLU，并通过跳跃连接把输入与卷积输出相加；当通道数或特征图尺寸变化时，跳跃连接使用 1×1 卷积进行投影。残差连接使梯度可以沿恒等路径直接传播，缓解了深层网络的梯度消失和退化问题。

### 2. 主实验训练结果

主实验使用 ImageNet 预训练的 ResNet-18，在 1/5 的 Fashion-MNIST 数据上训练 10 个 epoch，学习率为 1e-5。训练子集为 12000 张，测试子集为 2000 张。各 epoch 的测试结果见表 7-2。

**表 7-2 预训练 ResNet-18（1/5 数据）各 epoch 的测试结果**

| Epoch | 测试损失 | 测试准确率 |
|---:|---:|---:|
| 1 | 0.3727 | 86.45% |
| 2 | 0.3064 | 89.85% |
| 3 | 0.2692 | 90.65% |
| 4 | 0.2476 | 91.75% |
| 5 | 0.2521 | 91.80% |
| 6 | 0.2427 | 92.65% |
| 7 | 0.2363 | 92.60% |
| 8 | 0.2706 | 92.40% |
| 9 | 0.2628 | 92.30% |
| 10 | 0.2595 | 92.70% |

**表 7-3 主实验最终结果**

| 指标 | 数值 |
|---|---:|
| 最终测试损失 | 0.2595 |
| 最终测试准确率 | 92.70% |
| 最高测试准确率 | 92.70%（第 10 个 epoch） |
| 训练用时 | 662.03 s |
| 总参数量 | 11,181,642 |
| 训练参数量 | 11,181,642 |

![预训练 ResNet-18 的损失与准确率曲线](images/main_loss_acc.png)

*图 7-1 预训练 ResNet-18 在 1/5 数据上的测试损失与准确率曲线*

从表 7-2 和图 7-1 可以看出，第 1 个 epoch 的测试准确率就达到 86.45%，测试损失为 0.3727，说明 ImageNet 预训练权重提供了较好的初始特征；随后准确率继续提升，最终达到 92.70%，最高为 92.70%（第 10 个 epoch）。测试损失整体下降，但在后期有小幅波动，可能与学习率固定、随机子集采样以及模型在预训练特征上的微调有关。

### 3. 混淆矩阵分析

![预训练 ResNet-18 的混淆矩阵](images/resnet18_confusion_matrix.png)

*图 7-2 预训练 ResNet-18（1/5 数据）的混淆矩阵*

混淆矩阵的对角线元素占主导，说明多数类别都能正确分类。其中 Shirt（6）的准确率最低，约为 77.36%，常被误分为 T-shirt、Pullover 和 Coat；T-shirt（0）的准确率约为 86.91%，也有部分被误分为 Shirt。误差主要集中在 T-shirt（0）与 Shirt（6）、Pullover（2）与 Coat（4）等外观相近的类别之间：这些类别在低分辨率灰度图像中轮廓和纹理相似，容易混淆。总体上，模型对 Fashion-MNIST 的 10 类服装具有较好的区分能力。

### 4. 迁移学习对比

在 1/10 数据上分别训练有预训练权重和无预训练权重的 ResNet-18，结果如表 7-4 和图 7-3 所示。

**表 7-4 迁移学习对比结果（1/10 数据）**

| 模型 | 初始化 | 学习率 | 最终测试损失 | 最终测试准确率 | 最高测试准确率 | 训练用时 |
|---|---|---:|---:|---:|---:|---:|
| 无预训练权重 | 随机初始化 | 1e-3 | 0.3768 | 86.40% | 87.60% | 417.75 s |
| 有预训练权重 | ImageNet 预训练 | 1e-4 | 0.2597 | 92.90% | 92.90% | 223.67 s |

![迁移学习对比曲线](images/transfer_comparison.png)

*图 7-3 有/无预训练权重 ResNet-18 的损失与准确率对比*

从表 7-4 和图 7-3 可以看出，有预训练权重的模型在第 1 个 epoch 的准确率就达到 88.30%，明显高于无预训练模型的 75.90%；最终准确率为 92.90%，比无预训练模型的 86.40% 高 6.50 个百分点。预训练模型的损失下降也更快，前期就达到较低水平；无预训练模型从随机初始化开始，需要更多轮次才能学习到有效的特征。

这一结果说明，预训练权重在大规模 ImageNet 上学到的通用视觉特征可以迁移到 Fashion-MNIST 小数据集上，使模型在较少的数据和较少的训练轮次下快速收敛并取得更高精度。需要注意，有预训练权重时使用了较小的学习率 1e-4，无预训练权重时使用了较大的学习率 1e-3，这是为了分别适应“微调预训练特征”和“从零开始训练”两种训练目标；两个模型的数据、结构和训练轮数相同，因此性能差异主要来自预训练初始化（以及为两种训练目标设置的不同学习率）。

### 5. 残差连接与迁移学习的结合

ResNet-18 的残差结构使得网络在 ImageNet 上能够稳定训练到较深层次，学到更具判别性的特征；这些特征迁移到 Fashion-MNIST 后，即使只训练 10 个 epoch、只使用 1/5 或 1/10 的数据，也能取得较高准确率。与实验六的冻结骨干、仅训练分类头相比，本实验对全部参数进行微调，因此分类层和卷积层都可以适应新任务；但学习率需要设置得较小，以避免破坏预训练特征。实际应用中可以根据数据量和算力在“只训练分类头”“微调高层”“全参数微调”之间选择。



## 四、实验总结与心得

通过本次实验，加深了对残差网络结构的理解。ResNet-18 通过 BasicBlock 中的跳跃连接，将输入特征与卷积输出相加，使网络在加深的同时仍能保持较好的梯度传播；当特征图尺寸或通道数变化时，使用 1×1 卷积投影调整维度。残差连接缓解了深层网络的梯度消失和退化问题，是 ResNet 能够稳定训练更深网络的关键。

在迁移学习方面，使用 ImageNet 预训练权重的模型在较少的数据和较少的训练轮数下就能取得较高的准确率，收敛速度明显快于从零开始训练的模型；不使用预训练权重时，模型需要从随机初始化开始学习，前期准确率较低、收敛较慢。实验直观地说明了预训练权重利用大规模数据学到的通用视觉特征，可以帮助小数据集任务更快收敛、获得更好的性能。

同时，实验中需要注意预训练模型输入尺寸和通道数要与原模型匹配，Fashion-MNIST 的 28×28 单通道图像需要缩放到 224×224 并复制为三通道；训练时学习率不宜过大，以免破坏预训练特征；使用 `model.train()` 和 `model.eval()` 正确切换训练/评估模式，并在 `torch.no_grad()` 下进行测试。通过 `summary`、损失/准确率曲线和混淆矩阵，可以更全面地分析模型结构和分类性能。
