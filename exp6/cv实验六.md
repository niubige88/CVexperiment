# 实验六：Inception 网络

#### 202410315001 陈俊

> **文件说明**
> 本实验的代码在 `test6.py` 文件中，
> 实验数据为 `data/FashionMNIST` 文件夹中的 Fashion-MNIST 数据集，
> 实验运行结果和可视化图像保存在 `images` 文件夹中。

## 一、实验目的

掌握 Inception-v3 的网络结构组成和多分支并联设计思想，理解 Inception 模块通过不同尺寸卷积核并行提取特征、在通道维拼接以增加网络宽度的设计；基于 ImageNet 预训练的 Inception-v3 在 Fashion-MNIST 数据集上完成迁移学习，掌握冻结预训练骨干、仅训练末端分类头的特征提取式迁移学习方法，体会小样本、低算力条件下预训练特征对分类性能的帮助。

**实验环境**：Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），conda 环境 `cvexp`，Python 3.10.22，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124，CUDA 12.4 运行时，NumPy 2.2.5，Matplotlib 3.10.9。

## 二、实验内容

### 1. 导入必要库

- `torch`、`torch.nn`、`torch.nn.functional`：PyTorch 核心库、网络层和函数式接口
- `torch.optim`：优化器，本实验使用 Adam
- `torch.utils.data.Subset`：按索引抽取数据子集，缩减数据规模
- `torchvision.datasets`、`torchvision.transforms`、`torchvision.models`：Fashion-MNIST 数据加载、图像预处理和官方预训练模型
- `torchsummary`：打印模型结构与每层参数量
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
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
```

### 2. 设置超参数和设备

- `batch_size = 8`：每次迭代处理 8 个样本，降低显存峰值，适配 RTX4060 的 8 GB 显存
- `epochs = 8`：训练 8 轮，配合子集采样控制总计算量
- `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`：有 GPU 时启用 CUDA 加速，无 GPU 时回退 CPU

```python
batch_size = 8
epochs = 8
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 3. 加载数据

官方 Inception-v3 的标准输入为 299×299 三通道图像，因此先用 `transforms.Compose` 将 Fashion-MNIST 原始的 28×28 单通道图像缩放到 299×299、复制为三通道，并按 ImageNet 统计量做标准化，以匹配预训练权重的分布。分别下载训练集与测试集并自动应用上述变换。

```python
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)
```

为控制训练成本，随机抽取 1/8 的训练集与 1/8 的测试集用于本次实验，固定随机种子保证结果可复现。

```python
n = 8
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = torch.utils.data.DataLoader(
    Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(
    Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)
```

### 4. 导入官方模型

加载 Inception-v3 官方模型与默认预训练权重，关闭辅助分类分支以简化训练与评估流程；冻结全部卷积骨干参数，仅将末端全连接层替换为输出 10 个类别的新线性层，优化器只更新分类头参数，从而把显存占用与计算量降到最低。使用 `summary` 打印模型结构。

```python
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.aux_logits = False
model.AuxLogits = None

for p in model.parameters():
    p.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.fc.parameters(), lr=3e-4)

model.eval()  # 防止 summary 的随机前向传播更新 BN 统计量
summary(model, input_size=(3, 299, 299))
```

`summary` 输出显示，模型由基础卷积单元与 InceptionA/B/C/D/E 模块交替堆叠构成，末端为全局平均池化和分类层。全模型共 21806058 个参数，其中仅末端分类头的 20490 个参数参与训练，其余 21785568 个预训练参数保持冻结。

### 5. 训练及测试

建立列表记录每个 epoch 的测试准确率与平均损失，进入训练循环：切换 `model.train()`，将数据搬至 GPU，梯度清零后前向传播、计算交叉熵损失、反向传播并更新分类头参数。每轮训练结束后切换 `model.eval()`，在 `torch.no_grad()` 下关闭梯度计算，逐批累积测试损失与预测正确数量，最后计算本轮准确率与平均损失并输出。

需要注意的是，冻结卷积骨干时 BatchNorm 层的运行均值和方差也不应被新数据更新，否则预训练特征会逐渐发生偏移。代码中定义了 `set_bn_eval` 函数，在每个 epoch 调用 `model.train()` 之后只把 BatchNorm 层保持在 eval 模式，其余层（如 Dropout、分类头）仍按训练模式工作；同时，在执行 `summary` 前先调用 `model.eval()`，避免 `summary` 内部的随机前向传播污染 BN 统计量。

```python
def set_bn_eval(model):
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

accs, losses = [], []
for epoch in range(epochs):
    model.train()
    set_bn_eval(model)
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch + 1}: test_loss={avg_loss:.4f}, acc={acc:.4f}')
```

### 6. 结果可视化

训练结束后绘制测试损失与准确率曲线，并在测试子集上计算混淆矩阵、抽取 8 个样本进行预测可视化。

```python
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), losses, 'o-')
plt.title('Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), accs, 's-')
plt.title('Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.tight_layout()
plt.savefig('images/loss_acc.png', dpi=200)
```

## 三、实验结果与分析

### 1. 模型结构分析

`summary` 输出显示，输入为 3×299×299 时，Inception-v3 的结构可以概括为表 6-1。

**表 6-1 Inception-v3 的主要阶段**

| 阶段 | 模块 | 输出尺寸 |
|---|---|---|
| 输入 | — | 3×299×299 |
| Stem | 3 个卷积层 + 最大池化 | 64×73×73 |
| Stage 1 | 3×InceptionA | 288×35×35 |
| Stage 2 | 1×InceptionB | 768×17×17 |
| Stage 3 | 4×InceptionC | 768×17×17 |
| Stage 4 | 1×InceptionD | 1280×8×8 |
| Stage 5 | 2×InceptionE | 2048×8×8 |
| Head | GlobalAvgPool + Dropout + Linear | 10 |

基础卷积单元负责提取边缘、纹理等低层特征；InceptionA/B/C/D/E 模块通过多条不同尺寸卷积分支并行提取特征，再在通道维拼接，在保持表达能力的同时控制参数量。模块中大量使用 1×1 卷积进行降维，减少后续 3×3、5×5 卷积的计算量，同时实现跨通道信息融合。

模型总参数量为 21,806,058，其中可训练参数只有末端分类层的 20,490 个，约占全部参数的 0.094%。冻结骨干后，反向传播只需要更新分类头，显存占用和计算量都明显降低。

### 2. 训练过程与测试结果

训练子集有 7500 张图像，测试子集有 1250 张图像，训练 8 个 epoch 共用时 527.48 秒。各 epoch 的测试损失和准确率如表 6-2 所示。

**表 6-2 Inception-v3 各 epoch 的测试损失与准确率**

| Epoch | 测试损失 | 测试准确率 |
|---:|---:|---:|
| 1 | 0.5899 | 80.24% |
| 2 | 0.4991 | 82.72% |
| 3 | 0.4569 | 83.76% |
| 4 | 0.4518 | 83.20% |
| 5 | 0.4292 | 83.68% |
| 6 | 0.4155 | 85.20% |
| 7 | 0.4000 | 85.44% |
| 8 | 0.4027 | 86.16% |

第 1 个 epoch 的测试准确率为 80.24%，测试损失为 0.5899；到第 8 个 epoch，测试准确率达到 86.16%，测试损失为 0.4027；最高测试准确率为 86.16%（第 8 个 epoch）。

![Inception-v3 测试损失与准确率曲线](images/loss_acc.png)

*图 6-1 Inception-v3 的测试损失与测试准确率曲线*

从表 6-2 和图 6-1 可以看出，测试损失整体下降，准确率整体上升并在后期趋于稳定。第 1 个 epoch 的准确率就达到 80.24%，说明在 ImageNet 上预训练的卷积骨干已经提取到了较为通用的图像特征，即使输入被放大到 299×299 并转换为三通道灰度图，这些特征仍然对 Fashion-MNIST 的服装分类有效。随着训练进行，分类头逐渐适应新任务，准确率继续提高，但后期增幅明显减小，最终稳定在 86.16% 左右。

由于只训练末端分类层，模型的可训练参数很少，训练速度较快，8 个 epoch 在 RTX4060 上用时约 527 秒。这种“特征提取式”迁移学习适合数据量小、算力有限的场景，但也存在上限：冻结的卷积特征主要来自 ImageNet，不能针对服装图像的细粒度差异进行调整。

实验调试中还发现，若在调用 `summary` 前不切换到 eval 模式，或者在冻结骨干时让 BatchNorm 层继续以 train 模式更新统计量，测试准确率会明显下降（本次实验中曾出现约 80% 的结果）；保持 BN 统计量稳定后，最终准确率提升到 86.16%。这说明冻结骨干不仅是把 `requires_grad` 设为 `False`，还需要正确处理 BatchNorm 的训练/评估模式。

### 3. 混淆矩阵与类别分析

![Inception-v3 混淆矩阵](images/confusion_matrix.png)

*图 6-2 Inception-v3 在测试子集上的混淆矩阵*

混淆矩阵的对角线元素占主导，说明多数类别都能被正确分类。各类别的准确率见表 6-3。

**表 6-3 Inception-v3 各类别的分类准确率**

| 数字 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 类别 | T-shirt | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |
| 准确率 | 78.22% | 96.55% | 76.43% | 86.82% | 83.58% | 94.70% | 64.93% | 90.18% | 96.83% | 95.24% |

误差主要集中在 T-shirt（0）与 Shirt（6）、Pullover（2）与 Coat（4）等外观相近的类别之间。其中 Shirt（6）的准确率最低，仅为 64.93%，常被误分为 Coat、T-shirt 和 Dress；Pullover（2）的准确率也较低，为 76.43%。这些类别在低分辨率灰度图像中轮廓、袖长和纹理都比较接近，容易出现混淆。由于卷积骨干被冻结，分类头只能利用固定的 ImageNet 特征，无法针对 Fashion-MNIST 的细粒度差异调整底层特征，这也是部分近似类别误判的原因之一。

### 4. 样本预测结果

![Inception-v3 样本预测](images/sample_predictions.png)

*图 6-3 Inception-v3 的 8 个测试样本预测结果（True 为真实类别，Pred 为预测类别）*

图 6-3 给出了 8 个测试样本的真实类别和预测类别。可以看到，大多数样本的预测类别与真实类别一致；对于外观相近的服装，预测结果可能落在相邻类别上，这与混淆矩阵反映的规律一致。由于 Fashion-MNIST 图像本身只有 28×28，放大到 299×299 后细节有限，某些样本即便由人观察也存在一定歧义。

### 5. 迁移学习效果分析

本次实验采用冻结预训练骨干、仅训练分类头的特征提取式迁移学习策略：

- **预训练特征的作用**：Inception-v3 在 ImageNet 上学习到的边缘、纹理和形状特征具有较好的通用性，第 1 个 epoch 就取得了 80.24% 的准确率，说明预训练特征具有较好的可迁移性。
- **小样本适应性**：训练集只使用了原始训练集的 1/8，模型仍能达到 86.16% 的准确率，说明预训练特征在数据不足时能够提供有效的先验。
- **计算效率**：可训练参数仅 20,490 个，训练 8 个 epoch 用时约 527 秒，显存占用低，适合在 RTX4060 这类消费级 GPU 上完成。
- **局限性**：由于冻结了卷积骨干，特征表达能力受限于预训练权重；如果需要进一步提升精度，可以放开部分高层卷积层做小学习率微调，或对输入图像采用更合适的预处理（如保留灰度信息、调整归一化方式），也可以使用数据增强。

总体来看，实验验证了预训练特征在 Fashion-MNIST 这类小规模、低分辨率数据集上的迁移价值，也体现了特征提取式迁移学习“训练快、显存低、易实现”的特点。



## 四、实验总结与心得

通过本次实验，对 Inception-v3 的网络结构与迁移学习的实际应用有了更直观的认识。在结构层面，`summary` 输出展示了基础卷积模块与多分支 Inception 模块交替出现的设计思路，理解了 Inception 通过并联不同感受野的卷积分支、在增加网络宽度的同时控制参数量的设计理念，以及 1×1 卷积在降维和跨通道信息融合中的作用。

在训练层面，冻结预训练骨干、仅替换并训练分类头的做法，使模型在仅使用 1/8 数据、8 个 epoch 的条件下仍能快速收敛到较高准确率，验证了预训练特征在小样本分类任务中的迁移价值；同时也认识到，特征提取方式计算量小、稳定性高，但分类能力受限于冻结的骨干，若需进一步提升精度，可在显存充足时放开部分高层卷积层做小学习率微调。实验将 Inception 结构理论与迁移学习操作结合，加深了对卷积特征提取、参数冻结与模型评估流程的理解，为后续更复杂的视觉任务打下基础。
