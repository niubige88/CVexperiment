# 实验五：基于卷积神经网络的 MNIST 手写数字识别

#### 202410315001 陈俊

> **文件说明**
> 本实验的代码在 `test5.py` 文件中，
> 实验运行结果和可视化图像保存在 `images` 文件夹中。

## 一、实验目的

掌握卷积神经网络（CNN）的基本组成和工作原理，理解卷积层、池化层、激活函数和全连接层的作用；以经典 LeNet-5 结构为基础，在 MNIST 手写数字数据集上完成 CNN 的构建、训练、测试和特征图可视化，理解局部感受野、权值共享、下采样和层次化特征提取的思想，并通过与实验四多层感知机的对比，体会卷积结构在图像任务中的优势。

**实验环境**：Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），conda 环境 `cvexp`，Python 3.10.22，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124，CUDA 12.4 运行时，NumPy 2.2.5，Matplotlib 3.10.9。

## 二、实验内容

### 1. 导入必要库

- `torch`、`torch.nn`、`torch.nn.functional`：PyTorch 核心库、网络层和函数式接口
- `torch.optim`：优化器，本实验使用 Adam
- `torchvision.datasets`、`torchvision.transforms`：MNIST 数据加载与预处理
- `matplotlib.pyplot`、`seaborn`、`sklearn.metrics`：训练曲线、特征图、混淆矩阵可视化
- `numpy`、`json`、`os`、`time`：数值计算、结果保存与计时

```python
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
```

### 2. 加载数据

```python
batch_size = 512
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True)

testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=False)
```

训练集共 60000 张，测试集共 10000 张，图像尺寸均为 28×28。`ToTensor()` 将像素值归一化到 [0, 1]，并转换为形状为 `(1, 28, 28)` 的张量。

### 3. 构建卷积神经网络

网络采用 LeNet-5 风格：两个卷积层、两个平均池化层和三个全连接层。卷积层使用 5×5 卷积核，第一层使用 padding=2 保持特征图尺寸，第二层不使用 padding。激活函数使用 Sigmoid，池化使用平均池化。

```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.clf = nn.Linear(84, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = self.conv2(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)

        x = torch.flatten(x, start_dim=1)

        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        x = self.clf(x)
        return x
```

各层的输出尺寸和参数量见表 5-1。模型总参数量为 61706，远少于实验四改进 MLP 的 243658 个参数。

**表 5-1 CNN 各层输出尺寸与参数量**

| 层 | 操作 | 输入尺寸 | 输出尺寸 | 参数量 |
|---|---|---|---:|---:|
| 输入 | — | — | 1×28×28 | 0 |
| Conv1 | 6 个 5×5 卷积核，padding=2 | 1×28×28 | 6×28×28 | 156 |
| AvgPool1 | 2×2 平均池化，stride=2 | 6×28×28 | 6×14×14 | 0 |
| Conv2 | 16 个 5×5 卷积核，无 padding | 6×14×14 | 16×10×10 | 2416 |
| AvgPool2 | 2×2 平均池化，stride=2 | 16×10×10 | 16×5×5 | 0 |
| Flatten | 展平 | 16×5×5 | 400 | 0 |
| FC1 | 400→120 | 400 | 120 | 48120 |
| FC2 | 120→84 | 120 | 84 | 10164 |
| FC3（clf） | 84→10 | 84 | 10 | 850 |
| 合计 | — | — | — | **61706** |

> 注：卷积层参数量按“输入通道数×输出通道数×卷积核大小×卷积核大小 + 输出通道数（偏置）”计算；全连接层参数量按“输入维度×输出维度 + 输出维度（偏置）”计算。

### 4. 训练与测试

使用 Adam 优化器，学习率设为 0.01，训练 30 个 epoch，损失函数为交叉熵损失。每个 epoch 训练结束后在测试集上计算平均损失和准确率，并记录到列表中。

```python
model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
epochs = 30
accs, losses = [], []

for epoch in range(epochs):
    model.train()
    for batch_idx, (x, y) in enumerate(trainloader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct_num = 0
    total_test_loss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_test_loss += F.cross_entropy(out, y).item()
            pred = out.max(dim=1, keepdim=True)[1]
            correct_num += pred.eq(y.view_as(pred)).sum().item()

    test_acc = correct_num / len(testloader.dataset)
    avg_test_loss = total_test_loss / (batch_idx + 1)
    accs.append(test_acc)
    losses.append(avg_test_loss)
    print(f'epoch:{epoch}, loss:{avg_test_loss:.4f}, acc:{test_acc:.4f}')
```

训练结束后，绘制测试损失与准确率曲线，并计算混淆矩阵：

```python
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(losses)
plt.title('Test Loss Change')
plt.xlabel('Epoch')
plt.ylabel('Loss Value')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(accs)
plt.title('Test Accuracy Change')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True)
plt.tight_layout()
plt.savefig('images/loss_acc_result.png', dpi=200)
```

### 5. 特征图可视化

为了观察卷积层学习到的特征，取测试集前 5 个样本，分别提取第一层卷积（6 个通道）和第二层卷积（16 个通道）的激活图，并对其通道求和显示：

```python
model_cpu = model.cpu()
x, _ = next(iter(testloader))
with torch.no_grad():
    f_map1 = torch.sigmoid(model_cpu.conv1(x))
    f_map2 = torch.sigmoid(model_cpu.conv2(f_map1))

fig, axes = plt.subplots(3, 5, figsize=(12, 8))
for i in range(5):
    axes[0, i].imshow(x[i].sum(axis=0), cmap='gray')
    axes[1, i].imshow(f_map1[i].sum(axis=0), cmap='gray')
    axes[2, i].imshow(f_map2[i].sum(axis=0), cmap='gray')
```

此外，还单独可视化了一个样本在 Conv1 的 6 个通道和 Conv2 的 16 个通道上的激活图，以便观察不同卷积核的响应差异。

## 三、实验结果与分析

### 1. 训练结果

训练 30 个 epoch 共耗时约 110.18 秒，最终测试损失为 0.0517，最终测试准确率为 98.51%，最高测试准确率为 98.71%（第 27 个 epoch）。各 epoch 的测试损失和准确率见表 5-2。

**表 5-2 CNN 各 epoch 的测试损失与准确率**

| Epoch | 测试损失 | 测试准确率 | Epoch | 测试损失 | 测试准确率 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.3014 | 11.35% | 16 | 0.0561 | 98.24% |
| 2 | 2.3010 | 11.35% | 17 | 0.0465 | 98.60% |
| 3 | 2.3012 | 11.35% | 18 | 0.0517 | 98.25% |
| 4 | 2.3013 | 11.35% | 19 | 0.0518 | 98.47% |
| 5 | 2.0552 | 28.91% | 20 | 0.0476 | 98.58% |
| 6 | 0.3638 | 88.78% | 21 | 0.0506 | 98.48% |
| 7 | 0.1471 | 95.74% | 22 | 0.0489 | 98.59% |
| 8 | 0.1247 | 96.50% | 23 | 0.0515 | 98.41% |
| 9 | 0.0867 | 97.51% | 24 | 0.0571 | 98.30% |
| 10 | 0.0821 | 97.41% | 25 | 0.0489 | 98.63% |
| 11 | 0.0701 | 97.94% | 26 | 0.0525 | 98.40% |
| 12 | 0.0708 | 97.82% | 27 | 0.0451 | 98.71% |
| 13 | 0.0638 | 98.17% | 28 | 0.0474 | 98.55% |
| 14 | 0.0553 | 98.33% | 29 | 0.0518 | 98.53% |
| 15 | 0.0581 | 98.22% | 30 | 0.0517 | 98.51% |

![CNN 测试损失与准确率曲线](images/loss_acc_result.png)

*图 5-1 CNN 的测试损失与测试准确率曲线*

从图 5-1 和表 5-2 可以看到，训练初期出现了明显的停滞：第 1–4 个 epoch 的损失一直停留在 2.301 左右，准确率停留在 11.35%。11.35% 接近 10 类问题中“全部预测为同一类”时的准确率（约 10%），说明此时模型输出发生了饱和，所有样本被分到同一类。第 5 个 epoch 损失开始下降，第 6 个 epoch 准确率迅速上升到 88.78%，之后进入正常收敛阶段，最终稳定在 98.5% 左右。

这一现象与网络使用 Sigmoid 激活函数、Adam 学习率取 0.01 有关：Sigmoid 在输入绝对值较大时梯度接近 0，容易饱和；Adam 的初始学习率相对较大，可能导致部分神经元进入饱和区，需要若干轮训练才能跳出。实际训练中可以通过降低学习率（如 1e-3）、使用 ReLU 类激活函数、采用更好的参数初始化（如 Xavier/Kaiming 初始化）或使用学习率预热来避免这种初始停滞。

### 2. 特征图分析

图 5-2 给出了 5 个测试样本的输入图像、Conv1 特征图和 Conv2 特征图（各通道求和后显示）。

![CNN 特征图](images/feature_result.png)

*图 5-2 输入图像与两层卷积特征图（通道求和显示）*

从图 5-2 可以看出：

- Conv1 特征图的分辨率仍为 28×28，保留了较多输入图像的轮廓和笔画细节，主要响应边缘、笔画方向等低层特征。
- Conv2 特征图经过两次下采样后分辨率降为 10×10，图像更粗糙，但数字的整体形状和关键结构仍然可辨认，说明网络正在从低层边缘特征向更高层的形状特征过渡。
- 不同数字的激活强度分布不同，图 5-2 中的数字 7、2、1、0、4 的轮廓在 Conv1 中都很明显，说明卷积核能够对局部笔画结构产生选择性响应。

图 5-3 进一步给出了单个样本在 Conv1 的 6 个通道和 Conv2 的 16 个通道上的激活图。

![单样本逐通道特征图](images/feature_maps_channels.png)

*图 5-3 单样本在 Conv1（6 通道）和 Conv2（16 通道）上的逐通道特征图*

从图 5-3 可以看到，不同卷积核学习到了不同的响应模式：有的通道对白色笔画（亮区）响应强，有的通道对黑色背景（暗区）响应强，即不同卷积核具有不同的边缘极性和方向选择性；Conv2 的通道则主要响应数字的局部结构组合，且空间分辨率更低。这正是卷积神经网络“局部感受野 + 权值共享 + 层次化特征提取”的直观体现。

### 3. 混淆矩阵与分类性能

CNN 在测试集上的混淆矩阵如图 5-4 所示，各类别准确率见表 5-3。

![CNN 混淆矩阵](images/confusion_matrix.png)

*图 5-4 CNN 在测试集上的混淆矩阵*

**表 5-3 CNN 各类别的分类准确率**

| 数字 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 准确率 | 99.29% | 99.38% | 98.64% | 98.71% | 98.68% | 98.65% | 97.49% | 97.76% | 98.56% | 97.82% |

从表 5-3 和图 5-4 可以看出：

- 数字 1、0 的准确率最高，分别为 99.38% 和 99.29%，这两类字形简单、类内差异小。
- 数字 6、7、9 的准确率相对较低，分别为 97.49%、97.76% 和 97.82%。
- 典型误判包括：真实标签为 6 的样本中有 8 个被预测为 5，真实标签为 7 的样本中有 8 个被预测为 2，真实标签为 9 的样本中有 6 个被预测为 4，真实标签为 5 的样本中有 5 个被预测为 3。这些类别在字形上存在局部相似性（如 6 与 5 的下部圆弧、7 与 2 的上部折线、9 与 4 的竖线结构），容易产生混淆。

### 4. 与多层感知机的对比

实验四改进 MLP 与本次 CNN 的结果对比见表 5-4。

**表 5-4 MLP 与 CNN 的对比**

| 模型 | 参数量 | 训练轮数 | 最终测试准确率 | 最佳测试准确率 |
|---|---:|---:|---:|---:|
| 实验四改进 MLP（784→256→128→64→10） | 243658 | 20 | 98.40% | 98.40% |
| 实验五 CNN（LeNet-5 风格） | 61706 | 30 | 98.51% | 98.71% |

CNN 的参数量约为改进 MLP 的 1/4，却取得了略高的准确率，说明卷积结构在图像任务中具有更高的参数效率。原因在于：

- **局部感受野**：卷积核只连接局部区域，更符合图像的空间局部相关性；
- **权值共享**：同一个卷积核在整幅图像上滑动，大幅减少了参数数量，同时使特征具有平移不变性；
- **池化下采样**：逐步降低特征图分辨率，扩大后续层的感受野，同时增强对小幅平移的鲁棒性；
- **层次化特征**：浅层提取边缘/笔画，深层组合成更抽象的形状特征。

需要说明的是，两个实验的训练轮数、激活函数、优化器和正则化策略并不完全相同，因此该对比只能作为结构层面的参考，不能严格量化卷积结构带来的全部增益。

### 5. 训练稳定性分析

本次训练最值得注意的问题是前 4 个 epoch 的停滞。结合损失和准确率曲线可以判断，模型并非没有学习能力，而是陷入了 Sigmoid 饱和区：此时隐藏层输出接近 0 或 1，梯度极小，参数更新缓慢；一旦某个 epoch 的参数更新使神经元跳出饱和区，损失便迅速下降。该现象说明：

- Sigmoid 激活对初始化和学习率较敏感，深层网络中容易出现梯度消失或饱和；
- 较大的学习率虽然能加快收敛，但也可能使训练初期不稳定；
- 实际应用中应优先考虑 ReLU/GELU 等非饱和激活函数，并配合较小的学习率、BatchNorm 或合理的初始化；
- 训练过程中应观察损失曲线，若连续多个 epoch 损失不变，应检查是否出现饱和、学习率过大或数据/标签问题。

## 四、实验总结与心得

通过本次实验，掌握了卷积神经网络的基本结构和使用 PyTorch 实现 CNN 的完整流程，理解了卷积层、池化层、激活函数和全连接层在特征提取与分类中的作用。通过特征图可视化，直观看到了浅层卷积核提取边缘和笔画、深层特征图逐步抽象为形状的过程，加深了对“局部感受野、权值共享、下采样、层次化特征”等概念的理解。

在模型对比方面，CNN 用约 6.2 万个参数取得了与 24 万参数 MLP 相当甚至略好的分类效果，说明卷积结构非常适合处理图像这种具有空间局部相关性的数据。与此同时，本次实验也暴露出 Sigmoid 激活和大学习率带来的训练不稳定问题，前 4 个 epoch 的准确率停留在 11.35%，直到第 6 个 epoch 才快速上升。通过分析损失曲线和网络结构，理解了饱和、梯度消失与学习率之间的关系，也认识到在实验中对训练过程进行监控和诊断的重要性。

后续可以从以下方向改进：将 Sigmoid 替换为 ReLU/GELU，加入 BatchNorm，使用更小的初始学习率或学习率调度策略，尝试数据增强和更深的卷积网络，并对比不同激活函数、池化方式和正则化方法对训练稳定性和测试精度的影响。
