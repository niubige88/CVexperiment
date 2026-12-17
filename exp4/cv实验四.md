# 实验四：基于多层感知机的 MNIST 手写数字识别

#### 202410315001 陈俊

> **文件说明**
> 本实验的代码在 `test4.py` 文件中，
> 实验数据为 `data/MNIST` 文件夹中的 MNIST 手写数字数据集，
> 实验运行结果和可视化图像保存在 `images` 文件夹中。

## 一、实验目的

掌握使用 PyTorch 构建、训练和评估多层感知机（MLP）的基本流程，理解全连接层、激活函数、交叉熵损失和优化器的作用；通过在 MNIST 手写数字数据集上对比基础 MLP 与引入 BatchNorm、GELU、Dropout 的改进 MLP，掌握模型结构设计、训练过程监控、GPU 加速和结果可视化分析方法，理解优化器、网络深度、归一化和正则化对分类性能的影响。

**实验环境**：Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），conda 环境 `cvexp`，Python 3.10.22，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124，CUDA 12.4 运行时，NumPy 2.2.5，Matplotlib 3.10.9。

## 二、实验内容

### 1. 导入必要库

- `torch`：PyTorch 核心库，提供张量运算与 GPU 加速
- `torch.nn`：神经网络模块，包含线性层、BatchNorm、Dropout 等
- `torch.nn.functional`：函数式接口，提供 ReLU、GELU、交叉熵等
- `torch.optim`：优化器模块，提供 SGD、Adam 等
- `torchvision.datasets`、`torchvision.transforms`：MNIST 数据集加载与预处理
- `matplotlib.pyplot`、`seaborn`、`sklearn.metrics`：训练曲线、混淆矩阵与结果可视化
- `numpy`、`json`、`os`、`time`：数值计算、结果保存与计时

```python
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix
import seaborn as sns
```

### 2. 设置设备与超参数

```python
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')
print(f'cuda是否可用: {torch.cuda.is_available()}')

batch_size = 2048
```

将批次大小设为 2048，可以充分利用 GPU 的并行计算能力，减少小批量带来的训练循环开销。固定随机种子并开启 cuDNN 确定性模式，保证结果可复现。

### 3. 加载 MNIST 数据集

```python
transform = transforms.Compose([transforms.ToTensor()])

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True, transform=transform),
    batch_size=batch_size, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, transform=transform),
    batch_size=batch_size, shuffle=False)
```

MNIST 训练集包含 60000 张 28×28 的灰度手写数字图像，测试集包含 10000 张。`ToTensor()` 将像素值归一化到 [0, 1]，同时把图像转换为 `(1, 28, 28)` 的张量。训练集使用 `shuffle=True` 打乱顺序，测试集使用 `shuffle=False` 保持固定顺序，便于统计混淆矩阵。

### 4. 构建基础 MLP

基础模型只有两个全连接层：784→128→10，隐藏层使用 ReLU 激活函数。

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        a1 = self.l1(x)
        x1 = F.relu(a1)
        a2 = self.l2(x1)
        return a2
```

基础模型参数量为 101770，其中 `l1` 有 784×128+128=100480 个参数，`l2` 有 128×10+10=1290 个参数。

### 5. 构建改进 MLP

改进模型加深为 784→256→128→64→10 四层全连接网络，每个隐藏层后使用 BatchNorm 归一化、GELU 激活和 Dropout 正则化。

```python
class MLP_Improve(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.fc4 = nn.Linear(64, 10)
        self.drop = nn.Dropout(0.3)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.drop(x)
        x = self.act(self.bn2(self.fc2(x)))
        x = self.drop(x)
        x = self.act(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x
```

改进模型参数量为 243658，约为基础模型的 2.39 倍。BatchNorm 对每个批次的激活值做标准化，能够缓解内部协变量偏移、加快收敛并允许更大的学习率；GELU 比 ReLU 更平滑，在零点附近具有非零梯度；Dropout 在训练时随机丢弃 30% 的隐藏单元，降低过拟合风险。

### 6. 训练与评估

两个模型均使用交叉熵损失。基础模型使用 SGD（学习率 0.01）训练 10 个 epoch；改进模型使用 Adam（学习率 1e-3）训练 20 个 epoch。每个 epoch 训练结束后切换到 `model.eval()`，在 `torch.no_grad()` 下计算测试损失和准确率。

```python
def train_and_evaluate(model, optimizer, epochs, name):
    test_loss_list, test_acc_list = [], []
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x = x.view(x.shape[0], -1).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = F.cross_entropy(output, y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        test_loss = 0.0
        with torch.no_grad():
            for batch_idx, (x, y) in enumerate(test_loader):
                x = x.view(x.shape[0], -1).to(device)
                y = y.to(device)
                output = model(x)
                test_loss += F.cross_entropy(output, y).item()
                pred = output.max(1, keepdim=True)[1]
                correct += pred.eq(y.view_as(pred)).sum().item()
        test_loss = test_loss / (batch_idx + 1)
        acc = correct / len(test_loader.dataset)
        test_loss_list.append(test_loss)
        test_acc_list.append(acc)
        print(f'[{name}] epoch:{epoch:2d}, loss:{test_loss:.4f}, acc:{acc:.4f}')
    return test_loss_list, test_acc_list, model
```

训练完成后，分别绘制两个模型的测试损失曲线和准确率曲线，并计算改进模型在测试集上的混淆矩阵，同时抽取 8 个错分样本进行可视化。

```python
plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.plot(range(1, len(basic_loss) + 1), basic_loss, 'o-', label='Basic MLP')
plt.plot(range(1, len(improved_loss) + 1), improved_loss, 's-', label='Improved MLP')
plt.title('Test Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, len(basic_acc) + 1), basic_acc, 'o-', label='Basic MLP')
plt.plot(range(1, len(improved_acc) + 1), improved_acc, 's-', label='Improved MLP')
plt.title('Test Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('images/loss_acc_compare.png', dpi=200)
```

## 三、实验结果与分析

### 1. 训练过程与测试结果

基础 MLP 的训练日志如表 4-1 所示，10 个 epoch 的测试准确率从 19.94% 上升到 75.74%，测试损失从 2.2392 下降到 1.4286，且在第 10 个 epoch 时曲线仍未收敛。

**表 4-1 基础 MLP 的训练结果**

| Epoch | 测试损失 | 测试准确率 |
|---:|---:|---:|
| 1 | 2.2392 | 0.1994 |
| 2 | 2.1761 | 0.3555 |
| 3 | 2.1048 | 0.5047 |
| 4 | 2.0242 | 0.6048 |
| 5 | 1.9348 | 0.6696 |
| 6 | 1.8379 | 0.7024 |
| 7 | 1.7360 | 0.7239 |
| 8 | 1.6319 | 0.7369 |
| 9 | 1.5285 | 0.7479 |
| 10 | 1.4286 | 0.7574 |

改进 MLP 的训练日志如表 4-2 所示，第 1 个 epoch 的测试准确率就达到 91.48%，随后稳定上升，第 20 个 epoch 达到 98.40%，测试损失下降到 0.0564。

**表 4-2 改进 MLP 的训练结果**

| Epoch | 测试损失 | 测试准确率 |
|---:|---:|---:|
| 1 | 0.7048 | 0.9148 |
| 2 | 0.2981 | 0.9447 |
| 3 | 0.1852 | 0.9594 |
| 4 | 0.1361 | 0.9669 |
| 5 | 0.1070 | 0.9723 |
| 6 | 0.0936 | 0.9739 |
| 7 | 0.0828 | 0.9774 |
| 8 | 0.0766 | 0.9780 |
| 9 | 0.0701 | 0.9805 |
| 10 | 0.0657 | 0.9807 |
| 11 | 0.0640 | 0.9798 |
| 12 | 0.0621 | 0.9807 |
| 13 | 0.0615 | 0.9815 |
| 14 | 0.0582 | 0.9834 |
| 15 | 0.0539 | 0.9830 |
| 16 | 0.0559 | 0.9828 |
| 17 | 0.0565 | 0.9833 |
| 18 | 0.0576 | 0.9822 |
| 19 | 0.0567 | 0.9820 |
| 20 | 0.0564 | 0.9840 |

两个模型的最终结果对比见表 4-3。

**表 4-3 两个模型的最终性能对比**

| 模型 | 优化器 | 训练轮数 | 参数量 | 最终测试损失 | 最终测试准确率 | 训练用时 |
|---|---|---:|---:|---:|---:|---:|
| 基础 MLP | SGD，lr=0.01 | 10 | 101770 | 1.4286 | 75.74% | 35.71 s |
| 改进 MLP | Adam，lr=1e-3 | 20 | 243658 | 0.0564 | 98.40% | 72.93 s |

![基础 MLP 与改进 MLP 的损失和准确率曲线](images/loss_acc_compare.png)

*图 4-1 基础 MLP 与改进 MLP 的测试损失、准确率对比*

从图 4-1 可以看到：基础 MLP 的损失曲线下降缓慢、准确率曲线仍处于上升阶段，说明在 SGD 学习率 0.01 且只训练 10 轮的条件下模型明显欠拟合；改进 MLP 的损失在第 5 轮左右就降到 0.1 以下，准确率在 10 轮后稳定在 98% 左右。最终准确率从 75.74% 提升到 98.40%，提升 22.66 个百分点。

需要指出的是，该对比并不是严格的控制变量实验：基础模型与改进模型在**网络深度、激活函数、归一化、正则化、优化器和训练轮数**上都不相同。因此，22.66 个百分点的提升是多种改进共同作用的结果，不能简单归因于某一个组件。基础模型在第 10 轮时损失仍在明显下降，若能延长训练轮数或改用 Adam，其准确率也会显著提高；改进模型的优势更多体现在收敛速度、稳定性和最终精度上。

### 2. 混淆矩阵与错分分析

改进模型在 10000 张测试图像上的混淆矩阵如图 4-2 所示，各类别的分类准确率见表 4-4。

![改进 MLP 的混淆矩阵](images/confusion_matrix_improved.png)

*图 4-2 改进 MLP 在测试集上的混淆矩阵*

**表 4-4 改进 MLP 各类别的分类准确率**

| 数字 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 准确率 | 99.18% | 99.30% | 98.35% | 98.61% | 98.47% | 98.21% | 98.02% | 98.15% | 97.84% | 97.72% |

混淆矩阵对角线上的数值明显大于其他位置，说明模型对大多数类别都能正确分类。各类别中，数字 1、0 的准确率最高，分别为 99.30% 和 99.18%；数字 9、8、6 的准确率相对较低，分别为 97.72%、97.84% 和 98.02%。从混淆矩阵中可以看到一些典型误判：

- 真实标签为 5 的样本中有 7 个被预测为 3；
- 真实标签为 4 的样本中有 8 个被预测为 9；
- 真实标签为 7 的样本中有 9 个被预测为 2；
- 真实标签为 9 的样本中有 7 个被预测为 7；
- 真实标签为 3 的样本中有 4 个被预测为 8。

这些误判主要来自字形本身相似或书写潦草，例如 3 与 8、5 与 3、4 与 9、7 与 2、9 与 7。图 4-3 给出了 8 个错分样本的可视化结果，可以直观看到这些样本的笔画确实存在歧义。

![改进 MLP 的错分样本](images/misclassified_examples.png)

*图 4-3 改进 MLP 的 8 个错分样本（True 为真实标签，Pred 为预测标签）*

例如，图 4-3 中第一行第一个样本的真实标签是 3，但笔画闭合且上下弯曲，外观更接近 8；第一行第四个样本的真实标签是 9，但上部闭合、下部弯曲，模型预测为 8；第二行第三个样本的真实标签是 2，但顶部横折、底部弯曲，外形接近 7。这些样本即使由人观察也存在一定歧义，说明模型的误差主要来自数据本身的类别边界模糊，而不是明显的训练失败。

### 3. 结果分析

- **BatchNorm 的作用**：对每一层的激活值做标准化，使各层输入分布更稳定，训练损失下降更快，第 1 个 epoch 的准确率就达到 91.48%。
- **GELU 的作用**：相比 ReLU 更平滑，在零点附近保留梯度，缓解了神经元“死亡”问题，训练过程更稳定。
- **Dropout 的作用**：训练时随机丢弃 30% 的隐藏单元，相当于训练多个子网络的集成，能够降低过拟合风险；测试时关闭 Dropout，使用全部神经元进行预测。
- **Adam 的作用**：自适应学习率减少了手工调参的负担，使模型在 20 个 epoch 内稳定收敛。
- **网络深度的作用**：784→256→128→64→10 的四层结构比 784→128→10 的两层结构具有更强的特征表达能力和非线性拟合能力。
- **欠拟合问题**：基础模型使用 SGD 且只训练 10 轮，测试损失仍在 1.4 左右，准确率曲线尚未收敛，说明其性能低主要是训练不充分，而非模型容量不足。

## 四、实验总结与心得

通过本次实验，掌握了使用 PyTorch 搭建、训练和评估多层感知机的完整流程，包括数据加载、张量展平、前向传播、交叉熵损失、反向传播、参数更新和测试评估。通过对比基础 MLP 与改进 MLP，直观感受到网络深度、优化器、BatchNorm、GELU 和 Dropout 对训练速度与分类精度的影响，也认识到深度学习中“结构—优化—训练预算”之间相互关联，做对比实验时应尽量控制变量，避免把多种改进的效果混在一起。

在工程实践方面，学会了使用 `torch.cuda` 检测 GPU、将模型和数据搬到 GPU 上训练、用固定随机种子保证可复现性，以及用 Matplotlib、Seaborn 和 scikit-learn 绘制损失/准确率曲线、混淆矩阵和错分样本。混淆矩阵和错分样本可视化比单一的准确率更能揭示模型的行为：准确率只能给出整体性能，而混淆矩阵能够指出哪些类别容易混淆，错分样本则帮助判断错误是来自模型能力不足还是样本本身的歧义。这些分析方法为后续卷积神经网络实验和更复杂的视觉任务打下了基础。
