# 实验八：基于自编码器的 MNIST 图像重建

#### 202410315001 陈俊

> **文件说明**
> 本实验的代码在 `test8.py` 文件中（参考代码见 `实验八参考代码.pdf`），
> 实验运行结果和可视化图像保存在 `images` 文件夹中。

## 一、实验目的

理解自编码器（Autoencoder）的基本结构和无监督学习思想，掌握编码器、解码器和瓶颈层的设计方法；基于全连接神经网络构建 784→128→64→128→784 的自编码器，在 MNIST 手写数字数据集上以重建误差为优化目标进行训练，学习图像的低维潜在表示；通过重建结果、训练损失曲线、测试集 MSE/PSNR 和潜在空间可视化，分析自编码器的数据压缩能力、重建质量与特征学习效果。

**实验环境**：Windows 11，NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），conda 环境 `cvexp`，Python 3.10.22，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124，CUDA 12.4 运行时，NumPy 2.2.5，Matplotlib 3.10.9，scikit-learn 1.7.1。

## 二、实验内容

本实验在参考代码的基础上做了以下调整：将模型和数据迁移到 GPU 训练；按 epoch 统计整个训练集的加权平均 MSE（参考代码打印的是每个 epoch 最后一个 batch 的损失）；增加测试集 MSE、PSNR 和各类别 MSE 的定量评价；除参考代码的训练图像重建可视化外，还从测试集每个数字类别中选取一个样本进行重建对比，并额外对 64 维潜在编码做 t-SNE 可视化。网络结构、损失函数、优化器、batch size 和训练轮数均与参考代码一致。

### 1. 导入必要库

- `torch`、`torch.nn`、`torch.optim`：PyTorch 框架、网络层和优化器
- `torchvision.datasets`、`torchvision.transforms`：MNIST 数据集加载与转换为张量
- `torch.utils.data.DataLoader`：Mini-batch 数据加载
- `matplotlib.pyplot`：损失曲线、重建图和潜在空间可视化
- `numpy`、`json`、`os`、`time`：数值计算、结果保存与计时
- `sklearn.manifold.TSNE`：潜在空间的 t-SNE 降维可视化

```python
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
```

### 2. 定义自编码器模型

自编码器由编码器和解码器两部分组成。编码器将 28×28=784 维的图像逐步压缩为 128 维和 64 维的潜在表示，解码器再把 64 维潜在向量还原为 784 维图像。编码器使用 ReLU 激活，解码器最后一层使用 Sigmoid 激活，使输出像素值落在 [0, 1] 区间，与输入图像的取值范围一致。

```python
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 编码层
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码层
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()  # 输出在 0 到 1 之间，适合像素值
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
```

网络采用“瓶颈”结构，中间 64 维层的维度远小于输入 784 维，模型必须把手写数字的主要形状信息压缩到 64 个数值中，再从中恢复图像。整个网络共 218192 个参数，其中编码器 108736 个、解码器 109456 个。

### 3. 设置损失函数与优化器

自编码器的目标是使重建图像尽量接近输入图像，因此使用均方误差（MSE）作为损失函数，优化器使用 Adam，学习率设为 1e-3。

```python
model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
```

### 4. 加载 MNIST 数据集

使用 `ToTensor()` 将 28×28 灰度图像转换为取值在 [0, 1] 的张量。训练集 60000 张用于训练，测试集 10000 张用于评估重建质量。训练集使用 `shuffle=True` 打乱顺序，测试集使用 `shuffle=False` 保证结果可复现。

```python
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
```

### 5. 训练模型

训练 20 个 epoch，batch size 为 64。每个 batch 先将图像展平为 784 维向量，再送入自编码器，以重建结果为输出、原始输入为目标计算 MSE 损失并反向传播。每个 epoch 结束后按样本数加权累计整个 epoch 的平均损失。

```python
num_epochs = 20
train_losses = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    num_samples = 0
    for inputs, _ in train_loader:
        inputs = inputs.to(device).view(inputs.size(0), -1)

        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        num_samples += inputs.size(0)

    epoch_loss = running_loss / num_samples
    train_losses.append(epoch_loss)
    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.6f}')
```

### 6. 测试集评估与可视化

训练结束后切换到 `model.eval()`，在 `torch.no_grad()` 下计算测试集上每个样本的平均 MSE，并换算为 PSNR：

```python
model.eval()
test_sse, test_count = 0.0, 0
with torch.no_grad():
    for inputs, labels in test_loader:
        flat = inputs.to(device).view(inputs.size(0), -1)
        outputs = model(flat)
        per_sample_mse = ((outputs - flat) ** 2).mean(dim=1).cpu()
        test_sse += per_sample_mse.sum().item()
        test_count += inputs.size(0)

test_mse = test_sse / test_count
test_psnr = 10 * np.log10(1.0 / test_mse)
```

重建可视化从测试集中为数字 0–9 各取一张图像，同时展示原图与重建图。此外，还提取 2000 张测试图像经过编码器得到的 64 维潜在向量，使用 t-SNE 降维到二维并按真实数字标签着色。

## 三、实验结果与分析

### 1. 模型结构与参数量

**表 8-1 自编码器的网络结构与参数量**

| 模块 | 层 | 输入→输出 | 参数量 |
|---|---|---|---:|
| Encoder | Linear + ReLU | 784→128 | 100480 |
| Encoder | Linear + ReLU | 128→64 | 8256 |
| Decoder | Linear + ReLU | 64→128 | 8320 |
| Decoder | Linear + Sigmoid | 128→784 | 101136 |
| 合计 | — | — | **218192** |

其中编码器参数量为 108736，解码器参数量为 109456。输入 784 维，瓶颈层 64 维，潜在表示维度约为输入的 8.16%，相当于约 12.25 倍的维度压缩。

### 2. 训练过程与损失分析

训练 20 个 epoch 共耗时 94.77 秒。每个 epoch 的训练集平均 MSE 损失如表 8-2 所示。

**表 8-2 训练损失随 epoch 的变化**

| Epoch | MSE Loss | Epoch | MSE Loss |
|---:|---:|---:|---:|
| 1 | 0.037706 | 11 | 0.006299 |
| 2 | 0.016404 | 12 | 0.006072 |
| 3 | 0.012673 | 13 | 0.005886 |
| 4 | 0.010613 | 14 | 0.005715 |
| 5 | 0.009258 | 15 | 0.005570 |
| 6 | 0.008365 | 16 | 0.005446 |
| 7 | 0.007743 | 17 | 0.005326 |
| 8 | 0.007241 | 18 | 0.005239 |
| 9 | 0.006871 | 19 | 0.005154 |
| 10 | 0.006566 | 20 | 0.005078 |

![训练损失曲线](images/loss_curve.png)

*图 8-1 自编码器训练损失曲线*

从表 8-2 和图 8-1 可以看出，训练损失从第 1 个 epoch 的 0.037706 快速下降到第 5 个 epoch 的 0.009258，前 5 个 epoch 就完成了约 75% 的损失下降；此后下降速度逐渐变慢，第 20 个 epoch 降至 0.005078，相比初始损失下降约 86.5%。曲线呈典型的“先快后慢”收敛趋势，说明模型在前期迅速学习到数字的基本轮廓和亮度分布，后期主要对细节进行微调。若继续增加训练轮数，损失仍可能进一步缓慢下降，但收益已经比较有限。

### 3. 重建效果分析

测试集上的定量指标如表 8-3 所示。

**表 8-3 测试集重建指标**

| 指标 | 数值 |
|---|---:|
| 测试集 MSE | 0.004997 |
| 测试集 PSNR | 23.01 dB |
| 测试样本数 | 10000 |
| 潜在表示维度 | 64 |
| 维度压缩比 | 8.16% |
| 训练用时 | 94.77 s |

测试集 MSE 为 0.004997，与第 20 个 epoch 的训练损失 0.005078 非常接近，没有出现明显的过拟合；对应的 PSNR 为 23.01 dB，重建图像与原始图像在像素级别上较为接近。

![MNIST 重建结果](images/reconstruction.png)

*图 8-2 数字 0–9 各取一个测试样本的原图（上）与重建图（下）*

从图 8-2 可以看到，自编码器能够恢复数字的主要轮廓、粗细和整体形状，重建结果与原图在肉眼上非常相似。例如数字 1 的细长竖线、数字 0 的闭合圆环、数字 7 的折线结构都得到了较好的还原。但重建图像也存在一定程度的边缘模糊和细节平滑：部分尖锐的笔画端点变得圆滑，细小的笔画宽度变化有所丢失。这是 64 维瓶颈压缩、全连接结构和 MSE 损失共同作用的结果——MSE 倾向于输出像素的平均值，因此会平滑高频细节。

为了进一步观察不同数字的重建难度，表 8-4 给出了测试集上每个数字类别的平均 MSE。

**表 8-4 各类别的测试集平均 MSE**

| 数字 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MSE | 0.005454 | 0.001545 | 0.006844 | 0.005528 | 0.005163 | 0.005979 | 0.005346 | 0.003759 | 0.006973 | 0.004004 |

从表 8-4 可以看出：

- 数字 1 的重建误差最低（0.001545），因为其笔画结构最简单，主要是较细的竖直笔画，形状变化少。
- 数字 8 和 2 的重建误差最高（分别为 0.006973 和 0.006844），这两类数字包含较多曲线、闭合区域和笔画宽度变化，在 64 维瓶颈中更容易丢失细节。
- 数字 7 和 9 的误差也相对较低（分别为 0.003759 和 0.004004），说明形状较简单或较稳定的类别更容易重建。
- 各类别误差的差异说明，重建质量与数字本身的形状复杂度和类内书写差异有关；平均值不能完全反映个别复杂样本的重建质量。

### 4. 潜在空间分析

![64 维潜在编码的 t-SNE 可视化](images/latent_tsne.png)

*图 8-3 2000 张测试图像的 64 维潜在编码 t-SNE 可视化（颜色为真实数字标签）*

为了判断编码器是否学到了有意义的低维表示，本实验对 2000 张测试图像的 64 维编码使用 t-SNE 降维到二维并按数字标签着色，结果如图 8-3 所示。可以看到：

- 同一数字的样本在潜在空间中大体聚集成簇，例如数字 1、7、0、6 等都有较明显的聚集区域，说明编码器在没有使用标签的情况下，仍然学到了与数字类别相关的结构信息。
- 不同数字的簇之间存在一定分离，但并非完全分开，例如部分 4 与 9、3 与 8、5 与 6 的样本在边界区域有重叠。这与 MNIST 中某些数字书写风格相近、重建目标只要求保留重建所需信息而不要求类别可分有关。
- 潜在空间可视化表明，自编码器的瓶颈层可以作为一种无监督特征提取器；其学到的表示对后续分类或其他下游任务可能有用，但仅用重建损失训练的表示并不一定能达到监督学习特征的类别区分度。

### 5. 压缩能力与局限性分析

- **压缩能力**：输入 784 维，瓶颈层只有 64 维，潜在表示是输入的 8.16%，理论上可以看作约 12.25 倍的有损压缩。解码器仅凭 64 个数值就能大致恢复数字的主要形状，说明 MNIST 图像存在较强的低维结构。
- **重建局限**：全连接自编码器将图像展平处理，忽略了像素之间的空间局部相关性，参数量也相对较大；MSE 损失会产生偏平滑的重建结果，细小笔画和边缘容易模糊。
- **训练目标局限**：模型只被要求重建输入，没有使用类别标签，因此潜在空间的类别区分能力有限；t-SNE 中出现的类别簇是重建目标下的副产品，而不是显式监督的结果。
- **改进方向**：可以使用卷积自编码器保留空间结构并减少参数；使用去噪自编码器提高鲁棒性；使用变分自编码器（VAE）学习更规整的潜在分布；或使用感知损失、SSIM 损失等替代 MSE 以改善细节。还可以通过更深的编码器、更大的瓶颈层或加入分类辅助损失来提升潜在表示的质量。

## 四、实验总结与心得

通过本次实验，掌握了自编码器的基本结构和训练流程，理解了编码器—瓶颈层—解码器的数据压缩与重建原理。自编码器不需要类别标签，仅以输入本身作为监督目标，通过最小化重建误差来学习数据的低维表示，是一种典型的无监督学习方法。

实验结果表明，784→128→64→128→784 的全连接自编码器在 MNIST 上能够取得较低的重建误差（测试 MSE 0.004997，PSNR 23.01 dB），重建图像能够较好地保留数字的轮廓和主要笔画。同时，t-SNE 可视化显示潜在空间中同类数字呈现一定的聚集现象，说明瓶颈层学到了与数字形状相关的结构信息。

实验中也观察到全连接结构和 MSE 损失的局限：重建结果边缘略显模糊，形状复杂的数字误差较大，潜在空间的类别区分能力也有限。后续可以通过卷积自编码器、去噪自编码器或变分自编码器等方法进一步改进。本次实验加深了对无监督表示学习、数据压缩和神经网络重建任务的理解，为后续学习更复杂的生成模型和自监督视觉任务打下了基础。
