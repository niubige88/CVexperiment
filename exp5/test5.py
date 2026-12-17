# -*- coding: utf-8 -*-
"""实验五：基于卷积神经网络的 MNIST 手写数字识别
运行环境：conda 环境 cvexp（PyTorch + CUDA）。
在经典 LeNet-5 结构基础上使用 Sigmoid 激活和平均池化，
完成训练并保存损失/准确率曲线、特征图和混淆矩阵。
"""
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

# 固定随机种子
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')
print(f'cuda是否可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

os.makedirs('images', exist_ok=True)

batch_size = 512

trainloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=True)

testloader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, download=True,
                   transform=transforms.Compose([transforms.ToTensor()])),
    batch_size=batch_size, shuffle=False)

print('训练集数据尺寸：', trainloader.dataset.data.shape)
print('测试集数据尺寸：', testloader.dataset.data.shape)


class Net(nn.Module):
    """LeNet-5 风格的卷积神经网络：2 个卷积层 + 2 个平均池化 + 3 个全连接层。"""
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.clf = nn.Linear(84, 10)

    def forward(self, x):
        # 第一层卷积 + 激活 + 平均池化
        x = self.conv1(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        # 第二层卷积 + 激活 + 平均池化
        x = self.conv2(x)
        x = torch.sigmoid(x)
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        # 展平，保留 batch 维度
        x = torch.flatten(x, start_dim=1)
        # 全连接部分
        x = self.fc1(x)
        x = torch.sigmoid(x)
        x = self.fc2(x)
        x = torch.sigmoid(x)
        x = self.clf(x)
        return x


model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
epochs = 30
accs, losses = [], []
start = time.time()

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

elapsed = time.time() - start
print(f'训练用时: {elapsed:.2f} s')

# 损失与准确率曲线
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
plt.close()

# 混淆矩阵与各类别准确率
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for x, y in testloader:
        x = x.to(device)
        out = model(x)
        preds = out.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.numpy())
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[str(i) for i in range(10)],
            yticklabels=[str(i) for i in range(10)])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix of CNN')
plt.tight_layout()
plt.savefig('images/confusion_matrix.png', dpi=200)
plt.close()

per_class_acc = {}
for i in range(10):
    total = cm[i].sum()
    per_class_acc[str(i)] = round(float(cm[i, i] / total), 4) if total else 0.0

# 逐层特征图（取测试集前 5 个样本，对各通道求和显示）
model_cpu = model.cpu()
x, _ = next(iter(testloader))
with torch.no_grad():
    f_map1 = torch.sigmoid(model_cpu.conv1(x))
    f_map2 = torch.sigmoid(model_cpu.conv2(f_map1))

sample_num = 5
origin_img = x[:sample_num].numpy()
fm1 = f_map1[:sample_num].numpy()
fm2 = f_map2[:sample_num].numpy()

fig, axes = plt.subplots(3, sample_num, figsize=(12, 8))
for i in range(sample_num):
    axes[0, i].imshow(origin_img[i].sum(axis=0), cmap='gray')
    axes[1, i].imshow(fm1[i].sum(axis=0), cmap='gray')
    axes[2, i].imshow(fm2[i].sum(axis=0), cmap='gray')
    for r in range(3):
        axes[r, i].axis('off')
axes[0, 0].set_title('Input', loc='left')
axes[1, 0].set_title('Conv1 feature maps', loc='left')
axes[2, 0].set_title('Conv2 feature maps', loc='left')
plt.tight_layout()
plt.savefig('images/feature_result.png', dpi=200)
plt.close()

# 单样本的逐通道特征图（Conv1 的 6 个通道 + Conv2 的 16 个通道）
with torch.no_grad():
    f1 = torch.sigmoid(model_cpu.conv1(x[:1]))
    f2 = torch.sigmoid(model_cpu.conv2(f1))
fig = plt.figure(figsize=(16, 6))
gs = fig.add_gridspec(3, 8)
for i in range(6):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(f1[0, i].numpy(), cmap='gray')
    ax.set_title(f'C1-{i}', fontsize=9)
    ax.axis('off')
for i in range(16):
    ax = fig.add_subplot(gs[1 + i // 8, i % 8])
    ax.imshow(f2[0, i].numpy(), cmap='gray')
    ax.set_title(f'C2-{i}', fontsize=9)
    ax.axis('off')
plt.suptitle('Single-sample feature maps: Conv1 (6 channels) and Conv2 (16 channels)')
plt.tight_layout()
plt.savefig('images/feature_maps_channels.png', dpi=200)
plt.close()

summary = {
    'device': str(device),
    'batch_size': batch_size,
    'lr': 1e-2,
    'epochs': epochs,
    'final_loss': round(float(losses[-1]), 4),
    'final_acc': round(float(accs[-1]), 4),
    'best_acc': round(float(max(accs)), 4),
    'best_epoch': int(np.argmax(accs) + 1),
    'time_s': round(float(elapsed), 2),
    'loss_list': [round(float(v), 4) for v in losses],
    'acc_list': [round(float(v), 4) for v in accs],
    'per_class_acc': per_class_acc,
}
with open('images/exp5_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print('损失准确率曲线保存 images/loss_acc_result.png')
print('特征图保存 images/feature_result.png 和 images/feature_maps_channels.png')
print(json.dumps({k: v for k, v in summary.items()
                  if k not in ('loss_list', 'acc_list')},
                 ensure_ascii=False, indent=2))
