# -*- coding: utf-8 -*-
"""实验四：基于多层感知机的 MNIST 手写数字识别
运行环境：conda 环境 cvexp（PyTorch + CUDA）。
本脚本依次训练基础 MLP 与改进 MLP（BatchNorm + GELU + Dropout），
保存测试损失/准确率曲线、混淆矩阵和错分样本可视化结果。
"""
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

# 固定随机种子，保证结果可复现
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')
print(f'cuda是否可用: {torch.cuda.is_available()}')
print(f'PyTorch 版本: {torch.__version__}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

os.makedirs('images', exist_ok=True)

# ------------------ 数据加载 ------------------
batch_size = 2048
transform = transforms.Compose([transforms.ToTensor()])

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=True, download=True, transform=transform),
    batch_size=batch_size, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('data', train=False, transform=transform),
    batch_size=batch_size, shuffle=False)


# ------------------ 模型定义 ------------------
class MLP(nn.Module):
    """基础两层全连接网络。"""
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def forward(self, x):
        a1 = self.l1(x)
        x1 = F.relu(a1)
        a2 = self.l2(x1)
        return a2


class MLP_Improve(nn.Module):
    """改进的多层感知机：BatchNorm + GELU + Dropout。"""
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


# ------------------ 训练与评估 ------------------
def train_and_evaluate(model, optimizer, epochs, name):
    """训练模型并返回每个 epoch 的测试损失与准确率。"""
    test_loss_list, test_acc_list = [], []
    start = time.time()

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

    elapsed = time.time() - start
    print(f'[{name}] 训练用时: {elapsed:.2f} s, 最终测试准确率: {test_acc_list[-1]:.4f}')
    return test_loss_list, test_acc_list, elapsed, model


# ================= 基础 MLP =================
print('\n===== 训练基础 MLP =====')
model_basic = MLP().to(device)
optimizer_basic = optim.SGD(model_basic.parameters(), lr=0.01)
basic_loss, basic_acc, basic_time, model_basic = train_and_evaluate(
    model_basic, optimizer_basic, epochs=10, name='基础MLP')

# ================= 改进 MLP =================
print('\n===== 训练改进 MLP =====')
model_improved = MLP_Improve().to(device)
optimizer_improved = optim.Adam(model_improved.parameters(), lr=1e-3)
improved_loss, improved_acc, improved_time, model_improved = train_and_evaluate(
    model_improved, optimizer_improved, epochs=20, name='改进MLP')

# ------------------ 曲线可视化 ------------------
epochs_basic = range(1, len(basic_loss) + 1)
epochs_improved = range(1, len(improved_loss) + 1)

plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.plot(epochs_basic, basic_loss, 'o-', label='Basic MLP')
plt.plot(epochs_improved, improved_loss, 's-', label='Improved MLP')
plt.title('Test Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_basic, basic_acc, 'o-', label='Basic MLP')
plt.plot(epochs_improved, improved_acc, 's-', label='Improved MLP')
plt.title('Test Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('images/loss_acc_compare.png', dpi=200)
plt.close()

# ------------------ 改进模型的混淆矩阵与错分样本 ------------------
model_improved.eval()
all_preds, all_labels = [], []
mis_images, mis_true, mis_pred = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        images = x.to(device)
        labels = y.to(device)
        output = model_improved(images.view(images.shape[0], -1))
        preds = output.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        wrong = (preds != labels)
        if len(mis_images) < 8:
            for img, t, p in zip(x[wrong.cpu()], labels[wrong], preds[wrong]):
                mis_images.append(img.squeeze().numpy())
                mis_true.append(int(t.item()))
                mis_pred.append(int(p.item()))
                if len(mis_images) >= 8:
                    break

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[str(i) for i in range(10)],
            yticklabels=[str(i) for i in range(10)])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix of Improved MLP')
plt.tight_layout()
plt.savefig('images/confusion_matrix_improved.png', dpi=200)
plt.close()

if mis_images:
    plt.figure(figsize=(12, 6))
    for i in range(len(mis_images)):
        plt.subplot(2, 4, i + 1)
        plt.imshow(mis_images[i], cmap='gray')
        plt.title(f'True:{mis_true[i]}  Pred:{mis_pred[i]}')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('images/misclassified_examples.png', dpi=200)
    plt.close()

# ------------------ 统计信息保存 ------------------
per_class_acc = {}
for i in range(10):
    total = cm[i].sum()
    per_class_acc[str(i)] = round(float(cm[i, i] / total), 4) if total else 0.0

summary = {
    'device': str(device),
    'batch_size': batch_size,
    'basic': {
        'epochs': len(basic_acc),
        'final_loss': round(float(basic_loss[-1]), 4),
        'final_acc': round(float(basic_acc[-1]), 4),
        'best_acc': round(float(max(basic_acc)), 4),
        'time_s': round(float(basic_time), 2),
        'loss_list': [round(float(v), 4) for v in basic_loss],
        'acc_list': [round(float(v), 4) for v in basic_acc],
    },
    'improved': {
        'epochs': len(improved_acc),
        'final_loss': round(float(improved_loss[-1]), 4),
        'final_acc': round(float(improved_acc[-1]), 4),
        'best_acc': round(float(max(improved_acc)), 4),
        'time_s': round(float(improved_time), 2),
        'loss_list': [round(float(v), 4) for v in improved_loss],
        'acc_list': [round(float(v), 4) for v in improved_acc],
    },
    'per_class_acc_improved': per_class_acc,
}
with open('images/exp4_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\n训练完成，结果已保存至 images/ 目录。')
print(json.dumps({k: v for k, v in summary.items()
                  if k in ('basic', 'improved', 'per_class_acc_improved')},
                 ensure_ascii=False, indent=2))
