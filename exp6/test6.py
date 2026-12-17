# -*- coding: utf-8 -*-
"""实验六：Inception-v3 迁移学习实现 Fashion-MNIST 分类
运行环境：conda 环境 cvexp（PyTorch + CUDA）。
加载在 ImageNet 上预训练的 Inception-v3，冻结卷积骨干，仅训练末端分类头。
"""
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

# 固定随机种子
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

batch_size = 8
epochs = 8
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')
print(f'cuda是否可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

os.makedirs('images', exist_ok=True)

# ---------- 数据预处理 ----------
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

# 抽取 1/8 的数据，固定随机种子保证可复现
n = 8
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = torch.utils.data.DataLoader(
    Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(
    Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)

print(f'训练子集大小: {len(train_loader.dataset)}, 测试子集大小: {len(test_loader.dataset)}')

# ---------- 加载官方 Inception-v3 预训练模型 ----------
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.aux_logits = False
model.AuxLogits = None

for p in model.parameters():
    p.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.fc.parameters(), lr=3e-4)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'总参数量: {total_params:,}, 可训练参数量: {trainable_params:,}')

# 打印模型结构并同时保存到文件（eval 模式，避免随机输入污染 BN 统计量）
model.eval()
with open('images/model_summary.txt', 'w', encoding='utf-8') as f:
    with redirect_stdout(f):
        summary(model, input_size=(3, 299, 299))

# ---------- 训练与测试 ----------
def set_bn_eval(model):
    """冻结卷积骨干时，保持 BatchNorm 使用 ImageNet 上学习到的统计量。"""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


train_losses = []
accs, losses = [], []
start = time.time()

for epoch in range(epochs):
    model.train()
    set_bn_eval(model)
    running_loss = 0.0
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    train_loss = running_loss / (batch_idx + 1)
    train_losses.append(train_loss)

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
    print(f'epoch {epoch + 1}: train_loss={train_loss:.4f}, '
          f'test_loss={avg_loss:.4f}, acc={acc:.4f}')

elapsed = time.time() - start
print(f'训练用时: {elapsed:.2f} s')

# ---------- 曲线 ----------
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), losses, 'o-')
plt.title('Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), accs, 's-')
plt.title('Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/loss_acc.png', dpi=200)
plt.close()

# ---------- 混淆矩阵与样本预测 ----------
model.eval()
all_preds, all_labels = [], []
sample_images, sample_true, sample_pred = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        out = model(x)
        preds = out.argmax(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.numpy())
        if len(sample_images) < 8:
            for img, t, p in zip(x.cpu(), y, preds.cpu()):
                sample_images.append(img)
                sample_true.append(int(t.item()))
                sample_pred.append(int(p.item()))
                if len(sample_images) >= 8:
                    break

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[str(i) for i in range(10)],
            yticklabels=[str(i) for i in range(10)])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix (Fashion-MNIST subset)')
plt.tight_layout()
plt.savefig('images/confusion_matrix.png', dpi=200)
plt.close()

class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat[:len(sample_images)]):
    img = sample_images[i].numpy()
    img = img * np.array([0.229, 0.224, 0.225])[:, None, None] + \
          np.array([0.485, 0.456, 0.406])[:, None, None]
    img = np.clip(img, 0, 1).transpose(1, 2, 0)
    ax.imshow(img[:, :, 0], cmap='gray')
    ax.set_title(f'True: {class_names[sample_true[i]]}\nPred: {class_names[sample_pred[i]]}',
                 fontsize=8)
    ax.axis('off')
plt.tight_layout()
plt.savefig('images/sample_predictions.png', dpi=200)
plt.close()

# ---------- 结果保存 ----------
summary_dict = {
    'device': str(device),
    'batch_size': batch_size,
    'epochs': epochs,
    'train_subset': len(train_loader.dataset),
    'test_subset': len(test_loader.dataset),
    'total_params': int(total_params),
    'trainable_params': int(trainable_params),
    'final_loss': round(float(losses[-1]), 4),
    'final_acc': round(float(accs[-1]), 4),
    'best_acc': round(float(max(accs)), 4),
    'best_epoch': int(np.argmax(accs) + 1),
    'time_s': round(float(elapsed), 2),
    'train_loss_list': [round(float(v), 4) for v in train_losses],
    'loss_list': [round(float(v), 4) for v in losses],
    'acc_list': [round(float(v), 4) for v in accs],
    'confusion_matrix': cm.tolist(),
    'per_class_acc': {str(i): round(float(cm[i, i] / cm[i].sum()), 4)
                      for i in range(10)},
}
with open('images/exp6_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary_dict, f, ensure_ascii=False, indent=2)
print(json.dumps(summary_dict, ensure_ascii=False, indent=2))
print('训练完成，结果已保存至 images/ 目录。')
