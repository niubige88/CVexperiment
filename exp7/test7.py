# -*- coding: utf-8 -*-
"""实验七：ResNet-18 残差网络与迁移学习
运行环境：conda 环境 cvexp（PyTorch + CUDA）。
（1）加载 ImageNet 预训练 ResNet-18，在 Fashion-MNIST 的 1/5 子集上训练并测试，
     绘制损失/准确率曲线和混淆矩阵；
（2）在 1/10 子集上对比“使用预训练权重”和“不使用预训练权重”的训练过程。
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
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')
print(f'cuda是否可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

os.makedirs('images', exist_ok=True)

# ResNet-18 的标准输入为 224×224 三通道图像
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)


def make_loaders(n, seed=42):
    """按 1/n 的比例随机抽取训练集和测试集。"""
    rng = np.random.default_rng(seed)
    train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
    test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)
    train_loader = torch.utils.data.DataLoader(
        Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(
        Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def build_model(use_pretrained=True, seed=SEED):
    """构建 ResNet-18 并替换末端分类层。"""
    torch.manual_seed(seed)
    weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)


def train_model(use_pretrained, lr, n, name, save_summary=False):
    """训练一个 ResNet-18 并返回训练日志、最终预测和模型。"""
    train_loader, test_loader = make_loaders(n)
    model = build_model(use_pretrained)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n===== {name} =====')
    print(f'lr={lr}, n=1/{n}, 训练样本={len(train_loader.dataset)}, '
          f'测试样本={len(test_loader.dataset)}')
    print(f'总参数量={total_params:,}, 可训练参数量={trainable_params:,}')

    if save_summary:
        with open('images/resnet18_summary.txt', 'w', encoding='utf-8') as f:
            with redirect_stdout(f):
                summary(model, input_size=(3, 224, 224))

    accs, losses = [], []
    start = time.time()
    for epoch in range(epochs):
        model.train()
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
        print(f'Epoch [{epoch + 1}/{epochs}] train_loss: {train_loss:.4f}  '
              f'test_loss: {avg_loss:.4f}  Acc: {acc:.4f}')

    elapsed = time.time() - start
    print(f'{name} 训练用时: {elapsed:.2f} s, 最终准确率: {accs[-1]:.4f}')

    # 释放显存，避免多个模型同时驻留 GPU
    del model, optimizer
    torch.cuda.empty_cache()

    return {
        'name': name,
        'use_pretrained': use_pretrained,
        'lr': lr,
        'n': n,
        'train_size': len(train_loader.dataset),
        'test_size': len(test_loader.dataset),
        'total_params': int(total_params),
        'trainable_params': int(trainable_params),
        'accs': accs,
        'losses': losses,
        'preds': all_preds,
        'labels': all_labels,
        'time_s': elapsed,
    }


# ========== 1. 预训练 ResNet-18 在 1/5 子集上的主实验 ==========
main_result = train_model(use_pretrained=True, lr=1e-5, n=5,
                          name='预训练 ResNet-18（1/5 数据）',
                          save_summary=True)

# 主实验曲线
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), main_result['losses'], 'o-')
plt.title('Test Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), main_result['accs'], 's-')
plt.title('Test Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/main_loss_acc.png', dpi=200)
plt.close()

# 主实验混淆矩阵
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
plt.close()

# ========== 2. 迁移学习对比（1/10 数据） ==========
no_pretrain = train_model(use_pretrained=False, lr=1e-3, n=10,
                          name='无预训练权重 ResNet-18（1/10 数据）')
pretrain = train_model(use_pretrained=True, lr=1e-4, n=10,
                       name='有预训练权重 ResNet-18（1/10 数据）')

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), pretrain['losses'], 'o-', color='red',
         label='With Pretrained Weights')
plt.plot(range(1, epochs + 1), no_pretrain['losses'], 's-', color='green',
         label='Without Pretrained Weights')
plt.title('Test Loss Curve Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), pretrain['accs'], 'o-', color='red',
         label='With Pretrained Weights')
plt.plot(range(1, epochs + 1), no_pretrain['accs'], 's-', color='green',
         label='Without Pretrained Weights')
plt.title('Test Accuracy Curve Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/transfer_comparison.png', dpi=200)
plt.close()

# ========== 3. 结果保存 ==========
def pack(result):
    return {
        'name': result['name'],
        'use_pretrained': result['use_pretrained'],
        'lr': result['lr'],
        'n': result['n'],
        'train_size': result['train_size'],
        'test_size': result['test_size'],
        'total_params': result['total_params'],
        'trainable_params': result['trainable_params'],
        'final_loss': round(float(result['losses'][-1]), 4),
        'final_acc': round(float(result['accs'][-1]), 4),
        'best_acc': round(float(max(result['accs'])), 4),
        'best_epoch': int(np.argmax(result['accs']) + 1),
        'time_s': round(float(result['time_s']), 2),
        'loss_list': [round(float(v), 4) for v in result['losses']],
        'acc_list': [round(float(v), 4) for v in result['accs']],
    }

summary_dict = {
    'device': str(device),
    'batch_size': batch_size,
    'epochs': epochs,
    'main': pack(main_result),
    'comparison': {
        'pretrained': pack(pretrain),
        'no_pretrained': pack(no_pretrain),
    },
}
with open('images/exp7_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary_dict, f, ensure_ascii=False, indent=2)

print('\n实验完成，结果已保存至 images/ 目录。')
print(json.dumps(summary_dict, ensure_ascii=False, indent=2))
