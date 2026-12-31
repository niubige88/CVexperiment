# -*- coding: utf-8 -*-
"""实验八：基于自编码器的 MNIST 图像重建
运行环境：conda 环境 cvexp（PyTorch + CUDA）。
按参考代码实现 784-128-64-128-784 的全连接自编码器，
使用 MSE 损失和 Adam 优化器训练 20 个 epoch，
并保存训练损失曲线、重建结果、测试集误差和潜在空间可视化。
"""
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

# 固定随机种子，保证结果可复现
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


#%% 定义自编码器模型
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 编码层：784 -> 128 -> 64
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码层：64 -> 128 -> 784
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()  # 输出像素值在 0 到 1 之间
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


#%% 实例化模型，定义损失函数和优化器
model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

#%% 载入 MNIST 数据集
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

print(f'训练集: {len(train_dataset)}, 测试集: {len(test_dataset)}')

total_params = sum(p.numel() for p in model.parameters())
encoder_params = sum(p.numel() for p in model.encoder.parameters())
decoder_params = sum(p.numel() for p in model.decoder.parameters())
print(f'总参数量: {total_params:,} (encoder {encoder_params:,}, decoder {decoder_params:,})')

#%% 训练模型
num_epochs = 20
train_losses = []
start = time.time()

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    num_samples = 0
    for inputs, _ in train_loader:
        inputs = inputs.to(device).view(inputs.size(0), -1)  # 展平图片

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        num_samples += inputs.size(0)

    epoch_loss = running_loss / num_samples
    train_losses.append(epoch_loss)
    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.6f}')

elapsed = time.time() - start
print(f'训练用时: {elapsed:.2f} s')

#%% 在测试集上计算重建误差
model.eval()
test_sse = 0.0
test_count = 0
per_class_sse = torch.zeros(10, dtype=torch.float64)
per_class_count = torch.zeros(10, dtype=torch.float64)

with torch.no_grad():
    for inputs, labels in test_loader:
        flat = inputs.to(device).view(inputs.size(0), -1)
        outputs = model(flat)
        err = (outputs - flat) ** 2
        per_sample_mse = err.mean(dim=1).cpu().double()
        test_sse += per_sample_mse.sum().item()
        test_count += inputs.size(0)
        for c in range(10):
            mask = labels == c
            per_class_sse[c] += per_sample_mse[mask].sum().item()
            per_class_count[c] += mask.sum().item()

test_mse = test_sse / test_count
test_psnr = 10 * np.log10(1.0 / test_mse)
per_class_mse = {str(c): round(float(per_class_sse[c] / per_class_count[c]), 6)
                 for c in range(10)}
print(f'测试集 MSE: {test_mse:.6f}, PSNR: {test_psnr:.2f} dB')

#%% 训练损失曲线
plt.figure(figsize=(9, 4.5))
plt.plot(range(1, num_epochs + 1), train_losses, 'o-', linewidth=1.8)
plt.title('Training Loss of Autoencoder')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.xticks(range(1, num_epochs + 1))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/loss_curve.png', dpi=200)
plt.close()

#%% 每个数字取一个测试样本进行重建可视化
labels_np = test_dataset.targets.numpy()
sample_images = []
sample_labels = []
for c in range(10):
    idx = int(np.where(labels_np == c)[0][0])
    img, _ = test_dataset[idx]
    sample_images.append(img)
    sample_labels.append(c)
sample_images = torch.stack(sample_images)  # (10, 1, 28, 28)

with torch.no_grad():
    flat = sample_images.view(10, -1).to(device)
    recon = model(flat).cpu().view(10, 28, 28)

fig, axes = plt.subplots(2, 10, figsize=(16, 4))
for i in range(10):
    axes[0, i].imshow(sample_images[i].squeeze(0).numpy(), cmap='gray')
    axes[0, i].set_title(f'Digit {sample_labels[i]}', fontsize=10)
    axes[0, i].axis('off')
    axes[1, i].imshow(recon[i].numpy(), cmap='gray')
    axes[1, i].axis('off')
axes[0, 0].text(-0.15, 0.5, 'Original', transform=axes[0, 0].transAxes,
                rotation=90, va='center', ha='right', fontsize=11)
axes[1, 0].text(-0.15, 0.5, 'Reconstructed', transform=axes[1, 0].transAxes,
                rotation=90, va='center', ha='right', fontsize=11)
plt.suptitle('MNIST Reconstruction: Original (top) vs Reconstructed (bottom)', fontsize=13)
plt.tight_layout()
plt.savefig('images/reconstruction.png', dpi=200)
plt.close()

#%% 对 2000 张测试图像的 64 维编码做 t-SNE 可视化
model.eval()
n_show = 2000
with torch.no_grad():
    test_inputs = test_dataset.data[:n_show].unsqueeze(1).float() / 255.0
    test_labels = test_dataset.targets[:n_show].numpy()
    latents = model.encoder(test_inputs.view(n_show, -1).to(device)).cpu().numpy()

tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
tsne_result = tsne.fit_transform(latents)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=test_labels,
                      cmap='tab10', s=6, alpha=0.7)
plt.colorbar(scatter, ticks=range(10), label='Digit')
plt.title('t-SNE Visualization of 64-D Latent Codes')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.tight_layout()
plt.savefig('images/latent_tsne.png', dpi=200)
plt.close()

#%% 保存实验统计结果
summary = {
    'device': str(device),
    'seed': SEED,
    'batch_size': 64,
    'epochs': num_epochs,
    'learning_rate': 1e-3,
    'optimizer': 'Adam',
    'loss_function': 'MSELoss',
    'train_size': len(train_dataset),
    'test_size': len(test_dataset),
    'input_dim': 784,
    'latent_dim': 64,
    'compression_ratio': round(64 / 784, 4),
    'total_params': int(total_params),
    'encoder_params': int(encoder_params),
    'decoder_params': int(decoder_params),
    'time_s': round(float(elapsed), 2),
    'train_losses': [round(float(v), 6) for v in train_losses],
    'final_train_loss': round(float(train_losses[-1]), 6),
    'test_mse': round(float(test_mse), 6),
    'test_psnr_db': round(float(test_psnr), 2),
    'per_class_mse': per_class_mse,
}
with open('images/exp8_summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print('====== 实验统计 ======')
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('实验完成，结果已保存至 images/ 目录。')
