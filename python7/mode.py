# -*- coding: utf-8 -*-
"""
第10次实验完整代码：CNN进阶分析 (已修复Bug)
包含：优化器对比、学习率对比、特征可视化、混淆矩阵
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np

# 尝试导入 seaborn 和 sklearn，如果失败则给出提示
try:
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    HAS_ADVANCED_LIBS = True
except ImportError:
    print("警告: 未检测到 seaborn 或 sklearn。混淆矩阵功能将受限。")
    print("请在终端运行: pip install seaborn scikit-learn")
    HAS_ADVANCED_LIBS = False

import os

# 设置随机种子以保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 1. 环境检查与数据加载 ==========================================
print("=== 1. 环境与数据加载 ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 加载 MNIST 数据集
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 划分训练集和验证集 (50000/10000)
train_size, val_size = 50000, 10000
train_subset, val_subset = random_split(train_dataset, [train_size, val_size])

train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=1000, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 2. 定义 SimpleCNN 模型 ==========================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.fc1 = nn.Linear(20 * 4 * 4, 50)
        self.fc2 = nn.Linear(50, 10)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 20 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 3. 封装训练函数 (用于对比实验) =================================
def train_model(model, optimizer_name="SGD", lr=0.01, epochs=10):
    """
    训练模型并返回历史记录
    """
    print(f"\n--- 开始训练: 优化器={optimizer_name}, LR={lr} ---")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # 选择优化器
    if optimizer_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=lr)
    elif optimizer_name == "Momentum":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError("Unsupported optimizer")

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }

    for epoch in range(epochs):
        # --- 训练阶段 ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()

        # 计算训练指标
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct_train / total_train

        # --- 验证阶段 (BUG FIX HERE) ---
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                # 修复前: inputs, targets = inputs.to(device)
                # 修复后: 必须同时移动 inputs 和 targets
                inputs, targets = inputs.to(device), targets.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

                _, predicted = outputs.max(1)
                total_val += targets.size(0)
                correct_val += predicted.eq(targets).sum().item()

        val_loss = val_loss / len(val_loader)
        val_acc = 100. * correct_val / total_val

        # 保存历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    return history

# 4. 执行任务 1 & 2：优化器对比 ================================
print("\n=== 4. 任务 1 & 2：优化器对比实验 ===")
optimizers = ["SGD", "Momentum", "Adam"]
results = {}

# 为了演示速度，这里设置 epochs=5。正式作业建议设为 10-20
EPOCHS_FOR_OPTIM = 5

for opt in optimizers:
    model = SimpleCNN() # 每次循环重置模型
    history = train_model(model, optimizer_name=opt, lr=0.01, epochs=EPOCHS_FOR_OPTIM)
    results[opt] = history

# 绘制优化器对比图
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
for opt in optimizers:
    plt.plot(results[opt]['val_acc'], label=f'{opt}')
plt.title('验证集准确率对比 (不同优化器)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()

plt.subplot(1, 2, 2)
for opt in optimizers:
    plt.plot(results[opt]['val_loss'], label=f'{opt}')
plt.title('验证集 Loss 对比 (不同优化器)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 5. 执行任务 3：学习率对比 (以 Adam 为例) =====================
print("\n=== 5. 任务 3：学习率对比实验 ===")
lrs = [0.1, 0.01, 0.001]
lr_results = {}

for lr in lrs:
    model = SimpleCNN()
    history = train_model(model, optimizer_name="Adam", lr=lr, epochs=EPOCHS_FOR_OPTIM)
    lr_results[lr] = history

# 绘制学习率对比图
plt.figure(figsize=(10, 5))
for lr in lrs:
    plt.plot(lr_results[lr]['train_loss'], label=f'LR={lr}')
plt.title('训练 Loss 对比 (不同学习率, Adam)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 6. 执行任务 4：卷积核可视化 ================================
def visualize_kernels(model, title="卷积核可视化"):
    kernels = model.conv1.weight.cpu().detach()
    # kernels shape: [10, 1, 5, 5]
    plt.figure(figsize=(10, 3))
    plt.suptitle(title)
    for i in range(min(10, kernels.shape[0])):
        plt.subplot(2, 5, i+1)
        plt.imshow(kernels[i, 0], cmap='gray')
        plt.axis('off')
        plt.title(f'K{i+1}')
    plt.tight_layout()
    plt.show()

# 加载一个训练好的模型用于可视化 (这里用刚才训练的最后一个 Adam 模型)
print("\n=== 6. 任务 4：卷积核可视化 ===")
visualize_kernels(model, "训练后的第一层卷积核 (Adam)")

# 7. 执行任务 5：Feature Map 可视化 ==========================
def visualize_feature_maps(model, image, title="Feature Maps"):
    model.eval()
    with torch.no_grad():
        # 获取 conv1 的输出 (relu之后，pool之前)
        x = torch.relu(model.conv1(image))
        feature_maps = x.cpu().squeeze() # shape: [10, 24, 24]

        plt.figure(figsize=(12, 4))
        plt.suptitle(title)
        for i in range(min(10, feature_maps.shape[0])):
            plt.subplot(2, 5, i+1)
            plt.imshow(feature_maps[i], cmap='gray')
            plt.axis('off')
            plt.title(f'FM {i+1}')
        plt.tight_layout()
        plt.show()

print("\n=== 7. 任务 5：Feature Map 可视化 ===")
dataiter = iter(test_loader)
images, labels = next(dataiter)
images = images[:1].to(device) # 取一张图
visualize_feature_maps(model, images, "第一层 Feature Maps")

# 8. 执行任务 6：错误分类样本分析 ============================
def show_misclassified(model, test_loader, num_samples=8):
    model.eval()
    misclassified = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            incorrect = pred != target

            if incorrect.any():
                # 找到所有错误的索引
                incorrect_indices = torch.where(incorrect)[0]
                for idx in incorrect_indices:
                    if len(misclassified) >= num_samples:
                        break
                    misclassified.append((
                        data[idx].cpu(),
                        target[idx].cpu().item(),
                        pred[idx].cpu().item()
                    ))
            if len(misclassified) >= num_samples:
                break

    # 绘图
    if not misclassified:
        print("模型太完美了，没有找到错误样本！")
        return

    plt.figure(figsize=(12, 6))
    for i, (img, true_label, pred_label) in enumerate(misclassified):
        plt.subplot(2, 4, i+1)
        # 反归一化以便显示
        img = img * 0.3081 + 0.1307
        plt.imshow(img.squeeze(), cmap='gray')
        plt.axis('off')
        plt.title(f'True: {true_label}, Pred: {pred_label}', color='red')
    plt.suptitle('错误分类样本 (Misclassified Samples)')
    plt.tight_layout()
    plt.show()

print("\n=== 8. 任务 6：错误分类样本分析 ===")
show_misclassified(model, test_loader)

# 9. 执行任务 7：混淆矩阵 ===================================
def plot_confusion_matrix(model, test_loader):
    if not HAS_ADVANCED_LIBS:
        print("跳过混淆矩阵绘制：缺少 seaborn/sklearn 库。")
        return

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
    plt.title('混淆矩阵 (Confusion Matrix)')
    plt.xlabel('预测标签 (Predicted)')
    plt.ylabel('真实标签 (True)')
    plt.show()

    return cm

print("\n=== 9. 任务 7：混淆矩阵 ===")
plot_confusion_matrix(model, test_loader)

print("\n=== 实验全部完成 ===")