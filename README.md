# Flowers102 Classification (PyTorch)

基于 PyTorch 的 Oxford Flowers102 花卉图像分类项目：对比了从零训练的 SmallCNN 与 ImageNet 预训练的 ResNet18（迁移学习），并附带单张图片推理、ONNX 导出校验和 FastAPI 推理服务。

## 数据集

- **Oxford 102 Flowers**（`torchvision.datasets.Flowers102`），共 102 类
- 官方划分：训练集 1020 张 / 验证集 1020 张 / 测试集 6149 张
- 数据由 `torchvision` 自动下载到 `./flower_data`（已加入 `.gitignore`，不随仓库提交）

## 方法

| 模型 | 说明 |
|---|---|
| SmallCNN | 4 层卷积块（Conv-BN-ReLU-MaxPool）+ 全局平均池化 + Dropout + 全连接，从零训练 |
| ResNet18 | ImageNet 预训练权重，冻结骨干网络，仅训练替换后的 102 类分类头 |

训练细节：

- 输入尺寸 224×224，ImageNet 均值/方差归一化
- 训练增强：RandomResizedCrop、RandomHorizontalFlip、RandomRotation(15°)、ColorJitter
- 优化器 AdamW（weight_decay=1e-4），初始学习率 1e-3
- 验证集 Macro-F1 早停（patience=7），保存验证集最优权重
- 固定随机种子 42

## 结果（测试集，ResNet18 最优权重）

| 指标 | 数值 |
|---|---|
| Accuracy | 78.86% |
| Macro-F1 | 77.65% |

- ResNet18 验证集最佳 Macro-F1：0.8177（第 20 个 epoch）
- SmallCNN 验证集最佳 Macro-F1：0.2741（第 19 个 epoch）

> 注：Flowers102 训练集仅有 1020 张（每类 10 张），冻结骨干只训练分类头能达到约 79% 测试集准确率；SmallCNN 从零训练明显欠拟合，仅作为基线对照。

## 项目结构

```
flower-recognition/
├── flowers102_classification.ipynb   # 完整实验：数据处理、训练、评估、导出、推理服务
├── requirements.txt
├── .gitignore
└── README.md
```

Notebook 运行后会在本地生成以下内容（均不提交到 Git）：

```
flower_data/                  # Flowers102 数据集
outputs/
├── checkpoints/              # *.pth 最优权重、模型包、元数据
├── figures/                  # 混淆矩阵等图片
├── app.py                    # FastAPI 推理服务（由 Notebook 第 14 节生成）
└── flowers102_resnet18.onnx  # ONNX 模型
```

## 快速开始

```bash
# 1. 安装依赖（建议使用虚拟环境或 conda）
pip install -r requirements.txt

# 2. 启动 Jupyter 并按顺序运行 flowers102_classification.ipynb
jupyter notebook flowers102_classification.ipynb
```

Notebook 分节说明：

1. 环境与配置（超参数、路径、随机种子）
2. 下载数据集与基础检查
3. 标签分布与样本可视化
4. 图像变换与 DataLoader
5. SmallCNN 与 ResNet18 模型定义
6. 训练/验证循环与早停
7. 训练两个模型
8. 训练曲线与验证集对比
9. 测试集最终评估（Accuracy / Macro-F1 / 分类报告）
10. 混淆矩阵与错分样本分析
11. 单张图片推理（Top-5）
12. 保存模型包与推理配置（权重 + 类别名 + 预处理参数）
13. ONNX 导出与数值一致性校验
14–19. FastAPI 推理服务：`/predict` 上传图片返回 Top-k 类别与概率

## 说明

- 模型权重、ONNX 文件和数据集体积较大，**不包含在本仓库中**，按上面步骤运行 Notebook 即可重新生成。
- 测试集只在模型确定后评估一次，调参依据验证集。
- 运行环境：PyTorch 2.11.0 + CUDA，Python 3.x。
