# 花卉图片分类（Flowers102）—— 基于 PyTorch 的图像分类

使用公开的 **Oxford Flowers102** 数据集，构建 **102 类花卉图像分类**模型。项目对比了「从零训练的自定义 CNN（SmallCNN）」与「ImageNet 预训练的 ResNet18 迁移学习」两种方案：最终 **ResNet18 在测试集上达到 Accuracy 78.86%、Macro-F1 77.65%**，并附带了 ONNX 导出与 FastAPI 推理服务，覆盖从数据处理、训练、评估到部署的完整流程。

## 背景与目标

- **任务**：102 类花卉图像分类（监督学习）。
- **输入**：一张 RGB 花卉图片（统一缩放到 224×224）。
- **输出**：该图片所属花卉类别及 Top-k 概率。
- **目标**：
  1. 走通一个完整的深度学习分类项目流程（数据 → 训练 → 评估 → 部署）；
  2. 通过「自定义小模型 vs 预训练大模型」的对比，直观体现迁移学习在小样本细粒度分类场景下的价值。

## 数据集

- **来源**：[Oxford 102 Flower](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)，通过 `torchvision.datasets.Flowers102` 加载，首次运行自动下载，无需手动准备数据。
- **类别数**：102 类。
- **官方划分**：

| 划分 | 样本量 |
|------|--------|
| 训练集 | 1,020 |
| 验证集 | 1,020 |
| 测试集 | 6,149 |

> 训练集每类仅约 10 张图，是典型的小样本细粒度分类问题，这正是引入 ImageNet 预训练权重的主要原因。

## 项目完整流程

1. 环境与配置：固定随机种子、自动检测 CUDA/CPU。
2. 数据加载：加载官方 train / val / test 划分并做基础检查。
3. 标签分布统计与样本可视化。
4. 数据增强与 DataLoader：训练集用随机裁剪、翻转、旋转、颜色抖动；验证/测试仅 Resize + CenterCrop，并做 ImageNet 归一化。
5. 模型构建：自定义 SmallCNN（基线）与 ImageNet 预训练 ResNet18（冻结主干、替换分类头）。
6. 训练：AdamW + ReduceLROnPlateau + Early Stopping（以验证集 Macro-F1 为监控指标）。
7. 绘制训练曲线，对比两个模型。
8. 测试集最终评估：Accuracy、Macro-F1、逐类 classification_report。
9. 混淆矩阵（Top-20 高频类别）与错误样本分析。
10. 单张图片推理演示。
11. 模型打包：保存权重、类别名、预处理参数与元数据。
12. ONNX 导出，并校验 PyTorch / ONNX 输出数值一致性。
13. FastAPI 推理服务：生成 `app.py` 并在本地启动 Swagger UI。

## 方法

- **预处理/增强**：ImageNet 均值方差归一化；训练集增强（RandomResizedCrop、水平翻转、随机旋转、ColorJitter）。
- **模型**：
  - **SmallCNN**：4 层卷积（Conv + BatchNorm + ReLU + MaxPool）+ 全局平均池化 + 全连接分类头，约 41.6 万参数，从头训练，作为基线。
  - **ResNet18**：ImageNet 预训练，冻结主干、仅训练分类头（可训练参数约 5.2 万），迁移学习。
- **训练配置**：`CrossEntropyLoss`、`AdamW(lr=1e-3, weight_decay=1e-4)`、`ReduceLROnPlateau`、早停 patience=7、共 20 epochs。

## 结果

| 模型 | 参数量 | 验证集最佳 Macro-F1 | 测试集 Accuracy | 测试集 Macro-F1 |
|------|--------|---------------------|-----------------|-----------------|
| SmallCNN（从头训练） | 415,590 | 0.272 | — | — |
| ResNet18（预训练 + 微调） | 11,228,838（可训练 52,326） | 0.818 | **0.7886** | **0.7765** |

> SmallCNN 仅作为基线在验证集上对比，未做测试集评估；最终提交的测试集结果来自 ResNet18。

**训练曲线**：

![训练曲线](outputs/figures/training_curves.png)

**Top-20 高频类别混淆矩阵**：

![混淆矩阵](outputs/figures/confusion_matrix_top20.png)

## 运行方式

### 1. 安装环境

```bash
conda create -n flowers python=3.10 -y
conda activate flowers
pip install -r requirements.txt
```

> 若需 CUDA 版 torch / torchvision，请按官方命令安装：https://pytorch.org/get-started/locally/

### 2. 运行 Notebook

打开 `flowers102_classification.ipynb`，从上到下运行即可。数据集会在首次运行时自动下载到 `flower_data/`。

### 3. 启动推理服务（可选）

先运行 Notebook 第 12 节生成模型包 `outputs/checkpoints/flowers102_resnet18_package.pth`，然后：

```bash
uvicorn app:app --reload
```

访问 http://127.0.0.1:8000/docs 使用 Swagger UI 测试。

## 项目结构

```
.
├── flowers102_classification.ipynb   # 主 Notebook：完整训练 / 评估 / 部署流程
├── app.py                # FastAPI 推理服务
├── requirements.txt      # 依赖清单
├── README.md
├── outputs/
│   ├── figures/          # 训练曲线、混淆矩阵（已提交）
│   └── checkpoints/      # 模型权重（未提交，运行后生成）
└── flower_data/          # 数据集（未提交，运行时自动下载）
```

## 局限性与改进方向

- 训练集每类仅约 10 张图，模型泛化能力受数据规模限制；102 类任务下 78.86% 的准确率仍有提升空间。
- 目前为官方单次 train / val / test 划分，未做 k 折交叉验证（受训练成本限制）。
- ResNet18 仅微调了分类头，可尝试渐进式解冻主干，或替换更强主干（ResNet50、EfficientNet、ViT）。
- 可补充：MixUp / CutMix 增强、类别不平衡处理、模型蒸馏或量化、Docker 化部署。

## 致谢

- 数据：[Oxford 102 Flower](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)
- 框架：[PyTorch](https://pytorch.org/) / [torchvision](https://pytorch.org/vision/)
