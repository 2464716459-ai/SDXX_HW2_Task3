# SDXX_HW2_Task3
# 🚀 从零搭建 U-Net：图像分割模型损失函数对比实验

本项目为深度学习图像分割任务的完整工程实现。核心工作包括：不依赖任何预训练权重，完全使用 PyTorch 基础 API 从零搭建经典 **U-Net** 网络；并针对像素级分类中严重的“前景/背景类别分布不平衡”问题，手动实现并对比了 **Cross-Entropy (CE) Loss**、**Dice Loss** 以及二者的**组合损失 (CE + Dice)**。

## 📝 项目简介

- **网络架构**：标准的对称式 U-Net（4层下采样 + 4层上采样 + 特征维度拼接 Skip Connection）。
- **数据集**：Stanford Background Dataset (包含 8 个有效语义类别)。
- **数据预处理**：包含针对图像的双线性插值（Bilinear）与针对标签掩码的最近邻插值（Nearest），以及**对无效标注像素（-1 转 255）的严格过滤机制**。
- **实验追踪**：全程集成 `SwanLab` 进行 Loss 与 mIoU 指标的自动化可视化记录。

## 🛠️ 环境配置

本项目推荐使用 Python 3.8+ 及 PyTorch 2.0+ 环境。请通过以下命令一键安装依赖：

```bash
pip install torch torchvision numpy pillow tqdm swanlab
