# 项目结构说明

## 📁 核心文件

### 训练脚本
- `train_enhanced.py` - 增强版BERT训练脚本（包含混淆矩阵可视化）
- `train_complex.py` - 复杂任务训练脚本（增强正则化）
- `data_augmentation_fixed.py` - 数据增强脚本（修复版）

### 推理服务
- `app_enhanced.py` - Flask API推理服务

### 数据预处理
- `preprocess_enhanced.py` - 数据预处理脚本

### 调试和分析
- `debug_data.py` - 数据质量检查脚本
- `COMPLEXITY_GUIDE.md` - 任务复杂度提升指南

## 📁 目录说明

### 模型相关
- `saved_models/` - 基础训练模型保存目录
- `saved_models_complex/` - 复杂任务模型保存目录
- `bert_cache/` - BERT预训练模型缓存

### 数据相关
- `processed_data/` - 预处理后的数据
- `augmented_data/` - 数据增强后的数据
- `url_data_unique.csv` - 原始URL数据

### 输出文件
- `confusion_matrices/` - 混淆矩阵图片
- `*.log` - 训练日志文件

## 🚫 不提交到GitHub的文件

以下文件和目录不会提交到GitHub（已在.gitignore中配置）：
- 模型文件（.pt, .pth等）
- 数据文件（.csv, .pkl等）
- 虚拟环境（.venv/）
- 缓存文件（__pycache__/）
- 日志文件（*.log）
- IDE配置文件（.idea/）

## 📋 使用流程

1. **数据预处理**: `preprocess_enhanced.py`
2. **数据增强**: `data_augmentation_fixed.py`
3. **模型训练**: `train_complex.py`
4. **模型推理**: `app_enhanced.py`
