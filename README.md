# Enhanced BERT Training & Inference Project

这是一个功能完整的BERT文本分类项目，包含现代化的训练技术、数据增强、任务复杂度提升和Flask推理API。

## 主要特性

### 🚀 训练优化
- **AdamW优化器**: 使用权重衰减的Adam优化器，提供更好的泛化能力
- **学习率Warmup**: 线性学习率预热策略，避免训练初期的不稳定
- **早停机制**: 基于验证损失的早停策略，防止过拟合
- **梯度裁剪**: 防止梯度爆炸，提高训练稳定性

### 📊 监控与可视化
- **实时进度条**: 使用tqdm显示训练进度
- **彩色日志**: 支持控制台彩色输出和文件日志
- **混淆矩阵**: 每个epoch生成验证集混淆矩阵，最佳模型额外保存
- **训练曲线**: 可视化损失、准确率、F1分数、精确率和召回率变化

### 🔧 任务复杂度提升
- **数据增强**: 噪声注入、随机掩码、序列截断等技术
- **增强正则化**: 更强的Dropout、L2正则化、梯度裁剪
- **复杂训练**: 专门处理高复杂度任务的训练脚本

### 💾 模型管理
- **自动设备选择**: 自动检测并使用GPU/MPS/CPU
- **最佳模型保存**: 保存验证损失最低的模型
- **训练元数据**: 保存完整的训练指标和配置信息
- **模型缓存**: 支持本地模型文件加载

### 🌐 推理服务
- **Flask API**: 生产就绪的REST API服务
- **批量推理**: 高效处理多个文本输入
- **设备自动选择**: 自动选择CPU/GPU/MPS设备
- **阈值分类**: 可配置的二分类决策阈值
- **健康监控**: API健康检查端点

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 数据预处理
```bash
python preprocess_enhanced.py
```

### 2. 数据增强（可选，提升任务复杂度）
```bash
python data_augmentation_fixed.py
```

### 3. 模型训练
```bash
# 基础训练
python train_enhanced.py

# 复杂任务训练（推荐）
python train_complex.py
```

### 4. 启动推理API
```bash
python app_enhanced.py --model_dir ".\saved_models_complex\complex_model_20250827_155909_final" --port 8000
```

### 5. 测试API
```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 预测
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here"}'
```

## 项目结构

详细的项目结构说明请参考 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)

## 配置参数

可以在 `__main__` 部分调整以下参数：
- `batch_size`: 批次大小 (默认: 64)
- `epochs`: 最大训练轮数 (默认: 10)
- `lr`: 学习率 (默认: 3e-5)
- `patience`: 早停耐心值 (默认: 2)

## 输出说明

### 混淆矩阵
- **True Negatives (TN)**: 正确预测为负类
- **False Positives (FP)**: 错误预测为正类
- **False Negatives (FN)**: 错误预测为负类
- **True Positives (TP)**: 正确预测为正类

### 评估指标
- **Accuracy**: 整体准确率
- **Precision**: 精确率 (TP/(TP+FP))
- **Recall**: 召回率 (TP/(TP+FN))
- **F1 Score**: F1分数 (2×Precision×Recall/(Precision+Recall))
- **Specificity**: 特异度 (TN/(TN+FP))
- **Sensitivity**: 敏感度 (TP/(TP+FN))

## 日志级别

脚本支持以下日志级别：
- `DEBUG`: 调试信息
- `INFO`: 一般信息 (默认)
- `WARNING`: 警告信息
- `ERROR`: 错误信息
- `CRITICAL`: 严重错误

## 故障排除

### 常见问题
1. **CUDA内存不足**: 减小batch_size
2. **模型加载失败**: 检查模型路径和文件完整性
3. **数据加载错误**: 确认数据文件格式和路径
4. **可视化问题**: 确保matplotlib后端配置正确

### 性能优化建议
- 使用GPU训练时，适当增大batch_size
- 根据数据规模调整学习率和warmup步数
- 监控验证指标，及时调整早停参数

## 许可证

本项目采用MIT许可证。
