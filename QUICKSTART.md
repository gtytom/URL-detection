# 🚀 快速开始指南

## ⚡ 5分钟快速体验

### 1. 克隆项目
```bash
git clone <your-repo-url>
cd BERT
```

### 2. 环境准备
```bash
# 创建虚拟环境
python -m venv .venv

# 激活环境 (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 安装依赖
pip install -r requirements.txt
```

### 3. 启动推理API
```bash
# 使用预训练模型启动API
python app_enhanced.py --model_dir ".\saved_models_complex\complex_model_20250827_155909_final" --port 8000
```

### 4. 测试API
```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 文本分类预测
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This is amazing!"}'
```

## 🎯 完整工作流程

### 阶段1: 数据准备
```bash
# 数据预处理
python preprocess_enhanced.py

# 数据增强 (提升任务复杂度)
python data_augmentation_fixed.py
```

### 阶段2: 模型训练
```bash
# 复杂任务训练 (推荐)
python train_complex.py

# 或基础训练
python train_enhanced.py
```

### 阶段3: 模型部署
```bash
# 启动推理服务
python app_enhanced.py --model_dir ".\saved_models_complex\complex_model_20250827_155909_final" --port 8000
```

## 🔧 常用配置

### 训练参数调整
在 `train_complex.py` 的 `main()` 函数中：
```python
batch_size = 8          # 批次大小
lr = 5e-6              # 学习率
epochs = 10             # 训练轮数
patience = 3            # 早停耐心值
```

### API配置
```bash
# 指定端口
python app_enhanced.py --port 9000

# 指定主机
python app_enhanced.py --host 0.0.0.0 --port 8000

# 指定模型目录
python app_enhanced.py --model_dir ".\your_model_path"
```

## 📊 监控和调试

### 训练监控
- 查看实时训练日志
- 检查 `confusion_matrices/` 目录下的混淆矩阵
- 查看 `training_curves.png` 训练曲线

### API监控
```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 查看API状态
# 返回设备信息、模型路径、标签数等
```

## 🚨 常见问题

### 模型加载失败
- 检查模型路径是否正确
- 确保模型目录包含所有必要文件
- 验证tokenizer文件是否完整

### 训练中断
- 检查GPU内存是否充足
- 减小batch_size
- 检查数据文件完整性

### API启动失败
- 检查端口是否被占用
- 验证模型路径
- 查看错误日志

## 📚 深入学习

- [项目结构说明](PROJECT_STRUCTURE.md)
- [复杂度提升指南](COMPLEXITY_GUIDE.md)
- [GitHub部署指南](GITHUB_DEPLOYMENT.md)
- [完整README](README.md)

## 🎉 恭喜！

你已经成功运行了一个完整的BERT文本分类项目！
- ✅ 数据预处理
- ✅ 模型训练
- ✅ 推理API
- ✅ 可视化监控

现在可以开始你的NLP项目了！
