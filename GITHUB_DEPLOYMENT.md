# GitHub 部署指南

## 🚀 准备上传到GitHub

### 1. 初始化Git仓库
```bash
# 在项目根目录执行
git init
```

### 2. 添加文件到暂存区
```bash
# 添加所有代码文件
git add .

# 检查暂存状态
git status
```

### 3. 首次提交
```bash
git commit -m "Initial commit: Enhanced BERT training and inference project

- Enhanced BERT training with AdamW, warmup, early stopping
- Data augmentation for task complexity
- Complex training with enhanced regularization  
- Flask API for model inference
- Comprehensive visualization and monitoring"
```

### 4. 在GitHub上创建仓库
1. 访问 [GitHub.com](https://github.com)
2. 点击右上角 "+" → "New repository"
3. 填写仓库信息：
   - Repository name: `enhanced-bert-project` (或你喜欢的名字)
   - Description: `Enhanced BERT training and inference project with data augmentation and Flask API`
   - 选择 Public 或 Private
   - 不要勾选 "Add a README file" (我们已经有了)
   - 不要勾选 "Add .gitignore" (我们已经有了)
4. 点击 "Create repository"

### 5. 连接远程仓库
```bash
# 替换 YOUR_USERNAME 和 REPO_NAME
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# 验证远程仓库
git remote -v
```

### 6. 推送到GitHub
```bash
# 设置主分支名称
git branch -M main

# 推送到GitHub
git push -u origin main
```

## 📋 后续更新流程

### 日常开发更新
```bash
# 1. 查看修改状态
git status

# 2. 添加修改的文件
git add .

# 3. 提交修改
git commit -m "描述你的修改内容"

# 4. 推送到GitHub
git push
```

### 从GitHub拉取更新
```bash
# 拉取最新代码
git pull origin main
```

## 🔧 重要提醒

### ✅ 会提交到GitHub的文件
- 所有Python脚本 (.py)
- 配置文件 (.md, .txt)
- 项目文档

### ❌ 不会提交到GitHub的文件 (已在.gitignore中配置)
- 模型文件 (.pt, .pth等)
- 数据文件 (.csv, .pkl等)
- 虚拟环境 (.venv/)
- 缓存文件 (__pycache__/)
- 日志文件 (*.log)
- IDE配置文件 (.idea/)

### 📝 提交信息规范
- 使用清晰的描述性信息
- 用中文或英文都可以
- 描述主要功能变更

## 🌟 项目展示

上传成功后，你的GitHub仓库将展示：
- 完整的项目代码
- 详细的README说明
- 项目结构文档
- 使用指南
- 依赖列表

这样其他人就可以：
1. 了解你的项目
2. 下载代码学习
3. 贡献改进建议
4. 复现你的工作
