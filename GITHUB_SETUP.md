# GitHub 仓库设置指南

本项目已在本地初始化为 Git 仓库，按照以下步骤推送到 GitHub。

## 第一步：在 GitHub 创建私有仓库

### 方法 1：通过网页创建

1. 访问 https://github.com/new
2. 填写仓库信息：
   - **Repository name**: `lora-finetuning-tutorial`
   - **Description**: `详细的LoRA模型微调教程 - 从零开始学习如何使用LoRA技术微调大语言模型`
   - **Visibility**: 选择 ✅ **Private**（私有）
   - ⚠️ **不要**勾选 "Initialize this repository with a README"
3. 点击 **Create repository**

### 方法 2：使用 GitHub CLI

```bash
# 安装 gh (如果还没安装)
# macOS: brew install gh
# Linux: 见 https://github.com/cli/cli/blob/trunk/docs/install_linux.md

# 登录 GitHub
gh auth login

# 创建私有仓库
gh repo create lora-finetuning-tutorial \
  --private \
  --description "详细的LoRA模型微调教程 - 从零开始学习如何使用LoRA技术微调大语言模型" \
  --source=. \
  --push
```

如果使用 GitHub CLI 方法 2，仓库会自动推送，可以跳过第二步。

## 第二步：推送到 GitHub（方法 1 用户）

在 GitHub 创建仓库后，会显示推送指令。执行以下命令：

```bash
# 添加远程仓库（替换 YOUR_USERNAME 为你的 GitHub 用户名）
git remote add origin https://github.com/YOUR_USERNAME/lora-finetuning-tutorial.git

# 或者使用 SSH（如果已配置 SSH 密钥）
# git remote add origin git@github.com:YOUR_USERNAME/lora-finetuning-tutorial.git

# 推送代码
git push -u origin master
```

### 如果需要切换到 main 分支

```bash
# 重命名分支为 main
git branch -M main

# 推送到 main 分支
git push -u origin main
```

## 第三步：验证推送

访问你的仓库页面：
```
https://github.com/YOUR_USERNAME/lora-finetuning-tutorial
```

确认：
- ✅ 所有文件都已上传
- ✅ README.md 正确显示
- ✅ 仓库设置为私有
- ✅ 提交历史完整

## 后续更新

以后修改代码后，使用以下命令推送：

```bash
# 添加修改的文件
git add .

# 提交修改
git commit -m "描述你的修改"

# 推送到远程
git push
```

## 常见问题

### Q1: 推送时要求输入用户名和密码？

GitHub 已不再支持密码认证，需要使用个人访问令牌（PAT）。

**创建 PAT：**
1. 访问 https://github.com/settings/tokens
2. 点击 "Generate new token (classic)"
3. 选择权限：勾选 `repo`
4. 点击 "Generate token"
5. **复制并保存**令牌（只显示一次！）

**使用 PAT：**
- 用户名：你的 GitHub 用户名
- 密码：粘贴刚才复制的 PAT

### Q2: 如何配置 SSH？

```bash
# 生成 SSH 密钥
ssh-keygen -t ed25519 -C "your_email@example.com"

# 复制公钥
cat ~/.ssh/id_ed25519.pub

# 添加到 GitHub:
# 1. 访问 https://github.com/settings/keys
# 2. 点击 "New SSH key"
# 3. 粘贴公钥内容
# 4. 点击 "Add SSH key"

# 测试连接
ssh -T git@github.com
```

### Q3: 如何邀请协作者？

1. 进入仓库页面
2. 点击 **Settings** → **Collaborators**
3. 点击 **Add people**
4. 输入用户名或邮箱
5. 点击 **Add**

## 项目结构概览

```
lora-finetuning-tutorial/
├── README.md                    # 📚 主教程文档
├── GITHUB_SETUP.md             # 📖 本文件
├── quickstart.sh               # 🚀 快速入门脚本
├── requirements.txt            # 📦 依赖列表
├── LICENSE                     # ⚖️ 许可证
├── .gitignore                  # 🚫 忽略规则
│
├── config/                     # ⚙️ 配置文件
│   └── training_config.yaml
│
├── docs/                       # 📖 详细文档
│   ├── INSTALLATION.md
│   ├── DATA_PREPARATION.md
│   └── TROUBLESHOOTING.md
│
├── src/                        # 💻 核心代码
│   ├── train.py
│   └── inference.py
│
├── scripts/                    # 🔧 工具脚本
│   └── prepare_data.py
│
├── examples/                   # 🎯 示例代码
│   └── basic_training.py
│
└── data/                       # 📊 数据目录
    ├── raw/
    └── processed/
```

## 下一步

✅ 仓库已推送到 GitHub
✅ 现在可以：
- 📝 在 GitHub 上编辑 README
- 👥 邀请团队成员协作
- 🔖 创建 Release 标签
- 📋 创建 Issues 追踪问题
- 🌿 创建分支进行开发

---

Happy Coding! 🚀
