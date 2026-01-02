#!/bin/bash
# LoRA 微调快速入门脚本

set -e  # 遇到错误立即退出

echo "========================================"
echo "LoRA 微调教程 - 快速入门"
echo "========================================"

# 检查 Python
echo -e "\n[1/5] 检查 Python 环境..."
if ! command -v python3 &> /dev/null; then
    echo "❌ 未找到 Python3，请先安装"
    exit 1
fi
echo "✅ Python 版本: $(python3 --version)"

# 创建虚拟环境（可选）
echo -e "\n[2/5] 创建虚拟环境（可选）..."
read -p "是否创建虚拟环境？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 -m venv venv
    source venv/bin/activate
    echo "✅ 虚拟环境已创建并激活"
fi

# 安装依赖
echo -e "\n[3/5] 安装依赖..."
read -p "是否安装依赖包？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    pip install --upgrade pip
    pip install -r requirements.txt
    echo "✅ 依赖安装完成"
fi

# 创建示例数据
echo -e "\n[4/5] 创建示例数据..."
python3 scripts/prepare_data.py --create_sample --num_samples 100
echo "✅ 示例数据已创建"

# 运行基础训练示例
echo -e "\n[5/5] 准备开始训练..."
echo "即将运行基础训练示例（这可能需要几分钟）"
read -p "是否现在开始训练？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 examples/basic_training.py
else
    echo "跳过训练。你可以稍后运行：python3 examples/basic_training.py"
fi

echo -e "\n========================================"
echo "✅ 快速入门完成！"
echo "========================================"
echo -e "\n下一步："
echo "1. 查看完整文档：cat README.md 或在浏览器中打开"
echo "2. 准备你自己的数据：docs/DATA_PREPARATION.md"
echo "3. 运行完整训练：python3 src/train.py --help"
echo "4. 遇到问题？查看：docs/TROUBLESHOOTING.md"
echo -e "\n快乐微调！🚀"
