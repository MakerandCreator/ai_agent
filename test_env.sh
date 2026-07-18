#!/bin/bash
# 测试环境配置脚本

echo "=================================================="
echo "  测试 GPU 和基础 Python 环境"
echo "=================================================="
echo ""

# 测试 GPU
echo "[测试 1/3] GPU 信息:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo ""

# 测试 Python
echo "[测试 2/3] Python 版本:"
python3 --version
echo ""

# 测试磁盘空间
echo "[测试 3/3] 磁盘空间:"
df -h ~ | tail -1
echo ""

echo "=================================================="
echo "  准备安装微调环境"
echo "=================================================="
echo ""
echo "请选择安装方式："
echo "  1. 快速安装 (只安装核心依赖)"
echo "  2. 完整安装 (包含 LLaMA Factory)"
echo ""
echo "运行命令："
echo "  快速安装: bash ~/quick_install.sh"
echo "  完整安装: bash ~/setup_env.sh"
echo ""
