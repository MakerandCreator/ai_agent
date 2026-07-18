#!/bin/bash
# 快速安装脚本 - DISC-LawLLM 微调环境
#
# ⚠️ 早期方案脚本，已废弃。依赖 sudo，且安装的 requirements_finetune.txt 含 bitsandbytes
#    （项目最终已卸载，无法用 QLoRA）。正确安装见 lawllm-finetune/requirements.txt。

set -e

echo "=================================================="
echo "  快速安装 DISC-LawLLM 微调环境"
echo "=================================================="

# 安装 pip
echo "[1/4] 安装 pip..."
sudo apt-get update -qq
sudo apt-get install -y python3-pip python3-dev git curl

# 升级 pip
echo "[2/4] 升级 pip..."
python3 -m pip install --upgrade pip

# 安装 PyTorch CUDA 12.4
echo "[3/4] 安装 PyTorch (CUDA 12.4)..."
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装其他依赖
echo "[4/4] 安装微调相关依赖..."
pip3 install -r ~/requirements_finetune.txt

echo ""
echo "✅ 基础环境安装完成！"
echo ""
echo "验证安装:"
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
