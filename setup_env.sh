#!/bin/bash
# DISC-LawLLM 微调环境搭建脚本
# 适配硬件: RTX 4090 24GB / 48GB RAM / CUDA 12.4
#
# ⚠️ 早期方案脚本，已废弃，请勿直接运行。
#    它依赖 sudo、会安装 bitsandbytes 和 LLaMA-Factory —— 二者项目最终都未采用
#    （bitsandbytes 因缺 python3-dev 编译失败已卸载；LLaMA-Factory 要求 Python 3.11+ 装不上，
#     改为自研 scripts/train_lora.py）。
#    正确安装方式见 lawllm-finetune/requirements.txt。

set -e

echo "=================================================="
echo "  DISC-LawLLM 微调环境搭建 - RTX 4090 配置"
echo "=================================================="
echo ""

# 1. 安装 pip
echo "[1/7] 安装 Python 包管理工具 pip..."
sudo apt-get update
sudo apt-get install -y python3-pip python3-dev

# 2. 升级 pip
echo "[2/7] 升级 pip 到最新版本..."
python3 -m pip install --upgrade pip

# 3. 安装 CUDA Toolkit (可选，但推荐)
echo "[3/7] 检查 CUDA Toolkit..."
if ! command -v nvcc &> /dev/null; then
    echo "CUDA Toolkit 未安装，建议安装以获得最佳性能"
    echo "您可以手动安装: sudo apt-get install nvidia-cuda-toolkit"
    echo "或者跳过此步骤（PyTorch 自带 CUDA 运行时）"
else
    echo "CUDA Toolkit 已安装: $(nvcc --version | grep release)"
fi

# 4. 创建工作目录
echo "[4/7] 创建项目工作目录..."
mkdir -p ~/lawllm-finetune
cd ~/lawllm-finetune

# 5. 安装 PyTorch (CUDA 12.4)
echo "[5/7] 安装 PyTorch (CUDA 12.4 版本)..."
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 6. 安装基础依赖
echo "[6/7] 安装基础深度学习库..."
pip3 install transformers>=4.40.0
pip3 install accelerate>=0.30.0
pip3 install peft>=0.11.0
pip3 install datasets
pip3 install sentencepiece
pip3 install protobuf
pip3 install bitsandbytes  # QLoRA 量化训练

# 7. 安装 LLaMA Factory (推荐的微调框架)
echo "[7/7] 克隆并安装 LLaMA Factory..."
cd ~/lawllm-finetune
if [ ! -d "LLaMA-Factory" ]; then
    git clone https://github.com/hiyouga/LLaMA-Factory.git
fi
cd LLaMA-Factory
pip3 install -e ".[torch,metrics]"

echo ""
echo "=================================================="
echo "  环境搭建完成！"
echo "=================================================="
echo ""
echo "下一步操作："
echo "1. 验证环境: python3 -c 'import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA Available: {torch.cuda.is_available()}\"); print(f\"GPU: {torch.cuda.get_device_name(0)}\" if torch.cuda.is_available() else \"\")'"
echo "2. 进入工作目录: cd ~/lawllm-finetune/LLaMA-Factory"
echo "3. 准备数据集并开始微调"
echo ""
