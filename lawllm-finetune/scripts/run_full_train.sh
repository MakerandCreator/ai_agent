#!/bin/bash
# 全量数据集 LoRA 微调启动脚本
# 数据: DISC-Law-SFT 全部 4 个文件（28.5万条）
# 配置: batch=1, grad_accum=16, seq_len=1536, 1 epoch

cd ~/lawllm-finetune
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 全部 4 个数据文件
export DATA_PATH="data/DISC-Law-SFT/DISC-Law-SFT-Pair.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Pair-QA-released.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Triplet-QA-released.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Triplet-released.jsonl"
export NUM_EPOCHS=1
# 全量训练输出到独立目录，避免覆盖 QA 模型
export OUTPUT_DIR="./output/qwen-law-lora-full"

python3 train_lora.py > train_full.log 2>&1
