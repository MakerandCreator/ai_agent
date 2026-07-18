#!/bin/bash
# 自动化流水线：等待当前 QA 训练结束 → 验证 → 自动启动全量数据集训练
# 全程无需人工确认

cd ~/lawllm-finetune
LOG=~/lawllm-finetune/auto_pipeline.log
QA_PID=16759
QA_OUT="output/qwen-law-lora/adapter_model.safetensors"

echo "========================================" >> "$LOG"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 自动流水线启动" >> "$LOG"
echo "等待 QA 训练进程 (PID $QA_PID) 结束..." >> "$LOG"

# 1. 等待当前 QA 训练进程结束
while kill -0 "$QA_PID" 2>/dev/null; do
    sleep 60
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] QA 训练进程已结束" >> "$LOG"
sleep 10  # 等待文件系统落盘

# 2. 验证 QA 训练是否成功产出模型
if [ -f "$QA_OUT" ]; then
    QA_SIZE=$(du -h "$QA_OUT" | cut -f1)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✅ QA 训练成功，adapter 大小: $QA_SIZE" >> "$LOG"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ❌ QA 训练未产出模型文件，检查 train.log" >> "$LOG"
    echo "QA 训练日志末尾:" >> "$LOG"
    tail -20 train.log >> "$LOG"
    echo "为安全起见，不自动启动全量训练。" >> "$LOG"
    exit 1
fi

# 3. 确认 GPU 显存已释放
sleep 30
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU 当前显存占用: ${GPU_USED} MiB" >> "$LOG"

# 4. 启动全量数据集训练
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 🚀 启动全量数据集 LoRA 训练..." >> "$LOG"
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_PATH="data/DISC-Law-SFT/DISC-Law-SFT-Pair.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Pair-QA-released.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Triplet-QA-released.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Triplet-released.jsonl"
export NUM_EPOCHS=1
export OUTPUT_DIR="./output/qwen-law-lora-full"

python3 train_lora.py > train_full.log 2>&1
FULL_RC=$?

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 全量训练进程退出，返回码: $FULL_RC" >> "$LOG"
if [ -f "output/qwen-law-lora-full/adapter_model.safetensors" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✅ 全量训练成功完成！" >> "$LOG"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠️ 全量训练结束但未找到模型文件，检查 train_full.log" >> "$LOG"
fi
