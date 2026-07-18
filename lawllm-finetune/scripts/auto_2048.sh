#!/bin/bash
# 自动化：等待当前 1536 全量训练结束 → 验证 → 自动启动 seq_len=2048 全量训练
# 全程无需人工确认

cd ~/lawllm-finetune
LOG=~/lawllm-finetune/auto_2048.log
TRAIN_PID=30100
V1536_OUT="output/qwen-law-lora-full/adapter_model.safetensors"

echo "========================================" >> "$LOG"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 2048版自动流水线启动" >> "$LOG"
echo "等待当前 1536 训练 (PID $TRAIN_PID) 结束..." >> "$LOG"

# 1. 等待当前 1536 全量训练进程结束
while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 120
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 1536 训练进程已结束" >> "$LOG"
sleep 15  # 等待文件落盘

# 2. 验证 1536 训练是否成功产出模型
if [ -f "$V1536_OUT" ]; then
    SZ=$(du -h "$V1536_OUT" | cut -f1)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✅ 1536 训练成功，adapter: $SZ" >> "$LOG"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ❌ 1536 训练未产出模型，检查 train_full.log。不启动 2048 训练。" >> "$LOG"
    tail -20 train_full.log >> "$LOG"
    exit 1
fi

# 3. 等待 GPU 显存释放
sleep 30
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU 显存占用: ${GPU_USED} MiB，启动 2048 训练" >> "$LOG"

# 4. 启动 seq_len=2048 全量训练
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 🚀 启动 seq_len=2048 全量训练..." >> "$LOG"
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_PATH="data/DISC-Law-SFT/DISC-Law-SFT-Pair.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Pair-QA-released.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Triplet-QA-released.jsonl,data/DISC-Law-SFT/DISC-Law-SFT-Triplet-released.jsonl"
export NUM_EPOCHS=1
export MAX_SEQ_LEN=2048
export OUTPUT_DIR="./output/qwen-law-lora-full-2048"

# 4a. 显存预检：用最长样本快速验证 2048 能否跑通（避免跑几小时才 OOM）
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 显存预检中（模拟 2048 满长度前向+反向）..." >> "$LOG"
python3 preflight_memcheck.py >> "$LOG" 2>&1
PRECHECK=$?
if [ "$PRECHECK" -ne 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠️ 2048 显存预检失败（可能 OOM）。为安全起见不启动完整训练。" >> "$LOG"
    echo "建议：降低 seq_len 到 1792，或联系用户确认。" >> "$LOG"
    exit 1
fi
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✅ 显存预检通过，开始完整训练" >> "$LOG"

python3 train_lora.py > train_full_2048.log 2>&1
RC=$?

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 2048 训练退出，返回码: $RC" >> "$LOG"
if [ -f "output/qwen-law-lora-full-2048/adapter_model.safetensors" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✅ 2048 训练成功完成！" >> "$LOG"
else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠️ 2048 训练结束但未找到模型文件，检查 train_full_2048.log" >> "$LOG"
    tail -25 train_full_2048.log >> "$LOG"
fi
