"""
显存预检：模拟 seq_len=2048 满长度的前向+反向传播
用于在启动完整训练前验证 24GB 显存是否够用，避免跑几小时后才 OOM
成功返回 0，OOM 或异常返回 1
"""
import os
import sys
import torch

MODEL_PATH = "./models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "2048"))
BATCH = 1

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    print(f"[预检] 加载模型，模拟 seq_len={SEQ_LEN}, batch={BATCH}")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], bias="none"))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()

    # 构造一个满长度 batch（最坏情况）
    device = next(model.parameters()).device
    input_ids = torch.randint(0, tok.vocab_size, (BATCH, SEQ_LEN), device=device)
    attention_mask = torch.ones((BATCH, SEQ_LEN), device=device)
    labels = input_ids.clone()

    # 前向 + 反向（真实训练步的显存峰值来源）
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    out.loss.backward()

    peak = torch.cuda.max_memory_allocated(device) / 1024**3
    total = torch.cuda.get_device_properties(device).total_memory / 1024**3
    print(f"[预检] ✅ 满长度前向+反向成功")
    print(f"[预检] 峰值显存: {peak:.2f}GB / {total:.1f}GB ({peak/total*100:.1f}%)")

    # 留 5% 安全余量判定
    if peak / total > 0.95:
        print(f"[预检] ⚠️ 峰值显存超过95%，实际训练波动可能 OOM")
        sys.exit(1)
    sys.exit(0)

except torch.cuda.OutOfMemoryError as e:
    print(f"[预检] ❌ OOM: {e}")
    sys.exit(1)
except Exception as e:
    print(f"[预检] ❌ 异常: {e}")
    import traceback; traceback.print_exc()
    sys.exit(1)
