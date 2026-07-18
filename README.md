# DISC-LawLLM · 基于 Qwen2.5-7B 的法律大模型 LoRA 微调（RTX 4090）

在**单张 NVIDIA RTX 4090 (24GB)** 上，使用复旦大学 DISC 实验室的 **DISC-Law-SFT** 数据集，
对 **Qwen2.5-7B-Instruct** 进行 LoRA 微调，产出 3 个法律领域模型。支持法律问答、判决预测、
文书分析、检索增强等任务。

> ⚠️ 本系列模型仅供研究和参考，**不能替代专业律师和法律专家的意见**。

---

## 📦 三个模型（LoRA adapter）

| 模型 | 训练数据 | seq_len | Loss下降 | 推荐场景 |
|------|---------|---------|---------|---------|
| **LawLLM-Qwen2.5-7B-QA** | 8万条问答 | 1536 | 24.3% | 法律咨询、法条查询 |
| **LawLLM-Qwen2.5-7B-Full-1536** | 285,781条全量 | 1536 | 44.6% | 综合任务、判决预测 |
| **LawLLM-Qwen2.5-7B-Full-2048** ⭐ | 285,781条全量 | 2048 | 44.3% | 全场景（尤其长文书），综合最优 |

adapter 已包含在 `lawllm-finetune/models_release/`（各约 78MB），需配合基座模型使用。

---

## ⚠️ 仓库不含的大文件（需自行下载）

为控制仓库体积，以下内容**未纳入 Git**（见 `.gitignore`），请按下述方式获取：

### 1. 基座模型 Qwen2.5-7B-Instruct（~14GB）
```bash
# 方式一：HuggingFace
huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
  --local-dir lawllm-finetune/models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master
# 方式二（国内更快）：ModelScope
#   modelscope download --model Qwen/Qwen2.5-7B-Instruct
```

### 2. DISC-Law-SFT 数据集（553MB，仅重新训练时需要）
```bash
# HuggingFace: https://huggingface.co/datasets/ShengbinYue/DISC-Law-SFT
# 下载 4 个 jsonl 到 lawllm-finetune/data/DISC-Law-SFT/
```

---

## 🚀 快速开始（推理）

```bash
# Python 3.10 / CUDA 12.4
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r lawllm-finetune/requirements.txt
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"  # 或本地基座路径
LORA = "lawllm-finetune/models_release/LawLLM-Qwen2.5-7B-Full-2048"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, LORA)
model.eval()

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "生产销售假冒伪劣商品罪如何判刑？"},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

---

## 📁 目录结构

```
DISC-LawLLM-Lora-RTX4090/
├── lawllm-finetune/
│   ├── models_release/     # ⭐ 三个 LoRA 已发布包（含 adapter + 代码 + 配置）
│   ├── scripts/            # 训练/推理/对比/自动化脚本
│   ├── models/             # 基座模型（不入库，需自行下载）
│   ├── data/               # 数据集（不入库，需自行下载）
│   ├── README.md           # 使用指南
│   └── 项目总结.md         # 完整项目复盘（含问题排查）
├── 环境搭建指南.md / 安装总结.md / 下载状态.md   # ⚠️ 早期方案文档（见文件内提示）
└── setup_env.sh / quick_install.sh              # ⚠️ 早期安装脚本（已废弃）
```

> 📌 权威配置与最终结论请以 `lawllm-finetune/项目总结.md` 和
> `lawllm-finetune/requirements.txt` 为准；根目录部分文档为项目初期规划，已在文件内标注。

---

## 🔧 硬件要求

| 用途 | 显存 | 说明 |
|------|------|------|
| 推理 | ~15GB | 基座 fp16 + LoRA，RTX 4090 (24GB) 充裕 |
| 训练 | ~20GB | batch=1, seq_len≤2048, gradient_checkpointing |

---

## 📚 致谢与许可

- 基座模型 **Qwen2.5-7B-Instruct** 遵循其原始许可协议。
- 数据集 **DISC-Law-SFT** 来自复旦大学 DISC 实验室：<https://github.com/FudanDISC/DISC-LawLLM>
