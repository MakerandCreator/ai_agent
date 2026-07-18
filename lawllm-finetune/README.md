# LawLLM · 基于 Qwen2.5-7B 的法律大模型（LoRA 微调）

基于 **Qwen2.5-7B-Instruct**，使用复旦大学 DISC 实验室的 **DISC-Law-SFT** 数据集，
通过 LoRA 微调得到的 **3 个法律领域模型**。支持法律问答、判决预测、文书分析、检索增强等任务。

---

## 📦 三个模型

| 模型 | 训练数据 | seq_len | Loss下降 | 推荐场景 |
|------|---------|---------|---------|---------|
| **LawLLM-Qwen2.5-7B-QA** | 8万条问答 | 1536 | 24.3% | 法律咨询、法条查询 |
| **LawLLM-Qwen2.5-7B-Full-1536** | 28.5万条全量 | 1536 | 44.6% | 综合任务、判决预测 |
| **LawLLM-Qwen2.5-7B-Full-2048** ⭐ | 28.5万条全量 | 2048 | 44.3% | 全场景（尤其长文书），综合最优 |

> 每个模型是 78MB 的 LoRA adapter，需配合基座模型 Qwen2.5-7B-Instruct 使用。

---

## 📁 目录结构

```
lawllm-finetune/
├── models/                          # 基座模型 Qwen2.5-7B-Instruct (15G)
│   └── qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master/
├── models_release/                  # 三个 LoRA 模型（自包含发布包, 264M）
│   ├── LawLLM-Qwen2.5-7B-QA/
│   ├── LawLLM-Qwen2.5-7B-Full-1536/
│   └── LawLLM-Qwen2.5-7B-Full-2048/
│       ├── adapter_model.safetensors   # LoRA 权重
│       ├── adapter_config.json
│       ├── tokenizer.json / tokenizer_config.json / chat_template.jinja
│       ├── MODEL_CARD.md               # 模型介绍
│       ├── training_config.yaml        # 训练配置
│       ├── train.py / inference.py     # 训练/推理代码
├── data/                            # DISC-Law-SFT 数据集 (553M, 4个jsonl)
├── scripts/                         # 过程脚本（训练/对比/自动化）
├── requirements.txt                 # 依赖清单
├── README.md                        # 本文件
└── 项目总结.md                      # 完整项目总结（含问题排查记录）
```

---

## 🚀 快速开始

### 1. 安装环境

```bash
# Python 3.10, CUDA 12.4
# 先装 PyTorch (CUDA 12.4)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# 再装其余依赖
pip install -r requirements.txt
```

### 2. 运行模型（推理）

三个模型用法一致，只需替换 `LORA` 路径。以推荐的 **Full-2048** 为例：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 基座模型（本地路径）
BASE = "./models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
# 选择任一模型
LORA = "./models_release/LawLLM-Qwen2.5-7B-Full-2048"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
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

### 3. 检索增强用法（可选）

模型训练时包含检索增强数据，可在问题前拼接参考法条：

```python
question = "参考法条：\n《专利法》第十一条：发明和实用新型专利权被授予后，任何单位或个人未经许可不得实施其专利。\n\n甲未经许可使用乙的专利技术生产销售，如何判决？"
```

---

## 📊 模型选择指南

| 你的需求 | 推荐模型 |
|---------|---------|
| 一般法律问答、法条查询 | 任意版本（QA 版最轻量） |
| 案情分析、判决预测 | Full-1536 或 Full-2048 |
| 长篇判决书/文书处理 | **Full-2048**（说理最成熟） |
| 不确定选哪个 | **Full-2048**（综合最优） |

**效果差异（实测）**：
- **QA vs 全量**：判决预测题上，QA 版会引错法条、给不出刑期；全量版能准确引用第264条、给出量刑区间并采用裁判三段论。
- **1536 vs 2048**：长文书判决预测上，2048 版说理更成熟（能权衡自首/退赃等从宽情节与社会危害性）。

---

## 🔧 硬件要求

| 用途 | 显存 | 说明 |
|------|------|------|
| **推理** | ~15GB | 基座 fp16 + LoRA，RTX 4090 (24GB) 充裕 |
| **训练** | ~20GB | batch=1, seq_len≤2048, gradient_checkpointing |

无 GPU 时可用 CPU 推理（float32，约需 30GB 内存，速度较慢）。

---

## 🔁 重新训练（可选）

数据集保留在 `data/`，训练代码在 `scripts/train_lora.py`。支持环境变量配置：

```bash
cd ~/lawllm-finetune
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DATA_PATH="data/DISC-Law-SFT/DISC-Law-SFT-Pair-QA-released.jsonl"  # 逗号分隔多文件
export MAX_SEQ_LEN=2048
export NUM_EPOCHS=1
export OUTPUT_DIR="./output/my-lora"
python3 scripts/train_lora.py
```

各模型的完整训练配置见对应目录的 `training_config.yaml`。

---

## ⚠️ 声明

- 本系列模型仅供研究和参考，**不能替代专业律师和法律专家的意见**。
- 基座模型 Qwen2.5-7B-Instruct 遵循其原始许可协议。
- 数据集 DISC-Law-SFT 来自复旦大学 DISC 实验室（https://github.com/FudanDISC/DISC-LawLLM）。

---

## 📚 更多信息

- 各模型详细介绍：`models_release/{模型名}/MODEL_CARD.md`
- 完整项目总结（含开发过程、问题排查）：`项目总结.md`
