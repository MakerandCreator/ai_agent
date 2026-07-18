# LawLLM-Qwen2.5-7B-Full-2048 ⭐ 推荐

基于 Qwen2.5-7B-Instruct 的**综合法律能力**LoRA 微调模型（全量数据，seq_len=2048，综合最优）。

## 模型简介

本模型使用 DISC-Law-SFT **全部 4 个数据文件**（285,781 条）对 Qwen2.5-7B-Instruct 进行 LoRA 微调，
与 Full-1536 版数据完全相同，唯一区别是**序列长度提升到 2048**（覆盖约 99% 训练样本），
在**长文本判决预测**任务上说理更成熟，是三个版本中综合表现最优的模型。

- **模型类型**：LoRA adapter（增量权重，需配合基座模型使用）
- **基座模型**：Qwen2.5-7B-Instruct
- **参数规模**：20M 可训练参数（0.26%）/ adapter 78MB
- **训练数据**：285,781 条（全量）
- **序列长度**：2048（覆盖约 99% 训练样本，长文本最优）
- **适用场景**：全场景法律任务，尤其**长文书判决预测/分析**

## 能力特点

✅ 法律问答（无退化）
✅ **判决预测（说理最成熟）**：能权衡自首、退赃等从宽情节与社会危害性，量刑更贴合实际
✅ 长文书处理（覆盖率 99%，长案情要素把握更完整）
✅ 文书摘要、要素抽取、检索增强

**相比 Full-1536 版**：在长文本判决预测上裁判说理更成熟（例如能分析"自首退赃不能完全抵消社会危害性"这类需要长上下文的裁判逻辑），属精细化提升。

## 文件说明

| 文件 | 说明 |
|------|------|
| `adapter_model.safetensors` | LoRA 权重（78MB） |
| `adapter_config.json` | LoRA 配置 |
| `tokenizer.json` / `tokenizer_config.json` | 分词器 |
| `chat_template.jinja` | Qwen 对话模板 |
| `training_config.yaml` | 完整训练配置 |
| `train.py` | 训练代码 |
| `inference.py` | 推理代码 |

## 训练配置摘要

| 参数 | 值 |
|------|-----|
| 训练数据 | 全部4文件, 285,781条 |
| LoRA rank / alpha | 8 / 16 |
| max_seq_length | **2048**（覆盖 99% 样本） |
| batch × 梯度累积 | 1 × 16 |
| learning_rate | 5e-5 (cosine) |
| epochs | 1 |
| Loss | 1.207 → 0.672（下降 44.3%） |
| 峰值显存 | 20.1GB / 24GB (81.8%) |
| 训练时长 | ~24 小时（RTX 4090） |

## 使用方法

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"  # 或本地路径
LORA = "./LawLLM-Qwen2.5-7B-Full-2048"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, LORA)
model.eval()

# 长文本判决预测（本模型强项）
case = """请根据以下案情推测判决结果：被告人王某伙同他人以"投资理财高额返利"为名，
非法吸收公众存款4870万元，造成投资者损失3640万元。案发后王某主动投案自首，退缴违法所得480万元..."""

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": case},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## 版本选择建议

| 需求 | 推荐 |
|------|------|
| 综合最优、长文书判决预测 | **本版本（Full-2048）** |
| 一般综合任务 | Full-1536 或本版本 |
| 纯问答、轻量场景 | QA 版 |

## 声明

本模型仅供研究和参考，不能替代专业律师和法律专家的意见。
基座模型 Qwen2.5-7B-Instruct 遵循其原始许可协议，数据集 DISC-Law-SFT 来自复旦大学 DISC 实验室。
