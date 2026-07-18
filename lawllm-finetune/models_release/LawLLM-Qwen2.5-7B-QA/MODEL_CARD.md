# LawLLM-Qwen2.5-7B-QA

基于 Qwen2.5-7B-Instruct 的**法律问答**领域 LoRA 微调模型。

## 模型简介

本模型使用 DISC-Law-SFT 数据集中的**法律问答子集**（Pair-QA, 79,692 条）对 Qwen2.5-7B-Instruct
进行 LoRA 微调，专注于法律咨询、法条查询等**问答场景**。

- **模型类型**：LoRA adapter（增量权重，需配合基座模型使用）
- **基座模型**：Qwen2.5-7B-Instruct
- **参数规模**：20M 可训练参数（0.26%）/ adapter 78MB
- **训练数据**：79,692 条法律问答
- **适用场景**：法律咨询、法条查询、概念解释等一般问答

## 能力特点

✅ 法律概念解释准确（正当防卫、要约、各类罪名定义等）
✅ 法条引用能力（常见罪名的量刑标准）
⚠️ 判决预测/文书分析能力有限（未训练此类任务，建议用 Full 版）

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
| LoRA rank / alpha | 8 / 16 |
| max_seq_length | 1536 |
| batch × 梯度累积 | 1 × 16 |
| learning_rate | 5e-5 (cosine) |
| epochs | 1 |
| Loss | 1.476 → 1.117（下降 24.3%） |
| 训练时长 | 4.8 小时（RTX 4090） |

## 使用方法

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"  # 或本地路径
LORA = "./LawLLM-Qwen2.5-7B-QA"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, LORA)
model.eval()

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "什么是合同法中的要约？"},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## 声明

本模型仅供研究和参考，不能替代专业律师和法律专家的意见。
基座模型 Qwen2.5-7B-Instruct 遵循其原始许可协议，数据集 DISC-Law-SFT 来自复旦大学 DISC 实验室。
