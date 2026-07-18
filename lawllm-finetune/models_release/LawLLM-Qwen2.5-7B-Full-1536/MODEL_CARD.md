# LawLLM-Qwen2.5-7B-Full-1536

基于 Qwen2.5-7B-Instruct 的**综合法律能力** LoRA 微调模型（全量数据，seq_len=1536）。

## 模型简介

本模型使用 DISC-Law-SFT **全部 4 个数据文件**（285,781 条）对 Qwen2.5-7B-Instruct 进行 LoRA 微调，
覆盖法律问答、判决预测、文书摘要、要素抽取、检索增强等多种任务，具备综合法律能力。

- **模型类型**：LoRA adapter（增量权重，需配合基座模型使用）
- **基座模型**：Qwen2.5-7B-Instruct
- **参数规模**：20M 可训练参数（0.26%）/ adapter 78MB
- **训练数据**：285,781 条（全量）
- **序列长度**：1536（覆盖约 97% 训练样本）
- **适用场景**：法律问答、判决预测、文书分析、要素抽取等综合任务

## 能力特点

✅ 法律问答（继承 QA 能力，无退化）
✅ **判决预测**（准确引用法条、给出量刑区间、采用裁判三段论）
✅ 文书摘要、要素抽取
✅ 检索增强（可结合参考法条作答）
✅ 结构化推理（逐款分析、要点罗列清晰）

相比 QA 版：判决预测能力大幅提升（QA版会引错法条、给不出刑期，本版能准确量刑）。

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
| max_seq_length | 1536（覆盖 97% 样本） |
| batch × 梯度累积 | 1 × 16 |
| learning_rate | 5e-5 (cosine) |
| epochs | 1 |
| Loss | 1.210 → 0.670（下降 44.6%） |
| 训练时长 | ~22 小时（RTX 4090） |

## 使用方法

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"  # 或本地路径
LORA = "./LawLLM-Qwen2.5-7B-Full-1536"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, LORA)
model.eval()

# 普通问答
messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "请对案情预测判决：被告人多次盗窃他人财物，累计价值3万元，且有前科。"},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

**检索增强用法**（在问题前拼接参考法条）：
```python
question = "参考法条：\n《专利法》第十一条：...\n\n甲未经许可使用乙的专利技术生产销售牟利，如何判决？"
```

## 声明

本模型仅供研究和参考，不能替代专业律师和法律专家的意见。
基座模型 Qwen2.5-7B-Instruct 遵循其原始许可协议，数据集 DISC-Law-SFT 来自复旦大学 DISC 实验室。
