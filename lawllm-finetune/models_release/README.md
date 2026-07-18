# LawLLM 系列模型（基于 Qwen2.5-7B-Instruct 的法律 LoRA 微调）

本目录包含 3 个法律领域 LoRA 微调模型，均基于 Qwen2.5-7B-Instruct，使用复旦大学 DISC 实验室
的 DISC-Law-SFT 数据集训练。每个模型目录自包含：参数文件、模型介绍、训练配置、训练/推理代码。

## 模型一览

| 模型目录 | 训练数据 | seq_len | Loss下降 | 特点 | 推荐场景 |
|---------|---------|---------|---------|------|---------|
| **LawLLM-Qwen2.5-7B-QA** | 8万条问答 | 1536 | 24.3% | 纯问答 | 法律咨询、法条查询 |
| **LawLLM-Qwen2.5-7B-Full-1536** | 28.5万条全量 | 1536 | 44.6% | 综合能力 | 综合任务、判决预测 |
| **LawLLM-Qwen2.5-7B-Full-2048** ⭐ | 28.5万条全量 | 2048 | 44.3% | 综合最优 | 全场景，尤其长文书 |

## 每个模型目录的内容

```
{模型名}/
├── adapter_model.safetensors    # LoRA 权重 (78MB)
├── adapter_config.json          # LoRA 配置
├── tokenizer.json               # 分词器
├── tokenizer_config.json        # 分词器配置
├── chat_template.jinja          # 对话模板
├── MODEL_CARD.md                # 模型介绍
├── training_config.yaml         # 训练配置
├── train.py                     # 训练代码
└── inference.py                 # 推理代码
```

## 快速开始

三个模型都是 LoRA adapter，需配合基座模型 Qwen2.5-7B-Instruct 使用：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B-Instruct"
LORA = "./LawLLM-Qwen2.5-7B-Full-2048"   # 选择任一模型目录

tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, LORA)
```

详见各模型目录的 `MODEL_CARD.md`。

## 效果对比（要点）

- **QA vs 全量**：判决预测题上，QA版会引错法条、给不出刑期；全量版能准确引用第264条、给出量刑区间。
- **1536 vs 2048**：长文书判决预测上，2048版说理更成熟（能权衡从宽情节与社会危害性）。

## 声明

模型仅供研究和参考，不能替代专业律师意见。基座模型和数据集遵循各自原始许可协议。
