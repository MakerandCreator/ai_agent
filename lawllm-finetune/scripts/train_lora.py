"""
DISC-LawLLM LoRA 微调脚本
基于 PEFT + Transformers
适配: RTX 4090 24GB / Python 3.10
"""

import os
import torch
from dataclasses import dataclass, field
from typing import Optional
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="./models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master",
        metadata={"help": "模型路径或 HuggingFace 模型名称"}
    )
    use_fast_tokenizer: bool = field(default=True)
    trust_remote_code: bool = field(default=True)

@dataclass
class DataArguments:
    data_path: str = field(
        # 可用环境变量 DATA_PATH 覆盖（逗号分隔多个文件）
        default=os.environ.get("DATA_PATH", (
            "data/DISC-Law-SFT/DISC-Law-SFT-Pair.jsonl,"
            "data/DISC-Law-SFT/DISC-Law-SFT-Pair-QA-released.jsonl,"
            "data/DISC-Law-SFT/DISC-Law-SFT-Triplet-QA-released.jsonl,"
            "data/DISC-Law-SFT/DISC-Law-SFT-Triplet-released.jsonl"
        )),
        metadata={"help": "训练数据路径，多个文件用逗号分隔"}
    )
    max_seq_length: int = field(default=int(os.environ.get("MAX_SEQ_LEN", "1536")))

@dataclass
class LoraArguments:
    lora_r: int = field(default=8, metadata={"help": "LoRA rank"})
    lora_alpha: int = field(default=16, metadata={"help": "LoRA alpha"})
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        metadata={"help": "LoRA 目标模块，逗号分隔"}
    )

def train():
    # 1. 参数配置
    model_args = ModelArguments()
    data_args = DataArguments()
    lora_args = LoraArguments()

    # SMOKE_TEST=1 时只跑少量步骤，用于快速验证流程
    smoke_test = os.environ.get("SMOKE_TEST", "0") == "1"

    training_args = TrainingArguments(
        output_dir=os.environ.get("OUTPUT_DIR", "./output/qwen-law-lora"),
        # 实际发布的三个模型均为 1 epoch；可用环境变量 NUM_EPOCHS 覆盖
        num_train_epochs=float(os.environ.get("NUM_EPOCHS", "1")),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        fp16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        optim="adamw_torch",  # 使用 PyTorch 原生 AdamW，不依赖 bitsandbytes
        report_to=["tensorboard"],
    )

    if smoke_test:
        training_args.max_steps = 5
        training_args.num_train_epochs = 1
        training_args.save_strategy = "no"
        training_args.logging_steps = 1
        print(">>> SMOKE_TEST 模式：仅运行 5 步用于验证流程")

    print("=" * 60)
    print("DISC-LawLLM LoRA 微调")
    print("=" * 60)
    print(f"模型: {model_args.model_name_or_path}")
    print(f"数据: {data_args.data_path}")
    print(f"LoRA Rank: {lora_args.lora_r}")
    print(f"输出目录: {training_args.output_dir}")
    print("=" * 60)

    # 2. 加载模型和分词器
    print("\n[1/5] 加载模型和分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        use_fast=model_args.use_fast_tokenizer,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="right"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=model_args.trust_remote_code,
    )

    # 3. 配置 LoRA
    print("\n[2/5] 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        lora_dropout=lora_args.lora_dropout,
        target_modules=lora_args.lora_target_modules.split(","),
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. 加载数据
    print("\n[3/5] 加载数据集...")
    # data_path 支持传入单个文件或多个文件（逗号分隔）
    data_files = [p.strip() for p in data_args.data_path.split(",")]

    # 分别加载每个文件（避免不同 schema 冲突），然后合并
    from datasets import concatenate_datasets
    datasets_list = []
    for file_path in data_files:
        ds = load_dataset("json", data_files=file_path, split="train")
        datasets_list.append(ds)
        print(f"  加载 {file_path}: {len(ds)} 条")

    dataset = concatenate_datasets(datasets_list)
    print(f"  合并后总计: {len(dataset)} 条")

    SYSTEM_PROMPT = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"
    IGNORE_INDEX = -100

    def build_prompt(input_text, reference):
        """构造用户侧提示，Triplet 数据把检索到的法条作为参考知识拼接进去"""
        if reference:
            return f"参考法条：\n{reference}\n\n{input_text}"
        return input_text

    def preprocess_function(examples):
        """预处理：使用 Qwen2.5 对话模板，并对 prompt 部分做 label mask"""
        input_ids_list = []
        labels_list = []
        attention_mask_list = []

        n = len(examples["output"])
        inputs = examples.get("input", [""] * n)
        outputs = examples["output"]
        references = examples.get("reference", [None] * n)

        for input_text, output, reference in zip(inputs, outputs, references):
            user_content = build_prompt(input_text or "", reference)

            # 用 Qwen 的 chat template 构造 prompt 字符串（system + user），保留生成提示符
            # 注意：本版本 transformers 的 apply_chat_template(tokenize=True) 返回 BatchEncoding，
            # 因此先取字符串（tokenize=False）再单独编码，最稳妥。
            prompt_text = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
            # 回答部分（output + eos）
            answer_ids = tokenizer(
                output, add_special_tokens=False
            ).input_ids + [tokenizer.eos_token_id]

            input_ids = prompt_ids + answer_ids
            # prompt 部分不计算 loss
            labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids

            # 截断到最大长度
            input_ids = input_ids[: data_args.max_seq_length]
            labels = labels[: data_args.max_seq_length]

            input_ids_list.append(input_ids)
            labels_list.append(labels)
            attention_mask_list.append([1] * len(input_ids))

        return {
            "input_ids": input_ids_list,
            "labels": labels_list,
            "attention_mask": attention_mask_list,
        }

    train_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=8,
        desc="预处理数据"
    )

    print(f"训练样本数: {len(train_dataset)}")

    # 5. 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )

    # 6. 训练
    print("\n[4/5] 开始训练...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    # 7. 保存模型
    print("\n[5/5] 保存模型...")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

    print("\n" + "=" * 60)
    print("✅ 训练完成！")
    print(f"模型保存在: {training_args.output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    train()
