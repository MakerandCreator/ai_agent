"""
推理脚本 - 使用训练好的 LoRA 模型
与 train_lora.py 的对话模板保持一致（Qwen2.5 chat template）
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 与训练时一致的 system prompt
SYSTEM_PROMPT = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

# 路径配置
BASE_MODEL = "./models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
LORA_PATH = "./models_release/LawLLM-Qwen2.5-7B-QA"


def load_model(base_model_path, lora_path):
    """加载基础模型和 LoRA 权重"""
    print(f"加载基础模型: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"加载 LoRA 权重: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    return model, tokenizer


def inference(model, tokenizer, question, reference="", max_new_tokens=1024):
    """
    推理函数
    question: 用户问题/指令
    reference: 可选的参考法条（对应 Triplet 数据的检索增强场景）
    """
    user_content = f"参考法条：\n{reference}\n\n{question}" if reference else question

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    # 只解码新生成的部分
    generated = outputs[0][inputs.input_ids.shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    return response.strip()


if __name__ == "__main__":
    model, tokenizer = load_model(BASE_MODEL, LORA_PATH)

    print("=" * 60)
    print("DISC-LawLLM 推理测试")
    print("=" * 60)

    test_cases = [
        {"question": "生产销售假冒伪劣商品罪如何判刑？", "reference": ""},
        {"question": "什么是合同法中的要约？", "reference": ""},
        {
            "question": "根据案情推测判决结果：甲未经许可使用乙的专利技术生产销售牟利。",
            "reference": "《专利法》第十一条：发明和实用新型专利权被授予后，任何单位或者个人未经专利权人许可，都不得实施其专利。",
        },
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n测试 {i}:")
        print(f"问题: {case['question']}")
        if case["reference"]:
            print(f"参考: {case['reference']}")
        response = inference(model, tokenizer, case["question"], case["reference"])
        print(f"回答: {response}")
        print("-" * 60)
