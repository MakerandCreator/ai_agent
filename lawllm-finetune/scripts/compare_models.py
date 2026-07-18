"""
QA 模型 vs 全量1536 模型 对比测试（CPU 推理，不干扰 GPU 训练）
一次加载基座，分别挂载两个 LoRA adapter 对比
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 强制 CPU，不抢占训练中的 GPU
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "./models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
QA_LORA = "./models_release/LawLLM-Qwen2.5-7B-QA"
FULL_LORA = "./models_release/LawLLM-Qwen2.5-7B-Full-1536"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

# 精选测试问题（覆盖不同能力）
TESTS = [
    {"q": "什么是正当防卫？防卫过当如何认定？", "ref": ""},
    {"q": "请对以下案情预测判决：被告人多次盗窃他人财物，累计价值3万元，且有前科。", "ref": ""},
]

print("加载分词器与基座模型（CPU，float32）...")
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32, trust_remote_code=True)
base.eval()
print("基座加载完成\n")

def gen(model, question, ref=""):
    uc = f"参考法条：\n{ref}\n\n{question}" if ref else question
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": uc}],
        tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=350, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

# 挂载 QA adapter
print("="*70)
print("加载 QA 模型 adapter...")
qa_model = PeftModel.from_pretrained(base, QA_LORA, adapter_name="qa")
# 再加载全量 adapter 到同一个基座
print("加载 全量1536 模型 adapter...")
qa_model.load_adapter(FULL_LORA, adapter_name="full")
print("两个 adapter 已就绪\n")

for i, t in enumerate(TESTS, 1):
    print("="*70)
    print(f"【测试 {i}】{t['q']}")
    print("="*70)

    qa_model.set_adapter("qa")
    print(f"\n--- QA模型(8万条问答) ---")
    print(gen(qa_model, t["q"], t["ref"]))

    qa_model.set_adapter("full")
    print(f"\n--- 全量1536模型(28.5万条) ---")
    print(gen(qa_model, t["q"], t["ref"]))
    print()
