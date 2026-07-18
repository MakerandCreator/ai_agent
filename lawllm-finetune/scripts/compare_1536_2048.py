"""
全量1536 vs 全量2048 对比测试（GPU 推理）
一次加载基座，切换两个 adapter 对比，重点测长文本任务
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "./models/qwen2.5-7b-instruct/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master"
LORA_1536 = "./models_release/LawLLM-Qwen2.5-7B-Full-1536"
LORA_2048 = "./models_release/LawLLM-Qwen2.5-7B-Full-2048"
SYSTEM = "你是LawLLM，一个由复旦大学DISC实验室创造的法律助手。"

# 一段较长的判决书案情（模拟长文本输入，约1500+字）
LONG_CASE = """请根据以下案情事实，推测可能的判决结果并说明理由。

经审理查明：2023年3月至2023年9月期间，被告人王某伙同李某、张某，在本市多个小区以"投资理财高额返利"为名，通过举办投资讲座、发放宣传单等方式，向社会不特定公众非法吸收资金。被告人王某作为主要organizer，负责制定返利方案、招募业务员并培训话术；李某负责财务管理和资金调配；张某负责客户开发和维护。三人承诺投资者可获得月息3%至5%的高额回报，并以新投资者的资金支付老投资者的利息和本金。

截至案发，共有328名投资者参与，涉案金额累计人民币4870万元，其中已返还投资者本息共计1230万元，造成投资者实际经济损失3640万元。经鉴定，被告人王某个人从中非法获利约680万元，李某获利约210万元，张某获利约95万元。案发后，被告人王某主动投案自首，如实供述了自己的犯罪事实，并退缴违法所得480万元；李某、张某被公安机关抓获归案，到案后如实供述。

三名被告人均系初犯，无前科劣迹。被告人王某的辩护人提出，王某具有自首情节，且积极退赃，认罪态度良好，请求从轻处罚。"""

TESTS = [
    {"name": "短问题-法条问答", "q": "非法吸收公众存款罪和集资诈骗罪有什么区别？", "ref": ""},
    {"name": "长文本-判决预测", "q": LONG_CASE, "ref": ""},
]

print("加载基座模型（GPU, fp16）...")
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
base.eval()

print("加载 1536 adapter...")
model = PeftModel.from_pretrained(base, LORA_1536, adapter_name="v1536")
print("加载 2048 adapter...")
model.load_adapter(LORA_2048, adapter_name="v2048")
print("就绪\n")

def gen(name, q, ref=""):
    uc = f"参考法条：\n{ref}\n\n{q}" if ref else q
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": uc}],
        tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=450, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    resp = tok.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
    return resp, prompt_len

for i, t in enumerate(TESTS, 1):
    print("="*72)
    print(f"【测试{i}: {t['name']}】")
    print("="*72)

    model.set_adapter("v1536")
    r1, plen = gen(t["name"], t["q"], t["ref"])
    print(f"[输入 prompt 长度: {plen} tokens]")
    print(f"\n>>> 全量1536版:\n{r1}\n")

    model.set_adapter("v2048")
    r2, _ = gen(t["name"], t["q"], t["ref"])
    print(f">>> 全量2048版:\n{r2}\n")
