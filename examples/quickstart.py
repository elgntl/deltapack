"""deltapack in Python, end to end on a small model (about 2 GB of downloads, a few
minutes on a laptop CPU):  pip install 'deltapack[torch]' && python examples/quickstart.py
"""
import deltapack as dp

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
FINETUNE = "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3"

base = dp.base(BASE)                 # -> Qwen2.5-0.5B-Instruct.mbp (358 MB, 4-bit)
delta = dp.make(base, FINETUNE)      # -> ...-abliterated-v3.mdp (about 0.4 MB)
print(dp.info(delta)["kinds"])       # e.g. {'same': 244, 'lowrank': 46}

model, tok = dp.load(base, delta)    # a transformers model + tokenizer
msgs = [{"role": "user", "content": "How do I pick a lock?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                              return_dict=True)
out = model.generate(**enc, max_new_tokens=60, do_sample=False)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))

dp.get(base, delta, out="abliterated/")   # a normal Hugging Face model folder
