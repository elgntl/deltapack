"""Markdown tables for the 7B and image-model tests (docs/eval3/*.json)."""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "docs/eval3"


def llm(path, title):
    r = json.load(open(path))
    base = r["sizes_bytes"]["base_pack"]
    print(f"\n### {title}\n")
    print(f"Base pack (Qwen2.5-7B-Instruct, q4g): {base / 1e9:.2f} GB. "
          "KL(F‖variant) per token, lower is better; top-1 = agreement with F; "
          "FT-specific = top-1 agreement only where F and the base disagree.\n")
    print("| Variant | Ships | wiki KL | chat KL | chat top-1 | FT-specific top-1 (wiki / chat) | probe KL |")
    print("|---|---|---|---|---|---|---|")
    for name, g in r["results"].items():
        ships = "—"
        if name.startswith("base pack +"):
            ships = name.split("(")[-1].rstrip(")")
        elif "plain 4-bit" in name:
            ships = f"{base / 1e9:.2f} GB (whole model)"
        elif "B 4-bit" in name:
            ships = "0 (base only)"
        fs = " / ".join(f"{g[k].get('top1_where_ft_differs_from_base', float('nan')):.2f}"
                        for k in ("wiki", "chat"))
        print(f"| {name} | {ships} | {g['wiki']['kl']:.3f} | {g['chat']['kl']:.3f} | "
              f"{g['chat']['top1']:.3f} | {fs} | {g['probe_first_token']['kl']:.3f} |")
    print("\nFirst token on the probe prompts:\n")
    print("| Variant | " + " | ".join(f"p{i + 1}" for i in range(len(r["probe_prompts"]))) + " |")
    print("|---|" + "---|" * len(r["probe_prompts"]))
    for name, toks in r["probe_first_tokens"].items():
        print(f"| {name} | " + " | ".join(f"`{t.strip() or repr(t)}`" for t in toks) + " |")
    print("\nProbes: " + "; ".join(f"p{i + 1} = {p}" for i, p in enumerate(r["probe_prompts"])))


def image(path):
    r = json.load(open(path))
    print("\n### SD1.5 UNet\n")
    print(f"Base pack (SD1.5 UNet, q4g): {r['sizes_bytes']['base_q4'] / 1e6:.0f} MB. "
          "eps rel err = ‖ε_v − ε_F‖/‖ε_F‖; gap left = ‖ε_v − ε_F‖/‖ε_B16 − ε_F‖ "
          "(1.0 = as far from the fine-tune as the fp16 base); PSNR to the fine-tune's image, same seed.\n")
    for ft, rows in r["pairs"].items():
        print(f"\n**{ft}**\n")
        print("| Variant | eps rel err | gap left | PSNR dB |")
        print("|---|---|---|---|")
        for name, v in rows.items():
            print(f"| {name} | {v['eps_rel_err']:.4f} | {v['eps_gap_left']:.3f} | {v['psnr_db_mean']:.1f} |")


for f, t in (("qwen7b_abliterated.json", "Qwen2.5-7B-Instruct → abliterated-v2 (huihui-ai)"),
             ("qwen7b_uncensored.json", "Qwen2.5-7B-Instruct → Instruct-Uncensored (Orion-zhen, SFT+DPO)")):
    if os.path.exists(f"{D}/{f}"):
        llm(f"{D}/{f}", t)
if os.path.exists(f"{D}/image_eval.json"):
    image(f"{D}/image_eval.json")
