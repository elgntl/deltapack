"""Markdown tables from docs/eval2/*.json (eval_pairs.py v2 output)."""
import json
import sys

F4 = 262_664_192  # plain 4-bit fine-tune pack size (bytes), same for all pairs


def table(path, title):
    r = json.load(open(path))["variants"]
    out = [f"### {title}", "",
           "| Variant | Download | vs 4-bit | Wiki KL ↓ | Chat KL ↓ | Chat top-1 |",
           "|---|---|---|---|---|---|"]
    for name, v in r.items():
        if name.startswith("ref"):
            continue
        size = v.get("download_bytes")
        if size is None:
            sz, ratio = "—", "—"
        elif size == 0:
            sz, ratio = "0", "—"
        else:
            sz = f"{size / 1e6:.2f} MB"
            ratio = f"{F4 / size:.1f}×" if size != F4 else "1×"
        out.append(f"| {name} | {sz} | {ratio} | {v['wiki']['kl']:.3f} | {v['chat']['kl']:.3f} "
                   f"| {v['chat']['top1_agree']:.3f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for path, title in zip(sys.argv[1::2], sys.argv[2::2]):
        print(table(path, title))
