"""deltapack command line.

Everyday commands: base, make, get, info, chat.
Advanced: measure, pick-base, calibrate, pack-base, pack, apply, verify, check,
export, export-lora, keygen, sign."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from . import hw
from . import methods as M
from . import pack as P
from . import st
from . import ui
from .measure import measure
from .pick import pick_base


def _method_opts(p):
    g = p.add_argument_group("delta method options")
    g.add_argument("--energy", type=float, default=0.99,
                   help="lowrank/auto: fraction of update energy to keep (default 0.99)")
    g.add_argument("--max-rank", type=int, default=64, help="lowrank/auto: rank cap (default 64)")
    g.add_argument("--outliers", type=float, default=0.01,
                   help="sign1/auto: fraction stored exactly; 0 = pure 1-bit (default 0.01)")
    g.add_argument("--codec", choices=("lzma", "zlib"), default="lzma",
                   help="stream compression (default lzma: ~8%% smaller, slower)")
    g.add_argument("--absorb", action="store_true",
                   help="lowrank/auto: also fit the base's 4-bit error in the kept directions (LoftQ)")


def _advanced(parser):
    g = parser.add_argument_group("limits (enable auto-v2; --target-size and --max-kl also go with "
                                  "--method auto-v3)")
    g.add_argument("--target-size", help="hard file limit including metadata, e.g. 50MB or 48MiB")
    g.add_argument("--optimize", choices=("size", "quality"),
                   help="default quality with a byte limit, otherwise size")
    g.add_argument("--max-error", type=float, help="maximum relative RMS error per tensor")
    g.add_argument("--max-kl", type=float, help="run the result on prompts and refuse it if its answers are further than "
                        "this from the fine-tune's (KL; 0 = identical, 4-bit copies of small models "
                        "score 0.1-0.3)")
    g.add_argument("--eval-text", help="UTF-8 prompt file for --max-kl, one prompt per line")


def _controls(a):
    return {key: getattr(a, key) for key in
            ("target_size", "max_kl", "optimize", "max_error", "eval_text")
            if getattr(a, key) is not None}


def _hess(path):
    if not path:
        return None
    from .tlm import load_hessians
    return load_hessians(path)


def _opt(a):
    return M.Options(energy=a.energy, max_rank=a.max_rank, outliers=a.outliers,
                     absorb=getattr(a, "absorb", False), codec=getattr(a, "codec", "lzma"))


def _size(p):
    return os.path.getsize(p)


DESCRIPTION = """Ship a base model once, then each fine-tune as a small delta pack.

everyday commands:
  chat   PACK...                  try it in the terminal
  get    PACK... -o DIR           rebuild the fine-tune as a normal model folder
  base   MODEL                    make a 4-bit base pack (.mbp)
  make   BASE FINETUNE            make a delta pack (.mdp) for a fine-tune
  info   PACK                     show what a pack holds
  list                            packs on this computer
  doctor                          check your setup

A PACK is a .mbp/.mdp file or a pack on Hugging Face ("org/repo" or
"org/repo/file.mdp"). Give a delta alone and the base it goes on is found and
downloaded. MODEL and FINETUNE can be a local folder or a Hugging Face name.
"""

EXAMPLES = """examples:
  deltapack base Qwen/Qwen2.5-0.5B-Instruct
  deltapack make Qwen2.5-0.5B-Instruct.mbp huihui-ai/Qwen2.5-0.5B-Instruct-abliterated
  deltapack get  Qwen2.5-0.5B-Instruct.mbp Qwen2.5-0.5B-Instruct-abliterated.mdp -o abliterated/
  deltapack chat Qwen2.5-0.5B-Instruct-abliterated.mdp     (finds the base pack by itself)
  deltapack serve Qwen2.5-0.5B-Instruct-abliterated.mdp    (chat page at http://localhost:8000/)
  deltapack ollama Qwen2.5-0.5B-Instruct-abliterated.mdp

Run `deltapack COMMAND -h` for a command's options."""


def _machine(p, device: bool = True):
    g = p.add_argument_group("this computer")
    g.add_argument("--threads", type=int, metavar="N",
                   help="CPU threads (default: one for each core, fewer if memory is short)")
    if device:
        g.add_argument("--device", help="where the math is done: auto (default: a CUDA graphics "
                                        "card if there is one), cpu, cuda")


def _simple_commands(sub):
    b = sub.add_parser("base", help="make a 4-bit base pack (.mbp) from a model",
                       description="Make a 4-bit base pack from a model folder or a Hugging "
                                   "Face name. The pack also carries the model's config, "
                                   "tokenizer and chat template.")
    b.add_argument("model", help="model folder or Hugging Face name")
    b.add_argument("-o", "--out", help="output file (default: <model name>.mbp)")
    b.add_argument("--output-bits", type=int, choices=(4, 8), default=8,
                   help="bits for the output layer (default 8: more accurate, a little bigger)")
    b.add_argument("-q", "--quiet", action="store_true")
    _machine(b)

    m = sub.add_parser("make", help="make a delta pack (.mdp) for a fine-tune",
                       description="Make a delta pack that turns BASE (plus any --on deltas) "
                                   "into FINETUNE.")
    m.add_argument("base", help="base pack: a .mbp file or one on Hugging Face (org/repo)")
    m.add_argument("finetune", help="fine-tuned model: folder, Hugging Face name, or a GGUF "
                                    "file (FILE.gguf or org/repo/FILE.gguf)")
    m.add_argument("-o", "--out", help="output file (default: <fine-tune name>.mdp)")
    m.add_argument("--on", action="append", default=[], metavar="DELTA",
                   help="build on top of these deltas, in order (a chain: e.g. base -> "
                        "Instruct -> your fine-tune). Repeatable.")
    m.add_argument("--method", choices=M.PACK_METHODS, default="auto",
                   help="auto (default): small adapters where they fit, new 4-bit codes "
                        "elsewhere. grid4: always new 4-bit codes (larger, needs nothing "
                        "else). auto-v2: also tries changed rows, blocks and single "
                        "weights, and the limits below (slower; opens in deltapack 0.6 "
                        "or later). auto-v3: runs the fine-tune to measure where "
                        "precision counts, for models that changed a lot: mostly smaller "
                        "and much closer (needs PyTorch, takes minutes; opens in deltapack "
                        "0.11 or later). The others force one kind.")
    m.add_argument("--base-weights", metavar="MODEL",
                   help="original weights of the model the delta goes on. Found "
                        "automatically when the base was made from a Hugging Face name.")
    m.add_argument("-q", "--quiet", action="store_true")
    _machine(m)
    _method_opts(m)
    _advanced(m)
    m.add_argument("--calib", help="fine-tune calibration file from deltapack calibrate")

    c = sub.add_parser("collection", help="build a shared base and a tree of verified deltas")
    c.add_argument("models", nargs="+", help="model folders or Hugging Face names")
    c.add_argument("-o", "--out", required=True, help="new directory for packs and collection.json")
    c.add_argument("--root", help="one of the model arguments (default sampled base picker)")
    c.add_argument("--max-depth", type=int, default=3, help="maximum number of deltas per model")
    c.add_argument("--max-chain-bytes", help="maximum total download per model including base")
    c.add_argument("--max-load-ms", type=float, help="measured CPU reconstruction limit")
    c.add_argument("--max-error", type=float, help="maximum whole-model relative RMS error")
    c.add_argument("--max-kl", type=float, help="KL limit for each delivered causal LM")
    c.add_argument("--eval-text", help="UTF-8 prompts for --max-kl")
    c.add_argument("-q", "--quiet", action="store_true")
    _machine(c)
    _method_opts(c)

    g = sub.add_parser("get", help="rebuild a model from a base pack and deltas",
                       description="Apply deltas to a base pack and write the result as a "
                                   "normal Hugging Face model folder (loads with "
                                   "transformers, vLLM, diffusers...), or as a 4-bit .mbp if "
                                   "the output ends in .mbp. Every hash is checked.")
    g.add_argument("packs", nargs="+", metavar="PACK", help="a delta (its base is found and downloaded), or base + deltas in order: files or Hugging Face names (org/repo)")
    g.add_argument("-o", "--out", required=True, help="output folder (or file.mbp)")
    g.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto",
                   help="weights dtype in the folder (auto: fp16 for 4-bit-coded weights, "
                        "others as stored)")
    g.add_argument("--strength", type=float, metavar="X",
                   help="apply the last delta at strength X (1 = as made, 0.5 = halfway, "
                        "0 = off, above 1 = stronger)")
    g.add_argument("-q", "--quiet", action="store_true")
    _machine(g, device=False)

    mg = sub.add_parser("merge", help="merge deltas into one delta",
                        description="Merge deltas made for the same base (and --on chain) into "
                                    "one delta. Each delta is at strength 1 (their changes add "
                                    "up) unless --strength gives one number per delta. With one "
                                    "delta and --strength, writes that delta at that strength.")
    mg.add_argument("base", help="base pack (.mbp)")
    mg.add_argument("deltas", nargs="+", metavar="DELTA", help="deltas to merge")
    mg.add_argument("-o", "--out", required=True, help="output delta (.mdp)")
    mg.add_argument("--on", action="append", default=[], metavar="DELTA",
                    help="the deltas were made on base + these (in order)")
    mg.add_argument("--strength", metavar="A,B,...",
                    help="optional: one strength per delta, e.g. 1,0.5 (default: all 1)")
    mg.add_argument("-q", "--quiet", action="store_true")
    _machine(mg)

    gg = sub.add_parser("gguf", help="export to GGUF for llama.cpp and Ollama (no requantizing)",
                        description="Write base + deltas as one GGUF file (Q4_0) and an Ollama "
                                    "Modelfile. The base's 4-bit codes are copied exactly; "
                                    "tensors the deltas change with layers on top are merged "
                                    "and stored as 8-bit (Q8_0). Supports Llama and Qwen2/Qwen3 "
                                    "models.")
    gg.add_argument("packs", nargs="+", metavar="PACK", help="a delta (its base is found and downloaded), or base + deltas in order: files or Hugging Face names (org/repo)")
    gg.add_argument("-o", "--out", required=True, help="output file (.gguf)")
    gg.add_argument("--lora", action="store_true",
                    help="keep low-rank layers exact in OUT.lora.gguf, for llama.cpp's --lora")
    gg.add_argument("--adapter-only", action="store_true",
                    help="write only that adapter (for a delta made only of low-rank layers)")
    gg.add_argument("--strength", type=float, metavar="X",
                    help="apply the last delta at strength X (1 = as made, 0.5 = halfway, "
                         "0 = off, above 1 = stronger)")
    gg.add_argument("--merge-type", choices=("q8_0", "q6_k"), default="q8_0",
                    help="how tensors the deltas change are stored: q8_0 (default) or q6_k "
                         "(smaller; Q8_0 where rows aren't a multiple of 256)")
    gg.add_argument("--llama-cpp", metavar="DIR",
                    help="a llama.cpp checkout to take the converter from (default: a "
                         "pinned copy, downloaded once)")
    gg.add_argument("-q", "--quiet", action="store_true")
    _machine(gg, device=False)

    fg = sub.add_parser("from-gguf", help="turn a GGUF file into a normal safetensors model",
                        description="Write a GGUF model (llama.cpp, Ollama, LM Studio) as a "
                                    "normal Hugging Face model folder with safetensors "
                                    "weights. With --base, the rounding in the file is told "
                                    "apart from the fine-tune's changes. To make a delta, "
                                    "`deltapack make BASE FILE.gguf` does this by itself.")
    fg.add_argument("gguf", metavar="FILE.gguf",
                    help="GGUF file, or one on Hugging Face (org/repo/FILE.gguf)")
    fg.add_argument("-o", "--out", help="output folder (default: the file's name)")
    fg.add_argument("--base", metavar="MODEL",
                    help="the model it was fine-tuned from, folder or Hugging Face name: its "
                         "settings and tokenizer are used, and its weights where the "
                         "fine-tune didn't change them")
    fg.add_argument("-q", "--quiet", action="store_true")
    _machine(fg, device=False)

    ol = sub.add_parser("ollama", help="put base + deltas into Ollama in one step",
                        description="Export to GGUF (as `deltapack gguf` does) and add the result "
                                    "to Ollama with `ollama create`; then `ollama run NAME`. The "
                                    "GGUF file is deleted afterwards (Ollama keeps a copy). "
                                    "Needs Ollama, running.")
    ol.add_argument("packs", nargs="+", metavar="PACK", help="a delta (its base is found and downloaded), or base + deltas in order: files or Hugging Face names (org/repo)")
    ol.add_argument("--name", help="Ollama model name (default: the fine-tune's name, e.g. "
                                   "qwen2.5-0.5b-instruct-abliterated-v3)")
    ol.add_argument("--strength", type=float, metavar="X",
                    help="apply the last delta at strength X (the name gets a :strength-X tag)")
    ol.add_argument("--merge-type", choices=("q8_0", "q6_k"), default="q8_0",
                    help="how tensors the deltas change are stored (see gguf -h)")
    ol.add_argument("--keep", metavar="DIR", help="also keep the GGUF file and Modelfile in DIR")
    ol.add_argument("--llama-cpp", metavar="DIR", help="see gguf -h")
    ol.add_argument("-q", "--quiet", action="store_true")
    _machine(ol, device=False)

    sv = sub.add_parser("serve", help="chat page and OpenAI-compatible server: deltas as models",
                        description="Serve a base pack and its deltas: a chat page in the "
                                    "browser (http://localhost:8000/) and an OpenAI-compatible "
                                    "API (/v1/chat/completions, /v1/completions, /v1/models, with "
                                    "streaming). The model stays in memory once; each delta is a "
                                    "model name, and a request for it swaps in only the tensors "
                                    "it changes. Needs torch + transformers.")
    sv.add_argument("models", nargs="+", metavar="[NAME=]PACK[,PACK]",
                    help="what to serve: deltas (files or Hugging Face names; a chain is "
                         "comma-separated, bottom first) and optionally their base pack. The "
                         "name defaults to the file name; the base is served as 'base'.")
    sv.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (this computer only)")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--device", help="cpu, cuda, mps (default: cuda if available)")
    sv.add_argument("--api-key", default=os.environ.get("DELTAPACK_API_KEY"),
                    help="require this bearer key (default: $DELTAPACK_API_KEY, or none)")
    sv.add_argument("--max-tokens", type=int, metavar="N",
                    help="cap every reply at N tokens (for a server others use)")
    sv.add_argument("-q", "--quiet", action="store_true")
    _machine(sv, device=False)

    pu = sub.add_parser("push", help="upload a pack to Hugging Face",
                        description="Upload a pack to a Hugging Face model repo (made if "
                                    "needed) and list it on the repo's card. Needs a write "
                                    "token: `hf auth login` or HF_TOKEN.")
    pu.add_argument("pack", help="a .mbp or .mdp file")
    pu.add_argument("repo", nargs="?", help="Hugging Face repo, e.g. you/my-deltas "
                                            "(default: you/<pack name>-deltapack)")
    pu.add_argument("--private", action="store_true", help="make the repo private if new")
    pu.add_argument("-q", "--quiet", action="store_true")
    se = sub.add_parser("search", help="find deltas on Hugging Face for a base pack",
                        description="List the deltas on Hugging Face that go on a pack (and "
                                    "the deltas that go on those), found by fingerprint. With "
                                    "no pack, list all deltapack repos' packs. Finds packs "
                                    "uploaded with `deltapack push` from version 0.4 on.")
    se.add_argument("pack", nargs="?", help="a .mbp/.mdp file, org/repo/file on Hugging Face, "
                                            "or a root hash")
    se.add_argument("--limit", type=int, default=50, help="most repos to look at (default 50)")
    se.add_argument("--json", action="store_true", help="print JSON")

    pl = sub.add_parser("pull", help="download a delta and the base it goes on",
                        description="Download a pack from Hugging Face together with the "
                                    "base (and any deltas) it goes on, found by fingerprint.")
    pl.add_argument("ref", help="org/repo or org/repo/file.mdp")
    pl.add_argument("-q", "--quiet", action="store_true")

    i = sub.add_parser("info", help="show what a pack holds")
    i.add_argument("pack", help="a .mbp/.mdp file or a pack on Hugging Face")
    i.add_argument("--json", action="store_true", help="print JSON")

    sub.add_parser("doctor", help="check what is installed and how to fix what is missing",
                   description="Check Python packages, GPU, the GGUF converter, Ollama and "
                               "disk space, and print the commands that fix what is missing.")

    ls = sub.add_parser("list", help="packs on this computer",
                        description="List the packs in this folder and those downloaded from "
                                    "Hugging Face (they can be used by name, offline too).")
    ls.add_argument("folder", nargs="?", default=".", help="folder to look in (default: here)")
    ls.add_argument("--json", action="store_true", help="print JSON")

    c = sub.add_parser("chat", help="chat with base + deltas (needs torch + transformers)",
                       description="Chat with a model in the terminal. Give a delta and its "
                                   "base is found by itself, e.g. deltapack chat org/repo.")
    c.add_argument("packs", nargs="+", metavar="PACK", help="a delta (its base is found and downloaded), or base + deltas in order: files or Hugging Face names (org/repo)")
    c.add_argument("-p", "--prompt", help="answer one message and exit")
    c.add_argument("--system", help="system prompt")
    c.add_argument("--max-new-tokens", type=int, default=256)
    c.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    c.add_argument("--device", help="cpu, cuda, mps (default: cuda if available)")
    _machine(c, device=False)
    c.add_argument("--strength", type=float, metavar="X",
                   help="apply the last delta at strength X (1 = as made, 0.5 = halfway, "
                        "0 = off, above 1 = stronger)")


def _print_info(r):
    print(f"{r['path']}")
    print(f"  {r['kind']}, {ui.size(r['bytes'])}, {r['tensors']} tensors"
          + (", signed" if r["signed"] else ""))
    if r["kind"] == "base pack":
        print(f"  model:   {r['model'] or '(not recorded)'}"
              + (f"  ({r['source_dtype']} originally)" if r.get("source_dtype") else ""))
        files = ", ".join(r["files"]) or "none (made before 0.2: weights only)"
        print(f"  files:   {files}")
        rule = {"search": ", scale search", "amax7": ", scale from the largest weight"}
        print(f"  4-bit:   groups of {r['group']}{rule.get(r.get('scale_rule'), '')}"
              + (", output layer 8-bit" if r["kinds"].get("q8g") else ""))
    else:
        print(f"  model:   {r['model'] or '(not recorded)'}")
        print(f"  goes on: {r['goes_on'] or '(not recorded)'}  (base root {r['needs_root'][:12]}…)")
        if "encoder" in r:
            print(f"  encoder: {r['method']} (optimize {r['optimize']})")
            if "target_bytes" in r:
                print(f"  budget:  {r['bytes']:,} / {r['target_bytes']:,} bytes")
            if "kl" in r:
                print(f"  KL:      {r['kl']:.8g} over {r['eval_tokens']} tokens")
        files = ", ".join(f"{k} ({v})" for k, v in sorted(r["files"].items()) if v != "same")
        print(f"  files:   {files or 'same as the base'}")
    mix = ", ".join(f"{k} {v}" for k, v in sorted(r["kinds"].items(), key=lambda x: -x[1]))
    print(f"  tensors: {mix}")
    print(f"  root:    {r['root'][:16]}…")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deltapack", description=DESCRIPTION, epilog=EXAMPLES,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"deltapack {__version__}")
    ap.add_argument("--debug", action="store_true", help="show full tracebacks on errors")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    _simple_commands(sub)

    m = sub.add_parser("measure", help="Phase 0 stats for a base/fine-tune pair")
    m.add_argument("base"); m.add_argument("finetune")
    m.add_argument("--group", type=int, default=32)
    m.add_argument("--svd-rank", type=int, default=0)
    m.add_argument("--json", help="write full per-tensor report here")
    m.add_argument("--methods", default="",
                   help="also compare these methods, comma-separated: lowrank,sign1,auto")
    _method_opts(m)

    pk = sub.add_parser("pick-base", help="choose the base that minimizes the whole collection")
    pk.add_argument("models", nargs="+")
    pk.add_argument("--sample", type=float, default=0.25, help="fraction of rows sampled")
    pk.add_argument("--json")
    _method_opts(pk)

    c = sub.add_parser("calibrate", help="collect layer input statistics (needs torch)")
    c.add_argument("model"); c.add_argument("out")
    c.add_argument("--tokenizer", help="dir with tokenizer files (default: model dir)")
    c.add_argument("--text", default="models/eval/ultrachat_test_gen.parquet",
                   help="UltraChat-style parquet with a 'messages' column")
    c.add_argument("--seqs", type=int, default=32)
    c.add_argument("--len", type=int, default=512)

    b = sub.add_parser("pack-base", help="model -> base.mbp (q4g)")
    b.add_argument("model"); b.add_argument("out")
    b.add_argument("--group", type=int, default=32)
    b.add_argument("--output-bits", type=int, choices=(4, 8), default=8)
    b.add_argument("--source", default="")
    b.add_argument("--calib", help="statistics of the BASE model (deltapack calibrate) -> GPTQ codes")

    d = sub.add_parser("pack", help="base.mbp + fine-tune -> delta.mdp")
    d.add_argument("base_pack"); d.add_argument("finetune"); d.add_argument("out")
    d.add_argument("--id", default="")
    d.add_argument("--on", action="append", default=[], metavar="DELTA",
                   help="stack on base_pack + these deltas (in order, repeatable): the parent "
                        "is that chain, read lazily; --base-weights is then the parent's "
                        "original weights (e.g. the Instruct model)")
    d.add_argument("--method", choices=M.PACK_METHODS, default="auto",
                   help="grid4: patch mode, plain 4-bit result; lowrank / sign1: unmerged "
                        "adapter-style deltas; auto: lowrank where the update is low-rank, "
                        "else grid4")
    d.add_argument("--base-weights", help="original base model: needed for lowrank/sign1/auto; "
                                          "for grid4 it lets unchanged tensors ship as 'same'")
    d.add_argument("-v", "--verbose", action="store_true")
    d.add_argument("--calib", help="statistics of the FINE-TUNE (deltapack calibrate): "
                                   "calibrated encoding for every method")
    d.add_argument("--stamp", action="store_true",
                   help="measure KL vs the fine-tune and store eval + fingerprint (needs torch)")
    d.add_argument("--gate-kl", type=float,
                   help="refuse to write the delta if KL vs the fine-tune exceeds this (implies --stamp)")
    d.add_argument("--tokenizer", help="tokenizer dir for --stamp/--gate-kl (default: fine-tune dir)")
    d.add_argument("--text", default="models/eval/ultrachat_test_gen.parquet")
    _method_opts(d)
    _advanced(d)

    a = sub.add_parser("apply", help="base.mbp + delta.mdp [delta.mdp ...] -> finetune.mbp "
                                     "(verified; several deltas apply as a chain, in order)")
    a.add_argument("base_pack"); a.add_argument("deltas", nargs="+", metavar="delta")
    a.add_argument("out")

    v = sub.add_parser("verify", help="check every hash of a .mbp or .mdp (and its signature)")
    v.add_argument("pack")
    v.add_argument("--pubkey", help="require a valid signature by this key (hex or file)")

    ck = sub.add_parser("check", help="fingerprint an applied .mbp against its delta (needs torch)")
    ck.add_argument("pack"); ck.add_argument("delta")
    ck.add_argument("--config", required=True, help="dir with config.json")
    ck.add_argument("--tokenizer", required=True)

    el = sub.add_parser("export-lora", help="lowrank delta -> PEFT LoRA adapter folder")
    el.add_argument("delta"); el.add_argument("out_dir")
    el.add_argument("--base-model", default="", help="name recorded in adapter_config.json")
    el.add_argument("--allow-partial", action="store_true",
                    help="export lowrank tensors and skip the rest (they are listed)")

    kg = sub.add_parser("keygen", help="create an ed25519 signing key")
    kg.add_argument("private"); kg.add_argument("public")

    sg = sub.add_parser("sign", help="sign a pack's manifest")
    sg.add_argument("pack"); sg.add_argument("private")

    e = sub.add_parser("export", help=".mbp -> fp16 safetensors (deltas materialized)")
    e.add_argument("pack"); e.add_argument("out")
    for p in (b, d):
        _machine(p)
    for p in (m, pk, c, a, v, e):
        _machine(p, device=False)

    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):     # e.g. a Windows pipe in cp1252: no crash on "—"
        enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if enc and enc != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        if getattr(args, "threads", None) is not None:
            hw.set_threads(args.threads)
        if args.cmd not in ("chat", "serve") and getattr(args, "device", None):
            hw.set_device(args.device)
        return _run(args) or 0
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as ex:  # friendly by default, full traceback with --debug
        if args.debug:
            raise
        known = (P.IntegrityError, st.FormatError, ValueError, FileNotFoundError,
                 PermissionError, IsADirectoryError, NotADirectoryError, FileExistsError)
        msg = str(ex) if isinstance(ex, known) else (
            f"unexpected {type(ex).__name__}: {ex} (run with --debug for details)")
        if isinstance(ex, FileNotFoundError) and ex.filename:
            msg = f"{ex.filename}: no such file or folder"
        print(f"error: {msg}", file=sys.stderr)
        return 1


def _q(s: str) -> str:
    import shlex
    return shlex.quote(s)


def _run(args):
    from . import api
    if args.cmd == "base":
        api.base(args.model, args.out, output_bits=args.output_bits, quiet=args.quiet)
    elif args.cmd == "make":
        api.make(args.base, args.finetune, args.out, on=tuple(args.on), method=args.method,
                 base_weights=args.base_weights, opt=_opt(args), quiet=args.quiet,
                 calib=args.calib, **_controls(args))
    elif args.cmd == "collection":
        from .make_collection import collection
        result = collection(args.models, args.out, root=args.root, max_depth=args.max_depth,
                            max_chain_bytes=args.max_chain_bytes, max_load_ms=args.max_load_ms,
                            max_error=args.max_error, max_kl=args.max_kl, eval_text=args.eval_text,
                            opt=_opt(args), quiet=args.quiet)
        if not args.quiet:
            print(f"{len(result['models'])} models, {result['total_bytes']:,} pack bytes")
    elif args.cmd == "get":
        api.get(*args.packs, out=args.out, dtype=args.dtype, quiet=args.quiet,
                strength=args.strength)
    elif args.cmd == "merge":
        try:
            strength = ([float(x) for x in args.strength.split(",")] if args.strength
                        else None)
        except ValueError:
            raise ValueError("--strength takes numbers separated by commas, e.g. 1,0.5") from None
        api.merge(args.base, *args.deltas, out=args.out, on=tuple(args.on), strength=strength,
                  quiet=args.quiet)
    elif args.cmd == "gguf":
        api.gguf(*args.packs, out=args.out, lora=args.lora,
                 adapter_only=args.adapter_only,
                 llama_cpp=args.llama_cpp, quiet=args.quiet, strength=args.strength,
                 merge_type=args.merge_type)
    elif args.cmd == "from-gguf":
        api.from_gguf(args.gguf, args.out, base=args.base, quiet=args.quiet)
    elif args.cmd == "ollama":
        api.ollama(*args.packs, name=args.name, strength=args.strength,
                   merge_type=args.merge_type, keep=args.keep, llama_cpp=args.llama_cpp,
                   quiet=args.quiet)
    elif args.cmd == "serve":
        from .serve import run as serve
        serve(None, args.models, host=args.host, port=args.port, device=args.device,
              api_key=args.api_key, quiet=args.quiet, max_tokens=args.max_tokens)
    elif args.cmd == "search":
        found = api.search(args.pack, limit=args.limit)
        if args.json:
            print(json.dumps(found, indent=1))
        elif not found:
            print("nothing found" + (" that goes on this pack" if args.pack else ""))
        else:
            if args.pack:
                print(f"deltas that go on {args.pack}:")
            for p in found:
                pad = "  " * (p["level"] + 1)
                what = (f"base pack of {p.get('model') or '?'}" if p.get("kind") == "base pack"
                        else f"-> {p.get('model') or '?'}")
                size = ui.size(p["bytes"]) if p.get("bytes") else "?"
                print(f"{pad}{p['ref']}  {what}  ({size}"
                      + (f", {p['method']})" if p.get("method") else ")"))
            first = next((p["ref"] for p in found if p.get("kind") != "base pack"), None)
            if first:
                print(f"\ntry one:  deltapack chat {first}")
    elif args.cmd == "push":
        api.push(args.pack, args.repo, private=args.private, quiet=args.quiet)
    elif args.cmd == "pull":
        paths = api.pull(args.ref, quiet=args.quiet)
        for p in paths:
            print(p)
        if not args.quiet:
            print("\nchat with it:\n  deltapack chat " + " ".join(_q(p) for p in paths))
    elif args.cmd == "info":
        r = api.info(args.pack)
        print(json.dumps(r, indent=1)) if args.json else _print_info(r)
    elif args.cmd == "doctor":
        from .doctor import run as doctor
        return doctor()
    elif args.cmd == "list":
        found = api.packs(args.folder)
        if args.json:
            print(json.dumps(found, indent=1))
        elif not found:
            print("no packs here or downloaded yet (try: deltapack search)")
        else:
            for where, title in (("here", f"in {os.path.abspath(args.folder)}:"),
                                 ("downloaded", "downloaded from Hugging Face:")):
                rows = [r for r in found if r["where"] == where]
                if rows:
                    print(title)
                for r in rows:
                    what = (f"base pack of {r['model'] or '?'}" if r["kind"] == "base pack"
                            else f"delta -> {r['model'] or '?'}")
                    print(f"  {r['ref']}  {what}  ({ui.size(r['bytes'])})")
    elif args.cmd == "chat":
        from .chat import run
        run(args.packs[0], args.packs[1:], args.prompt, args.system, args.max_new_tokens,
            args.temperature, args.device, args.strength)
    elif args.cmd == "measure":
        meths = tuple(x for x in args.methods.split(",") if x)
        bad = set(meths) - set(M.METHODS)
        if bad:
            raise ValueError(f"unknown method(s) {sorted(bad)}")
        with ui.Steps(1) as go:
            rep = measure(args.base, args.finetune, args.group, args.svd_rank,
                          methods=meths, opt=_opt(args), log=lambda *a: None, progress=go)
            go.done()
        if args.json:
            with open(args.json, "w") as f:
                json.dump(rep, f, indent=1)
        print(json.dumps(rep["summary"], indent=1))
    elif args.cmd == "pick-base":
        with ui.Steps(1) as go:
            rep = pick_base(args.models, _opt(args), args.sample, log=lambda *a: None, progress=go)
            go.done()
        if args.json:
            with open(args.json, "w") as f:
                json.dump(rep, f, indent=1)
        for c in sorted(rep["candidates"], key=lambda c: c["total_delta_bytes"]):
            mark = "*" if c["base"] == rep["recommended_base"] else " "
            print(f"{mark} {c['base']:60s} deltas={c['total_delta_bytes'] / 1e6:9.1f} MB"
                  f"  update kept={c['mean_update_kept']:.3f}")
        print(f"recommended base: {rep['recommended_base']}")
    elif args.cmd == "calibrate":
        from . import tlm
        with ui.Steps(4) as go:
            go.step("Loading the model")
            model = tlm.load(args.model, args.model)
            go.step("Reading the text")
            toks = tlm.chat_tokens(args.tokenizer or args.model, args.text, seqs=args.seqs,
                                   length=args.len)
            hs = tlm.collect_hessians(model, toks, progress=go)
            go.step("Saving")
            tlm.save_hessians(args.out, hs, {"model": args.model, "tokens": int(toks.numel()),
                                             "text": os.path.basename(args.text)})
            go.done()
        print(f"wrote {args.out}: {len(hs)} layers, {toks.numel()} tokens")
    elif args.cmd == "pack-base":
        with ui.Steps(2) as go:
            meta = P.pack_base(args.model, args.out, args.group, args.source,
                               hess=_hess(args.calib), calib_path=args.calib,
                               output_bits=args.output_bits, progress=go)
            go.done()
        print(f"wrote {args.out} ({_size(args.out):,} B) root={meta['root_sha256'][:16]}")
    elif args.cmd == "pack":
        parent = P.open_chain(args.base_pack, *args.on) if args.on else args.base_pack
        if (args.stamp or args.gate_kl is not None) and (_controls(args) or args.method in M.ADVANCED):
            raise ValueError("use --max-kl and --eval-text with adaptive encoding")
        if args.method == "auto" and not args.base_weights and not _controls(args):
            print("note: no --base-weights, so using grid4", file=sys.stderr)
            args.method = "grid4"
        with ui.Steps(None) as go:
            meta = P.pack_delta(parent, args.finetune, args.out, args.id,
                                method=args.method, base_weights=args.base_weights,
                                opt=_opt(args), log=print if args.verbose else None, progress=go,
                                hess=_hess(args.calib), calib_path=args.calib, **_controls(args))
            if args.stamp or args.gate_kl is not None:
                from .quality import gate_and_stamp
                ev = gate_and_stamp(parent, args.out, args.finetune, args.tokenizer or
                                    args.finetune, args.text, args.gate_kl, progress=go)
            go.done()
        print(f"kinds: {meta['kinds']}")
        if args.stamp or args.gate_kl is not None:
            print(f"quality: KL={ev['kl']:.4f} top1={ev['top1_agree']:.3f}"
                  + (f" (gate {args.gate_kl}: pass)" if args.gate_kl is not None else ""))
        r = _size(args.base_pack) / max(_size(args.out), 1)
        print(f"wrote {args.out} ({_size(args.out):,} B, {r:.1f}x smaller than base pack)")
    elif args.cmd == "apply":
        with ui.Steps(2) as go:
            parent = P.open_chain(args.base_pack, *args.deltas[:-1])
            meta = P.apply_delta(parent, args.deltas[-1], args.out, progress=go)
            go.done()
        print(f"wrote {args.out}, all tensor hashes verified, root={meta['root_sha256'][:16]}")
    elif args.cmd == "verify":
        fmt = st.SafeFile(args.pack).metadata.get("format")
        if fmt == P.MDP:
            with ui.Steps(1) as go:
                info = P.verify_delta(args.pack, progress=go)
                go.done()
            print(f"OK delta, {info['tensors']} tensors, base={info['base_root_sha256'][:16]}")
        else:
            p = P.Pack(args.pack)
            with ui.Steps(1) as go:
                p.verify(go)
                go.done()
            print(f"OK {len(p.tensors)} tensors, root={p.root[:16]}")
        if args.pubkey:
            from .sign import verify_signature
            key = open(args.pubkey).read() if os.path.exists(args.pubkey) else args.pubkey
            verify_signature(args.pack, key)
            print("OK signature")
    elif args.cmd == "check":
        from .quality import check
        with ui.Steps(1) as go:
            go.step("Running the model on the fingerprint's prompts")
            r = check(args.pack, args.delta, args.config, args.tokenizer)
            go.done()
        print(f"fingerprint top1={r['top1']:.3f} overlap={r['overlap']:.3f} "
              f"{'OK' if r['ok'] else 'MISMATCH'}")
        if not r["ok"]:
            return 2
    elif args.cmd == "export-lora":
        from .export import export_lora
        info = export_lora(args.delta, args.out_dir, args.base_model, args.allow_partial)
        print(f"wrote {args.out_dir}: {info['modules']} modules, max rank {info['max_rank']}"
              + (f", skipped {len(info['skipped'])}" if info["skipped"] else ""))
    elif args.cmd == "keygen":
        from .sign import keygen
        print(f"public key: {keygen(args.private, args.public)}")
    elif args.cmd == "sign":
        from .sign import sign_pack
        print(f"signed by {sign_pack(args.pack, args.private)}")
    elif args.cmd == "export":
        with ui.Steps(2) as go:
            P.export(P.Pack(args.pack), args.out, progress=go)
            go.done()
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
