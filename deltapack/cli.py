"""deltapack: measure | pick-base | calibrate | pack-base | pack | apply | verify | check |
export | keygen | sign"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import methods as M
from . import pack as P
from . import st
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deltapack")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="Phase 0 stats for a base/fine-tune pair")
    m.add_argument("base"); m.add_argument("finetune")
    m.add_argument("--group", type=int, default=64)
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
    b.add_argument("--group", type=int, default=64)
    b.add_argument("--source", default="")
    b.add_argument("--calib", help="statistics of the BASE model (deltapack calibrate) -> GPTQ codes")

    d = sub.add_parser("pack", help="base.mbp + fine-tune -> delta.mdp")
    d.add_argument("base_pack"); d.add_argument("finetune"); d.add_argument("out")
    d.add_argument("--id", default="")
    d.add_argument("--on", action="append", default=[], metavar="DELTA",
                   help="stack on base_pack + these deltas (in order, repeatable): the parent "
                        "is that chain, read lazily; --base-weights is then the parent's "
                        "original weights (e.g. the Instruct model)")
    d.add_argument("--method", choices=M.METHODS, default="grid4",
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

    args = ap.parse_args(argv)
    try:
        if args.cmd == "measure":
            meths = tuple(x for x in args.methods.split(",") if x)
            bad = set(meths) - set(M.METHODS)
            if bad:
                raise ValueError(f"unknown method(s) {sorted(bad)}")
            rep = measure(args.base, args.finetune, args.group, args.svd_rank,
                          methods=meths, opt=_opt(args), log=lambda *a: None)
            if args.json:
                with open(args.json, "w") as f:
                    json.dump(rep, f, indent=1)
            print(json.dumps(rep["summary"], indent=1))
        elif args.cmd == "pick-base":
            rep = pick_base(args.models, _opt(args), args.sample, log=lambda *a: None)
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
            model = tlm.load(args.model, args.model)
            toks = tlm.chat_tokens(args.tokenizer or args.model, args.text, seqs=args.seqs,
                                   length=args.len)
            hs = tlm.collect_hessians(model, toks)
            tlm.save_hessians(args.out, hs, {"model": args.model, "tokens": int(toks.numel()),
                                             "text": os.path.basename(args.text)})
            print(f"wrote {args.out}: {len(hs)} layers, {toks.numel()} tokens")
        elif args.cmd == "pack-base":
            meta = P.pack_base(args.model, args.out, args.group, args.source,
                               hess=_hess(args.calib), calib_path=args.calib)
            print(f"wrote {args.out} ({_size(args.out):,} B) root={meta['root_sha256'][:16]}")
        elif args.cmd == "pack":
            parent = P.open_chain(args.base_pack, *args.on) if args.on else args.base_pack
            meta = P.pack_delta(parent, args.finetune, args.out, args.id,
                                method=args.method, base_weights=args.base_weights,
                                opt=_opt(args), log=print if args.verbose else None,
                                hess=_hess(args.calib), calib_path=args.calib)
            print(f"kinds: {meta['kinds']}")
            if args.stamp or args.gate_kl is not None:
                from .quality import gate_and_stamp
                ev = gate_and_stamp(parent, args.out, args.finetune,
                                    args.tokenizer or args.finetune, args.text, args.gate_kl)
                print(f"quality: KL={ev['kl']:.4f} top1={ev['top1_agree']:.3f}"
                      + (f" (gate {args.gate_kl}: pass)" if args.gate_kl is not None else ""))
            r = _size(args.base_pack) / max(_size(args.out), 1)
            print(f"wrote {args.out} ({_size(args.out):,} B, {r:.1f}x smaller than base pack)")
        elif args.cmd == "apply":
            parent = P.open_chain(args.base_pack, *args.deltas[:-1])
            meta = P.apply_delta(parent, args.deltas[-1], args.out)
            print(f"wrote {args.out}, all tensor hashes verified, root={meta['root_sha256'][:16]}")
        elif args.cmd == "verify":
            fmt = st.SafeFile(args.pack).metadata.get("format")
            if fmt == P.MDP:
                info = P.verify_delta(args.pack)
                print(f"OK delta, {info['tensors']} tensors, base={info['base_root_sha256'][:16]}")
            else:
                p = P.Pack(args.pack)
                p.verify()
                print(f"OK {len(p.tensors)} tensors, root={p.root[:16]}")
            if args.pubkey:
                from .sign import verify_signature
                key = open(args.pubkey).read() if os.path.exists(args.pubkey) else args.pubkey
                verify_signature(args.pack, key)
                print("OK signature")
        elif args.cmd == "check":
            from .quality import check
            r = check(args.pack, args.delta, args.config, args.tokenizer)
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
            p = P.Pack(args.pack)
            out = {}
            for n, tm in p.tensors.items():
                out[n] = (p.tensor_f16(n) if tm["kind"].startswith("q4g")
                          else (tm["dtype"], tuple(tm["shape"]), p.raw(n)))
            st.write(args.out, out)
            print(f"wrote {args.out}")
    except (P.IntegrityError, st.FormatError, ValueError) as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
