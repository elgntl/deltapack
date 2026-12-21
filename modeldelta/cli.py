"""mdelta: measure | pack-base | pack | apply | verify | export"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import pack as P
from . import st
from .measure import measure


def _size(p):
    return os.path.getsize(p)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mdelta")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="Phase 0 stats for a base/fine-tune pair")
    m.add_argument("base"); m.add_argument("finetune")
    m.add_argument("--group", type=int, default=64)
    m.add_argument("--svd-rank", type=int, default=0)
    m.add_argument("--json", help="write full per-tensor report here")

    b = sub.add_parser("pack-base", help="model -> base.mbp (q4g)")
    b.add_argument("model"); b.add_argument("out")
    b.add_argument("--group", type=int, default=64)
    b.add_argument("--source", default="")

    d = sub.add_parser("pack", help="base.mbp + fine-tune -> delta.mdp")
    d.add_argument("base_pack"); d.add_argument("finetune"); d.add_argument("out")
    d.add_argument("--id", default="")

    a = sub.add_parser("apply", help="base.mbp + delta.mdp -> finetune.mbp (verified)")
    a.add_argument("base_pack"); a.add_argument("delta"); a.add_argument("out")

    v = sub.add_parser("verify", help="check every hash of a .mbp")
    v.add_argument("pack")

    e = sub.add_parser("export", help=".mbp -> dequantized fp16 safetensors")
    e.add_argument("pack"); e.add_argument("out")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "measure":
            rep = measure(args.base, args.finetune, args.group, args.svd_rank)
            if args.json:
                with open(args.json, "w") as f:
                    json.dump(rep, f, indent=1)
            print(json.dumps(rep["summary"], indent=1))
        elif args.cmd == "pack-base":
            meta = P.pack_base(args.model, args.out, args.group, args.source)
            print(f"wrote {args.out} ({_size(args.out):,} B) root={meta['root_sha256'][:16]}")
        elif args.cmd == "pack":
            meta = P.pack_delta(args.base_pack, args.finetune, args.out, args.id)
            r = _size(args.base_pack) / max(_size(args.out), 1)
            print(f"wrote {args.out} ({_size(args.out):,} B, {r:.1f}x smaller than base pack)")
        elif args.cmd == "apply":
            meta = P.apply_delta(args.base_pack, args.delta, args.out)
            print(f"wrote {args.out}, all tensor hashes verified, root={meta['root_sha256'][:16]}")
        elif args.cmd == "verify":
            p = P.Pack(args.pack)
            p.verify()
            print(f"OK {len(p.tensors)} tensors, root={p.root[:16]}")
        elif args.cmd == "export":
            p = P.Pack(args.pack)
            out = {}
            for n, tm in p.tensors.items():
                out[n] = (p.tensor_f16(n) if tm["kind"] == "q4g"
                          else (tm["dtype"], tuple(tm["shape"]), p.raw(n)))
            st.write(args.out, out)
            print(f"wrote {args.out}")
    except (P.IntegrityError, st.FormatError, ValueError) as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
