"""mdelta: measure | pick-base | pack-base | pack | apply | verify | export"""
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


def _opt(a):
    return M.Options(energy=a.energy, max_rank=a.max_rank, outliers=a.outliers)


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
    m.add_argument("--methods", default="",
                   help="also compare these methods, comma-separated: lowrank,sign1,auto")
    _method_opts(m)

    pk = sub.add_parser("pick-base", help="choose the base that minimizes the whole collection")
    pk.add_argument("models", nargs="+")
    pk.add_argument("--sample", type=float, default=0.25, help="fraction of rows sampled")
    pk.add_argument("--json")
    _method_opts(pk)

    b = sub.add_parser("pack-base", help="model -> base.mbp (q4g)")
    b.add_argument("model"); b.add_argument("out")
    b.add_argument("--group", type=int, default=64)
    b.add_argument("--source", default="")

    d = sub.add_parser("pack", help="base.mbp + fine-tune -> delta.mdp")
    d.add_argument("base_pack"); d.add_argument("finetune"); d.add_argument("out")
    d.add_argument("--id", default="")
    d.add_argument("--method", choices=M.METHODS, default="grid4",
                   help="grid4: patch mode, plain 4-bit result; lowrank / sign1: unmerged "
                        "adapter-style deltas; auto: lowrank where it fits, else sign1")
    d.add_argument("--base-weights", help="original base model (needed for lowrank/sign1/auto)")
    d.add_argument("-v", "--verbose", action="store_true")
    _method_opts(d)

    a = sub.add_parser("apply", help="base.mbp + delta.mdp -> finetune.mbp (verified)")
    a.add_argument("base_pack"); a.add_argument("delta"); a.add_argument("out")

    v = sub.add_parser("verify", help="check every hash of a .mbp")
    v.add_argument("pack")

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
        elif args.cmd == "pack-base":
            meta = P.pack_base(args.model, args.out, args.group, args.source)
            print(f"wrote {args.out} ({_size(args.out):,} B) root={meta['root_sha256'][:16]}")
        elif args.cmd == "pack":
            meta = P.pack_delta(args.base_pack, args.finetune, args.out, args.id,
                                method=args.method, base_weights=args.base_weights,
                                opt=_opt(args), log=print if args.verbose else None)
            print(f"kinds: {meta['kinds']}")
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
