"""Mutation fuzzing: corrupted packs must fail with a clean error, never crash
with an unexpected exception, hang, or produce output."""
import os

import numpy as np
import pytest

from deltapack import methods as M
from deltapack import pack as P
from deltapack import st

from conftest import finetune_of, make_base, save

CLEAN = (st.FormatError, P.IntegrityError, ValueError)
KINDS = ("grid4", "sign1", "lowrank", "sparse", "lowrank+sparse", "replace_rows", "append_rows")


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    d = tmp_path_factory.mktemp("fuzz")
    rng = np.random.default_rng(0)
    base = make_base(rng)
    ft = finetune_of(base, rng, lr=0.1)
    b, f = save(d / "b.st", base), save(d / "f.st", ft)
    bp = str(d / "b.mbp")
    P.pack_base(b, bp)
    out = {"dir": d, "base": bp}
    for meth in KINDS:
        dp = str(d / f"{meth}.mdp")
        P.pack_delta(bp, f, dp, method=meth, base_weights=b, opt=M.Options(outliers=0.02))
        out[meth] = dp
    return out


def _mutate(data: bytes, rng) -> bytes:
    b = bytearray(data)
    kind = rng.integers(4)
    if kind == 0:  # flip bytes anywhere
        for _ in range(rng.integers(1, 8)):
            b[rng.integers(len(b))] ^= 1 << int(rng.integers(8))
    elif kind == 1:  # truncate
        b = b[: rng.integers(len(b))]
    elif kind == 2:  # corrupt the header region specifically
        hl = int.from_bytes(b[:8], "little")
        for _ in range(rng.integers(1, 4)):
            b[8 + rng.integers(max(hl, 1))] = int(rng.integers(256))
    else:  # bogus header length
        b[:8] = int(rng.integers(0, 2**63)).to_bytes(8, "little")
    return bytes(b)


@pytest.mark.parametrize("which", [*KINDS, "base"])
def test_mutated_packs_fail_cleanly(packs, which, tmp_path):
    rng = np.random.default_rng(hash(which) % 2**32)
    src = open(packs[which], "rb").read()
    bad = str(tmp_path / "bad")
    out = str(tmp_path / "out.mbp")
    for i in range(int(os.environ.get("FUZZ_ITERS", "60"))):
        open(bad, "wb").write(_mutate(src, rng))
        try:
            if which == "base":
                P.Pack(bad).verify()
                P.apply_delta(bad, packs["grid4"], out)
            else:
                P.apply_delta(packs["base"], bad, out)
        except CLEAN:
            assert not os.path.exists(out)
            continue
        # a mutation that survived must have produced a fully verified pack
        P.Pack(out).verify()
        os.remove(out)


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """An applied pack with two unmerged layers per tensor, and a chained delta."""
    d = tmp_path_factory.mktemp("fuzzstack")
    rng = np.random.default_rng(1)
    B = make_base(rng)
    I = finetune_of(B, rng, lr=0.2, vocab_grow=0)
    A = finetune_of(I, rng, lr=0.05, rank=1, vocab_grow=0)
    b, i, a = save(d / "b.st", B), save(d / "i.st", I), save(d / "a.st", A)
    bp = str(d / "b.mbp")
    P.pack_base(b, bp)
    P.pack_delta(bp, i, str(d / "d1.mdp"), method="lowrank", base_weights=b)
    P.pack_delta(P.open_chain(bp, str(d / "d1.mdp")), a, str(d / "d2.mdp"), method="sign1",
                 base_weights=i)
    P.apply_delta(P.open_chain(bp, str(d / "d1.mdp")), str(d / "d2.mdp"), str(d / "A.mbp"))
    return {"base": bp, "d1": str(d / "d1.mdp"), "d2": str(d / "d2.mdp"), "stacked": str(d / "A.mbp")}


@pytest.mark.parametrize("which", ["stacked", "d2"])
def test_mutated_chains_fail_cleanly(stack, which, tmp_path):
    rng = np.random.default_rng(7 if which == "stacked" else 8)
    src = open(stack[which], "rb").read()
    out = str(tmp_path / "out.mbp")
    for i in range(int(os.environ.get("FUZZ_ITERS", "60"))):
        bad = str(tmp_path / f"bad{i}")    # a new file: Windows can't rewrite one still mapped
        with open(bad, "wb") as f:
            f.write(_mutate(src, rng))
        try:
            if which == "stacked":
                p = P.Pack(bad)
                p.verify()
                P.write_view(p, out)
            else:
                P.apply_delta(P.open_chain(stack["base"], stack["d1"]), bad, out)
        except CLEAN:
            assert not os.path.exists(out)
            continue
        P.Pack(out).verify()
        os.remove(out)
