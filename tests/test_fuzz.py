"""Mutation fuzzing: corrupted packs must fail with a clean error, never crash
with an unexpected exception, hang, or produce output."""
import os

import numpy as np
import pytest

from modeldelta import methods as M
from modeldelta import pack as P
from modeldelta import st

from conftest import finetune_of, make_base, save

CLEAN = (st.FormatError, P.IntegrityError, ValueError)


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
    for meth in ("grid4", "sign1", "lowrank"):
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


@pytest.mark.parametrize("which", ["grid4", "sign1", "lowrank", "base"])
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
