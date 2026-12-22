"""Golden vectors (SPEC §3). A decoder must reproduce these digests byte for byte
from the encoded payload; the reference encoder must produce them. Changing them
is a format break.

v1.0: scale rule amax7, group 64. v1.6: scale rule search, group 32 (the defaults
since 0.3). Decoding is the same for both. Which groups escape is the encoder's
choice (the decoder reads the list): these vectors pin the encoder of their version;
v1.7's own-scale escapes (SPEC §3.2) have a vector of their own."""
import numpy as np
import pytest

from deltapack import quant as Q

GOLDEN = {
    ("amax7", 64): ("cfd7cedb43eea6d4956f1970a5afd5017057e053903a7df4b9583dcd324ccc35",
                    "a475a8b301f5ee7ad9473187fd5929ddd48449f7a586f058df1f83424b551255"),
    ("search", 32): ("06ae6c7681bd8327f173b5cc836310697b702146353f1e76d00119c97350243b",
                     "a1ce76bdd7e71997b3effea0f080cd8c18a6054868fd1a1195b3cfca203a35d3"),
}


@pytest.mark.parametrize("rule,group", sorted(GOLDEN))
def test_golden_vectors(monkeypatch, rule, group):
    monkeypatch.setattr(Q, "SCALE_RULE", rule)
    monkeypatch.setattr(Q, "OWN_ESCAPE", 0.0)        # the v1.0 / v1.6 encoder
    base, applied = GOLDEN[(rule, group)]
    rng = np.random.default_rng(12345)
    b = rng.standard_normal((16, 128)).astype(np.float32)
    f = b + 0.1 * rng.standard_normal(b.shape).astype(np.float32)
    f[3, :64] *= 4  # forces escape groups
    qB, sB = Q.quantize(b, group)
    assert Q.digest_q4g(b.shape, qB, sB, group) == base
    q, s = Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, f, group), group)
    assert Q.digest_q4g(b.shape, q, s, group) == applied


def test_golden_vector_own_scale_escapes():
    """v1.7 reference encoder: also escapes a group when its own search scale has
    clearly less error than the base grid (OWN_ESCAPE)."""
    assert Q.OWN_ESCAPE == 0.8
    rng = np.random.default_rng(12345)
    b = rng.standard_normal((16, 128)).astype(np.float32)
    f = b + 0.1 * rng.standard_normal(b.shape).astype(np.float32)
    f[3, :64] *= 4
    qB, sB = Q.quantize(b, 32)
    q, s = Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, f, 32), 32)
    assert Q.digest_q4g(b.shape, q, s, 32) == \
        "3905efa47c91187d277a0751eda3befde1eb5ca66d10ad6e82e16f477099a723"


GOLDEN_Q8 = ("ea8ca780e3429d6f46429e32ff0aabc30e45ec03e6c7e096b75d304332eafb68",   # v1.7: q8g
             "836a91029c8627c233538d37e3755df54c047e434ea9491723f26e7145ecd4dd")   # grid8


def test_golden_vectors_q8():
    rng = np.random.default_rng(12345)
    b = rng.standard_normal((16, 128)).astype(np.float32)
    f = b + 0.01 * rng.standard_normal(b.shape).astype(np.float32)
    f[3, :64] *= 4  # forces escape groups
    qB, sB = Q.quantize8(b)
    assert Q.digest_q8g(b.shape, qB, sB) == GOLDEN_Q8[0]
    q, s = Q.grid8_apply(qB, sB, Q.grid8_encode(qB, sB, f))
    assert Q.digest_q8g(b.shape, q, s) == GOLDEN_Q8[1]
