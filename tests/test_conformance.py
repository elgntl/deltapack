"""Golden vectors: any decoder implementation must reproduce these digests
byte for byte (SPEC §3). Changing them is a format break."""
import numpy as np

from modeldelta import quant as Q

BASE = "cfd7cedb43eea6d4956f1970a5afd5017057e053903a7df4b9583dcd324ccc35"
APPLIED = "a475a8b301f5ee7ad9473187fd5929ddd48449f7a586f058df1f83424b551255"


def test_golden_vectors():
    rng = np.random.default_rng(12345)
    b = rng.standard_normal((16, 128)).astype(np.float32)
    f = b + 0.1 * rng.standard_normal(b.shape).astype(np.float32)
    f[3, :64] *= 4  # forces one escape group
    qB, sB = Q.quantize(b, 64)
    assert Q.digest_q4g(b.shape, qB, sB, 64) == BASE
    q, s = Q.grid_apply(qB, sB, Q.grid_encode(qB, sB, f, 64), 64)
    assert Q.digest_q4g(b.shape, q, s, 64) == APPLIED
