"""ed25519 signatures over a pack's manifest (SPEC §7).

The signed message is the pack's metadata as canonical JSON, without the
signature fields. The metadata holds every tensor's payload and output hash
and the root hash, so the signature covers all tensor bytes transitively.
A valid signature proves who published the pack, not that the model is safe.
"""
from __future__ import annotations

import json

from . import st

SIG_FIELDS = ("signature", "signer_pubkey")


def _message(metadata: dict) -> bytes:
    body = {k: v for k, v in metadata.items() if k not in SIG_FIELDS}
    return b"model-delta-manifest-v1\0" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def keygen(priv_path: str, pub_path: str) -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k = Ed25519PrivateKey.generate()
    with open(priv_path, "wb") as f:
        f.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption()))
    pub = k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    with open(pub_path, "w") as f:
        f.write(pub + "\n")
    return pub


def sign_pack(path: str, priv_path: str) -> str:
    from cryptography.hazmat.primitives import serialization
    with open(priv_path, "rb") as f:
        key = serialization.load_pem_private_key(f.read(), password=None)
    meta = st.SafeFile(path).metadata
    sig = key.sign(_message(meta)).hex()
    pub = key.public_key().public_bytes(serialization.Encoding.Raw,
                                        serialization.PublicFormat.Raw).hex()
    st.rewrite_metadata(path, {"signature": sig, "signer_pubkey": pub})
    return pub


def verify_signature(path: str, trusted_pub: str | None = None) -> str:
    """Raise if unsigned, tampered, or signed by a key other than trusted_pub."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    meta = st.SafeFile(path).metadata
    if "signature" not in meta:
        raise ValueError("pack is not signed")
    pub = meta["signer_pubkey"]
    if trusted_pub and pub.lower() != trusted_pub.strip().lower():
        raise ValueError("signed by an untrusted key")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub)).verify(
            bytes.fromhex(meta["signature"]), _message(meta))
    except (InvalidSignature, ValueError):
        raise ValueError("bad signature") from None
    return pub
