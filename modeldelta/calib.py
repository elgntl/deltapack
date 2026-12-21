"""Activation-aware (calibrated) encoders. NumPy only; H = XᵀX/N per layer input.

All of these change what the encoder *chooses*; the decoder and format are
untouched (SPEC §5): codes are still q4g codes, sign1 is still signs + scales +
outliers, lowrank is still U·V.

The objective everywhere is the layer's output error ‖(W − Ŵ)X‖², i.e.
tr((W − Ŵ) H (W − Ŵ)ᵀ), instead of the weight error ‖W − Ŵ‖².
"""
from __future__ import annotations

import numpy as np

from . import quant as Q

DAMP = 0.01


def damp(H: np.ndarray, frac: float = DAMP) -> np.ndarray:
    H = H.astype(np.float64).copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    H[np.diag_indices_from(H)] += frac * float(np.mean(np.diag(H)))
    return H


# --------------------------------------------------------------------- GPTQ

def gptq_codes(w: np.ndarray, scales: np.ndarray, H: np.ndarray, group: int,
               block: int = 128) -> np.ndarray:
    """Round w [m, n] to int4 codes on a *fixed* per-group scale grid
    (scales [m, n/group]), with GPTQ error feedback. Returns int8 codes."""
    m, n = w.shape
    W = w.astype(np.float32).copy()
    S = np.repeat(scales.astype(np.float32), group, axis=1)          # [m, n]
    Hd = damp(H)
    Hinv = np.linalg.inv(Hd)
    U = np.linalg.cholesky(Hinv).T.astype(np.float32)               # upper
    q = np.zeros((m, n), np.int8)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for j in range(i2 - i1):
            col = W1[:, j]
            s = S[:, i1 + j]
            qc = np.clip(np.rint(col / s), Q.QMIN, Q.QMAX)
            q[:, i1 + j] = qc
            err = (col - qc * s) / U1[j, j]
            W1[:, j:] -= np.outer(err, U1[j, j:])
            E1[:, j] = err
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return q


def output_error(w, w_hat, H) -> float:
    d = (w - w_hat).astype(np.float64)
    return float(np.einsum("ij,jk,ik->", d, H.astype(np.float64), d))


# -------------------------------------------------------------------- sign1

def sign1_calibrated(d: np.ndarray, H: np.ndarray, outliers: float):
    """Outliers chosen by output importance |Δ|·sqrt(diag H); per-row scale
    α = argmin ‖(r − α s) X‖² = (r H sᵀ)/(s H sᵀ), r = Δ without outliers."""
    m, n = d.shape
    flat = d.reshape(-1)
    k = int(round(outliers * flat.size))
    if k:
        imp = (np.abs(d) * np.sqrt(np.maximum(np.diag(H), 0))[None, :]).reshape(-1)
        oidx = np.sort(np.argpartition(imp, flat.size - k)[flat.size - k:]).astype(np.int64)
    else:
        oidx = np.zeros(0, np.int64)
    mask = np.ones(flat.size, bool)
    mask[oidx] = False
    mask = mask.reshape(m, n)
    r = np.where(mask, d, 0).astype(np.float32)
    s = np.where(mask, np.where(d >= 0, 1.0, -1.0), 0).astype(np.float32)
    Hf = H.astype(np.float32)
    sH = s @ Hf
    num = np.einsum("ij,ij->i", sH, r)
    den = np.einsum("ij,ij->i", sH, s)
    alpha = np.where(den > 0, num / np.maximum(den, 1e-30), 0)
    return oidx, alpha.astype(np.float16)


# ------------------------------------------------------------------ lowrank

def whitened_svd(d: np.ndarray, H: np.ndarray, k: int, seed: int = 0):
    """Top-k factors minimizing ‖(Δ − U V) X‖: SVD of Δ·L with H = L Lᵀ,
    then V = Σ-part · L⁻¹. Returns (U_r√σ-ready pieces) as (u, s, vt_white, Linv)."""
    from .methods import top_singular
    L = np.linalg.cholesky(damp(H)).astype(np.float32)
    u, s, vt = top_singular((d @ L).astype(np.float32), k)
    return u, s, vt, L


def unwhiten(vt_rows: np.ndarray, L: np.ndarray) -> np.ndarray:
    """rows of V in whitened space → original space: V = Vw · L⁻¹."""
    return np.linalg.solve(L.T.astype(np.float64), vt_rows.T.astype(np.float64)).T.astype(np.float32)
