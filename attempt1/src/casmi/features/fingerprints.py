"""
Morgan fingerprints for Tier 2 analog transfer.

Fingerprints are stored packed (one byte per 8 bits) so the full catalog fits in
memory: ``n_bits=2048`` costs 256 bytes per structure. Unpacking is done only for
the handful of candidates in a query's mass gate.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

DEFAULT_RADIUS = 2
DEFAULT_N_BITS = 2048


def n_bytes(n_bits: int = DEFAULT_N_BITS) -> int:
    """Bytes needed to pack ``n_bits`` bits."""
    if n_bits <= 0 or n_bits % 8 != 0:
        raise ValueError(f"n_bits must be a positive multiple of 8, got {n_bits}")
    return n_bits // 8


def make_generator(radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS):
    """Create a Morgan fingerprint generator with a fixed size."""
    n_bytes(n_bits)  # validate
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def smiles_to_packed(
    smiles: str,
    radius: int = DEFAULT_RADIUS,
    n_bits: int = DEFAULT_N_BITS,
    generator=None,
) -> Optional[np.ndarray]:
    """Return the packed Morgan fingerprint for ``smiles``, or ``None``."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = generator or make_generator(radius, n_bits)
    bits = DataStructs.BitVectToBinaryText(gen.GetFingerprint(mol))
    packed = np.frombuffer(bits, dtype=np.uint8)
    if len(packed) != n_bytes(n_bits):
        raise ValueError(
            f"unexpected fingerprint size {len(packed)} bytes for {n_bits} bits"
        )
    return packed.copy()


def unpack_bits(packed: np.ndarray) -> np.ndarray:
    """Unpack ``uint8``-packed fingerprints to a ``uint8`` 0/1 matrix."""
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)


def build_fingerprint_matrix(
    smiles: Sequence[str],
    radius: int = DEFAULT_RADIUS,
    n_bits: int = DEFAULT_N_BITS,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a packed fingerprint matrix with an invalid-SMILES mask.

    Returns ``(packed, mask)`` where ``packed`` is ``uint8[N, n_bits // 8]`` and
    ``mask`` is ``bool[N]`` (``True`` where a fingerprint was computed). Rows are
    aligned position-for-position with ``smiles``.
    """
    size = len(smiles)
    n_b = n_bytes(n_bits)
    packed = np.zeros((size, n_b), dtype=np.uint8)
    mask = np.zeros(size, dtype=bool)
    gen = make_generator(radius, n_bits)

    iterator: Iterable = enumerate(smiles)
    if show_progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, total=size, desc="fingerprints", unit="mol")

    for pos, smi in iterator:
        fp = smiles_to_packed(str(smi), radius, n_bits, generator=gen)
        if fp is None:
            continue
        packed[pos] = fp
        mask[pos] = True
    return packed, mask


def weighted_query_bits(
    packed: np.ndarray,
    weights: Sequence[float],
) -> Optional[np.ndarray]:
    """Softmax-free weighted average of packed fingerprints in bit space."""
    rows = np.asarray(packed, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(rows) == 0 or len(rows) != len(w):
        return None
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0:
        w = np.ones(len(rows), dtype=np.float64)
        total = float(len(rows))
    bits = np.unpackbits(rows.astype(np.uint8), axis=-1).astype(np.float64)
    return (bits * (w / total)[:, None]).sum(axis=0)


def fuzzy_tanimoto(
    query_bits: np.ndarray,
    candidate_bits: np.ndarray,
) -> np.ndarray:
    """Fuzzy Tanimoto between one query vector and a 0/1 candidate matrix."""
    q = np.asarray(query_bits, dtype=np.float32).reshape(-1)
    c = np.asarray(candidate_bits, dtype=np.float32)
    if c.ndim == 1:
        c = c[None, :]
    if c.shape[1] != q.shape[0]:
        raise ValueError(
            f"bit width mismatch: query {q.shape[0]} vs candidates {c.shape[1]}"
        )
    mins = np.minimum(c, q[None, :]).sum(axis=1)
    maxs = np.maximum(c, q[None, :]).sum(axis=1)
    scores = np.zeros(len(c), dtype=np.float64)
    nonzero = maxs > 0
    scores[nonzero] = mins[nonzero] / maxs[nonzero]
    return scores


def softmax_weights(scores: Sequence[float], tau: float) -> np.ndarray:
    """Temperature-scaled softmax that is stable for arbitrary score ranges."""
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return s
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    shifted = s - float(np.max(s))
    exp = np.exp(shifted / tau)
    total = float(exp.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(len(s), 1.0 / len(s), dtype=np.float64)
    return exp / total
