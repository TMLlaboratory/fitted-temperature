"""Linear-code constructors for O(log M) ECOC experiments.

All public constructors return a *codeword pool*: a binary {0,1} ndarray of shape
(num_codewords, n_bits).  Use :func:`make_code` to turn a pool into an M x N
ECOC code matrix (rows = classes, columns = binary classifiers) that plugs
directly into ``ecoc_lib``'s ``decode_ecoc`` / ``y2Code`` (which expect {0,1}).

Background / theoretical limits:
  * Plotkin / Bonisoli: M equidistant binary codewords need length ~M.
  * Singleton: fixing N = O(log M) caps d_min at N - k + 1 = O(log M).
So we map a Pareto frontier between code length N and minimum distance d_min.

Requires the ``galois`` package (GF(q) arithmetic, BCH, Reed-Solomon).
"""
from __future__ import annotations

import itertools

import numpy as np
import galois

GF2 = galois.GF(2)

# Cap on how many codewords we materialise from a generator matrix.  Selection
# only needs >= M, so an exhaustive pool beyond this is wasteful; we sample.
_POOL_CAP = 20000


# ----------------------------------------------------------------------------
# message enumeration helpers
# ----------------------------------------------------------------------------
def _enum_messages(q: int, k: int, cap: int, seed: int = 0) -> np.ndarray:
    """All (or a capped random sample of) messages in GF(q)^k as int rows."""
    total = q ** k
    if total <= cap:
        return np.array(list(itertools.product(range(q), repeat=k)), dtype=np.int64)
    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    out = []
    while len(out) < cap:
        m = tuple(int(v) for v in rng.integers(0, q, size=k))
        if m not in seen:
            seen.add(m)
            out.append(m)
    return np.array(out, dtype=np.int64)


def _codewords_from_gf2_generator(G: np.ndarray, seed: int = 0) -> np.ndarray:
    """All binary codewords m @ G for a k x n GF(2) generator matrix."""
    G = GF2(np.asarray(G, dtype=np.int64) % 2)
    k = G.shape[0]
    msgs = _enum_messages(2, k, _POOL_CAP, seed)
    cw = GF2(msgs) @ G
    return np.array(cw, dtype=np.int8)


# ----------------------------------------------------------------------------
# code-family constructors  ->  binary {0,1} pool of shape (num, n_bits)
# ----------------------------------------------------------------------------
def simplex_code(m: int) -> np.ndarray:
    """Binary simplex code [2^m - 1, m, 2^(m-1)]: equidistant, 2^m codewords.

    Generator columns are all nonzero vectors of GF(2)^m.
    """
    cols = np.array(
        [list(np.binary_repr(j, width=m)) for j in range(1, 2 ** m)],
        dtype=np.int8,
    ).T  # shape (m, 2^m - 1)
    return _codewords_from_gf2_generator(cols)


def reed_muller_1(m: int) -> np.ndarray:
    """First-order Reed-Muller RM(1, m): [2^m, m+1, 2^(m-1)], 2^(m+1) codewords.

    Equivalent to the augmented Hadamard code.  Rows: all-ones plus the m
    coordinate functions over the boolean cube.
    """
    n = 2 ** m
    pts = np.array(
        [list(np.binary_repr(j, width=m)) for j in range(n)], dtype=np.int8
    ).T  # (m, 2^m): coordinate functions
    G = np.vstack([np.ones((1, n), dtype=np.int8), pts])  # (m+1, 2^m)
    return _codewords_from_gf2_generator(G)


def bch_code(n: int, k: int) -> np.ndarray:
    """Binary BCH code [n, k] via galois (n = 2^m - 1). 2^k codewords."""
    code = galois.BCH(n, k)
    return _codewords_from_gf2_generator(np.array(code.G, dtype=np.int64))


def hamming_code(m: int) -> np.ndarray:
    """Hamming code [2^m - 1, 2^m - 1 - m, 3] (d_min = 3), via BCH."""
    n = 2 ** m - 1
    k = n - m
    return bch_code(n, k)


def reed_solomon_binary(n: int, k: int, m: int) -> np.ndarray:
    """Reed-Solomon [n, k] over GF(2^m), each symbol expanded to m bits.

    MDS: symbol-distance d = n - k + 1; binary length = n * m.  q^k codewords.
    """
    q = 2 ** m
    rs = galois.ReedSolomon(n, k, field=galois.GF(q))
    msgs = _enum_messages(q, k, _POOL_CAP)
    cw = rs.field(msgs) @ rs.G               # (num, n) over GF(2^m)
    bits = np.array(rs.field(cw).vector(), dtype=np.int8)  # (num, n, m)
    return bits.reshape(bits.shape[0], n * m)


def _gf2_rank(G: np.ndarray) -> int:
    """Rank of a 0/1 matrix over GF(2) via Gaussian elimination."""
    A = (np.asarray(G, dtype=np.int8) & 1).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if len(piv) == 0:
            continue
        p = r + piv[0]
        A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool).copy()
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def random_linear(N: int, k: int, seed: int = 0) -> np.ndarray:
    """Random binary linear code with a full-rank k x N GF(2) generator.

    Resamples until rank == k so the pool has the full 2^k distinct codewords
    (a random square/near-square GF(2) matrix is often singular).
    """
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        G = rng.integers(0, 2, size=(k, N), dtype=np.int8)
        if _gf2_rank(G) == k:
            return _codewords_from_gf2_generator(G, seed=seed)
    raise RuntimeError(f"could not draw full-rank {k}x{N} GF(2) generator")


# ----------------------------------------------------------------------------
# selection + distance utilities
# ----------------------------------------------------------------------------
def _pairwise_hamming(code: np.ndarray) -> np.ndarray:
    code = np.asarray(code, dtype=np.int8)
    return (code[:, None, :] != code[None, :, :]).sum(axis=2)


def min_hamming_distance(code: np.ndarray) -> int:
    """Minimum pairwise Hamming distance over distinct rows."""
    D = _pairwise_hamming(code)
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    return int(D[iu].min()) if len(iu[0]) else 0


def distance_distribution(code: np.ndarray) -> dict[int, int]:
    """Counts of each pairwise distance value (upper triangle)."""
    D = _pairwise_hamming(code)
    iu = np.triu_indices(D.shape[0], k=1)
    vals, cnts = np.unique(D[iu], return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def is_equidistant(code: np.ndarray) -> bool:
    return len(distance_distribution(code)) == 1


def column_balance(code: np.ndarray) -> np.ndarray:
    """Positive-class fraction of each column (0.5 = perfectly balanced)."""
    return np.asarray(code, dtype=np.float64).mean(axis=0)


def strip_constant_columns(code: np.ndarray) -> np.ndarray:
    """Drop columns that are all-0 or all-1 (untrainable binary classifiers)."""
    code = np.asarray(code, dtype=np.int8)
    keep = ~(np.all(code == code[0], axis=0))
    return code[:, keep]


def _dedup_rows(pool: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(pool, dtype=np.int8), axis=0)


def select_M_codewords(
    pool: np.ndarray, M: int, strategy: str = "greedy_maxmin", seed: int = 0
) -> np.ndarray:
    """Pick M distinct codewords from a pool (rows = codewords).

    ``greedy_maxmin``: greedily add the codeword maximizing the minimum Hamming
    distance to the already-selected set (improves column balance; for linear
    codes the subset d_min is >= the code's d_min regardless).
    ``first``: take the first M distinct rows.
    """
    pool = _dedup_rows(pool)
    if pool.shape[0] < M:
        raise ValueError(f"pool has {pool.shape[0]} codewords < M={M}")
    if strategy == "first":
        return pool[:M]
    if strategy != "greedy_maxmin":
        raise ValueError(f"unknown strategy {strategy!r}")

    rng = np.random.default_rng(seed)
    start = int(rng.integers(pool.shape[0]))
    chosen = [start]
    # running min-distance of every pool row to the chosen set
    mind = (pool != pool[start]).sum(axis=1).astype(np.int64)
    mind[start] = -1
    for _ in range(M - 1):
        nxt = int(np.argmax(mind))
        chosen.append(nxt)
        d = (pool != pool[nxt]).sum(axis=1)
        mind = np.minimum(mind, d)
        mind[nxt] = -1
    return pool[chosen]


def make_code(
    pool: np.ndarray, M: int, strategy: str = "greedy_maxmin", seed: int = 0
) -> np.ndarray:
    """Pool -> ready-to-use M x N ECOC code: select M, strip constant columns.

    Returns a {0,1} int8 matrix (rows = classes). Raises if rows are not unique
    after stripping (would make classes indistinguishable).
    """
    sel = select_M_codewords(pool, M, strategy=strategy, seed=seed)
    code = strip_constant_columns(sel)
    if np.unique(code, axis=0).shape[0] != M:
        raise ValueError("selected codewords are not unique after stripping")
    return code.astype(np.int8)


def summarize(code: np.ndarray) -> dict:
    """Theoretical summary of an M x N ECOC code matrix."""
    code = np.asarray(code, dtype=np.int8)
    bal = column_balance(code)
    return {
        "M": int(code.shape[0]),
        "N": int(code.shape[1]),
        "d_min": min_hamming_distance(code),
        "equidistant": is_equidistant(code),
        "col_balance_median": float(np.median(bal)),
        "col_balance_min": float(bal.min()),
        "col_balance_max": float(bal.max()),
    }
