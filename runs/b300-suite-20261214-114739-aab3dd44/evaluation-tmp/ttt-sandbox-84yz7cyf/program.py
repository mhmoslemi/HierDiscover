# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ---------- Sylvester Hadamard utilities ----------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit`."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# ---------- Seed constructions ----------
def legendre_matrix(p):
    """Paley (Legendre) matrix for a prime p ≡ 1 (mod 4). Diagonal entries are –1."""
    qr = {(i * i) % p for i in range(1, p)}
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

def sub_hadamard(m):
    """Random m×m sub‑matrix taken from a pre‑computed 64×64 Sylvester Hadamard."""
    src = _FULL_HADAMARD_64
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def qr_sign_matrix(n):
    """Generate a ±1 matrix by taking the sign of a random orthogonal matrix."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    return np.where(Q >= 0, 1, -1).astype(np.int8)

# ---------- Greedy hill‑climbing ----------
def greedy_hill_climb(mat, recompute_interval=25, tol=1e-12, max_iters=None):
    """
    Perform greedy hill‑climbing by repeatedly flipping the entry that most
    increases |det|. Sherman‑Morrison updates keep the inverse and determinant
    up‑to‑date in O(n²) per flip.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)
    cur_det = np.linalg.det(A)
    flips = 0
    while True:
        factor = 1.0 - 2.0 * mat.astype(np.float64) * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break
        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]
        mat[i, j] = -aij
        cur_det *= f
        delta = -2.0 * aij
        denom = f
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(np.float64))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])
        flips += 1
        if max_iters is not None and flips >= max_iters:
            break
        if flips % recompute_interval == 0:
            A = mat.astype(np.float64)
            invA = np.linalg.inv(A)
            cur_det = np.linalg.det(A)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    except Exception:
        final_det = 0.0
    return mat, final_det

# ---------- Simulated annealing ----------
def simulated_annealing(mat, steps=3000, T_start=0.8, T_end=0.02, recompute_interval=300):
    """
    Perform a short simulated‑annealing walk on the ±1 matrix.
    Uses rank‑1 Sherman‑Morrison updates to keep the inverse cheap.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)
    cur_det = np.linalg.det(A)

    if steps <= 1:
        schedule = lambda s: T_end
    else:
        schedule = lambda s: T_start - (T_start - T_end) * (s / steps)

    for s in range(steps):
        T = schedule(s)
        i = random.randrange(n)
        j = random.randrange(n)
        aij = mat[i, j]
        f = 1.0 - 2.0 * aij * invA[j, i]          # flip factor (sign may change)
        delta_log = np.log(abs(f))
        if delta_log > 0 or random.random() < np.exp(delta_log / T):
            # accept flip
            mat[i, j] = -aij
            cur_det *= f
            delta = -2.0 * aij
            denom = f
            if abs(denom) < 1e-14:
                invA = np.linalg.inv(mat.astype(np.float64))
            else:
                invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])
        if (s + 1) % recompute_interval == 0:
            A = mat.astype(np.float64)
            invA = np.linalg.inv(A)
            cur_det = np.linalg.det(A)

    # final safety recompute (avoids drift)
    try:
        cur_det = np.linalg.det(mat.astype(np.float64))
    except Exception:
        pass
    return mat

# ---------- Escape routine ----------
def escape_and_optimize(mat, attempts=7, flips_per_attempt=7):
    """
    Perform several random perturbations followed by a greedy hill‑climb,
    keeping the best outcome.
    """
    best = mat.copy()
    best_val = abs(float(np.linalg.det(best.astype(np.float64))))
    n = mat.shape[0]
    for _ in range(attempts):
        cand = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            cand[i, j] = -cand[i, j]
        cand, val = greedy_hill_climb(cand)
        if val > best_val:
            best_val = val
            best = cand.copy()
    return best, best_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    Aggressive hill‑climbing, simulated annealing, and a time‑limited
    multi‑restart stochastic search are combined.
    """
    start_time = time.time()
    time_budget = 485.0   # stay safely below the 500 s per‑run limit.

    # ---- Initial deterministic seeds (each locally optimised) ----
    best_mat, best_val = greedy_hill_climb(legendre_matrix(n))
    sub_mat, sub_val = greedy_hill_climb(sub_hadamard(n))
    if sub_val > best_val:
        best_mat, best_val = sub_mat, sub_val

    circ_v = np.random.choice([-1, 1], size=n).astype(np.int8)
    circ_mat, circ_val = greedy_hill_climb(circulant_matrix(circ_v))
    if circ_val > best_val:
        best_mat, best_val = circ_mat, circ_val

    qr_mat, qr_val = greedy_hill_climb(qr_sign_matrix(n))
    if qr_val > best_val:
        best_mat, best_val = qr_mat, qr_val

    # ---- Probabilistic multi‑restart search ----
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < 0.25:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.45:
            cand = sub_hadamard(n)
        elif r < 0.55:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < 0.70:
            cand = qr_sign_matrix(n)
        else:
            # perturb the current best
            cand = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.09)
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]

        # Occasionally run a short simulated‑annealing walk before hill‑climbing
        if random.random() < 0.5:
            cand = simulated_annealing(cand, steps=4000, T_start=1.0, T_end=0.01, recompute_interval=400)

        # Greedy optimisation to a local optimum
        cand, cand_val = greedy_hill_climb(cand, recompute_interval=30)

        # Small escape+optimise routine to diversify
        if random.random() < 0.15:
            cand, cand_val = escape_and_optimize(cand, attempts=5, flips_per_attempt=6)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

    return best_mat.astype(np.int8)
# EVOLVE-BLOCK-END


# Fixed API for evaluator
def run_code():
    """
    Run the Hadamard matrix constructor for n=29.
    
    Returns:
        Tuple of (matrix,) where matrix is an (29, 29) array with entries ±1
    """
    matrix = construct_hadamard_matrix(n=29)
    return (matrix,)


if __name__ == "__main__":
    matrix = run_code()[0]
    print(f"Constructed Hadamard matrix of size {matrix.shape[0]}x{matrix.shape[1]}")
    # Calculate determinant for verification
    det_val = np.linalg.det(matrix.astype(float))
    print(f"Determinant: {abs(det_val):.2e}")
