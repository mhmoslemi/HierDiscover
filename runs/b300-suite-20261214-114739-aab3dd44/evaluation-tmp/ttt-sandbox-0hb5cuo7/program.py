# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ---------- Sylvester Hadamard utilities ----------
def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit` (next power of two)."""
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
    """Return a random m×m sub‑matrix taken from the Sylvester Hadamard of order 64."""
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
def greedy_hill_climb(mat, max_iters=None, recompute_interval=30, tol=1e-12):
    """
    Greedy hill‑climb by repeatedly flipping the entry that most
    increases |det|. Sherman‑Morrison updates keep the inverse and
    determinant up‑to‑date in O(n²) per flip.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)
    try:
        invA = np.linalg.inv(A)
        cur_det = np.linalg.det(A)
    except np.linalg.LinAlgError:
        cur_det = np.linalg.det(A)
        invA = None

    flips = 0
    while True:
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(np.float64))
            except np.linalg.LinAlgError:
                break

        factor = 1.0 - 2.0 * mat.astype(np.float64) * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]

        # Apply the flip.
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

    # Final absolute determinant (re‑compute for safety).
    try:
        final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def escape_and_optimize(mat, attempts=5, flips_per_attempt=5):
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
        cand, val = greedy_hill_climb(cand, recompute_interval=40)
        if val > best_val:
            best_val = val
            best = cand.copy()
    return best, best_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    Combines deterministic seeds, aggressive hill‑climbing,
    and a time‑limited multi‑restart stochastic search.
    """
    start_time = time.time()
    total_budget = 495.0                # seconds, safely below the 500 s limit.
    seed_budget = 45.0                  # seconds dedicated to diverse seed optimisation.
    bound = n ** (n / 2.0)              # Hadamard bound (n^{n/2}).

    best_mat = None
    best_val = -1.0

    # Pool of seed generators.
    seed_generators = [
        lambda: legendre_matrix(n),
        lambda: sub_hadamard(n),
        lambda: circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        lambda: qr_sign_matrix(n),
        lambda: np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    ]

    # --------------------------------------------------------------
    # 1) Initial diverse seeds with immediate greedy optimisation.
    # --------------------------------------------------------------
    while time.time() - start_time < seed_budget:
        seed = random.choice(seed_generators)()
        cand, cand_val = greedy_hill_climb(seed)
        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()
        # Occasionally try a small escape from the current best.
        if best_mat is not None and random.random() < 0.12:
            cand, cand_val = escape_and_optimize(best_mat,
                                                 attempts=3,
                                                 flips_per_attempt=4)
            if cand_val > best_val:
                best_val = cand_val
                best_mat = cand.copy()

    # --------------------------------------------------------------
    # 2) Main stochastic multi‑restart loop.
    # --------------------------------------------------------------
    probs = {
        "random": 0.18,
        "sub":    0.20,
        "circ":   0.12,
        "qr":     0.10,
        "perturb":0.28,
        "best":   0.12
    }
    # Normalise probabilities.
    total = sum(probs.values())
    for k in probs:
        probs[k] /= total

    def pick_candidate_type():
        r = random.random()
        cumulative = 0.0
        for typ, p in probs.items():
            cumulative += p
            if r < cumulative:
                return typ
        return "best"

    while time.time() - start_time < total_budget:
        typ = pick_candidate_type()
        if typ == "random":
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif typ == "sub":
            cand = sub_hadamard(n)
        elif typ == "circ":
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif typ == "qr":
            cand = qr_sign_matrix(n)
        elif typ == "perturb":
            if best_mat is None:
                cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
            else:
                cand = best_mat.copy()
                flip_frac = random.uniform(0.02, 0.06)   # flip 2‑6 % of entries
                flips = max(1, int(flip_frac * n * n))
                idxs = random.sample(range(n * n), flips)
                for idx in idxs:
                    i, j = divmod(idx, n)
                    cand[i, j] = -cand[i, j]
        else:  # typ == "best"
            if best_mat is None:
                cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
            else:
                cand = best_mat.copy()

        cand, cand_val = greedy_hill_climb(cand, recompute_interval=35)

        if random.random() < 0.15:
            cand, cand_val = escape_and_optimize(cand,
                                                 attempts=4,
                                                 flips_per_attempt=5)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

        # Early exit if a very high fraction of the Hadamard bound is reached.
        if best_val > 0.98 * bound:
            break

    # Return the best matrix found.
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
