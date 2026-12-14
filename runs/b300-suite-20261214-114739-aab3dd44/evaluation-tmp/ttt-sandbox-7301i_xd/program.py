# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# Utility: Sylvester Hadamard matrices.
def _sylvester_hadamard(min_size):
    """Generate a Sylvester Hadamard matrix of size >= min_size (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < min_size:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrices for quick sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# Seed constructors ---------------------------------------------------------

def legendre_matrix(p):
    """Paley (Legendre) matrix for a prime p ≡ 1 (mod 4). Diagonal entries are –1."""
    # Quadratic residues modulo p (excluding 0).
    qr = {(i * i) % p for i in range(1, p)}
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            M[i, j] = 1 if diff in qr else -1
    return M

def sub_hadamard(m):
    """Extract a random m×m sub‑matrix from a pre‑computed Sylvester Hadamard."""
    src = _FULL_HADAMARD_64 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v):
    """Construct a circulant ±1 matrix from vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def qr_sign_matrix(n):
    """Take the sign of a random orthogonal matrix from QR decomposition."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    return np.where(Q >= 0, 1, -1).astype(np.int8)

def random_matrix(n):
    """Uniform random ±1 matrix."""
    return np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

# Greedy hill‑climbing -------------------------------------------------------

def greedy_hill_climb(mat, max_iters=None, recompute_interval=30, tol=1e-12):
    """
    Greedy hill‑climbing that flips the entry giving the largest increase
    in |det|. Sherman‑Morrison updates keep the inverse and determinant up‑to‑date.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(np.float64)
    # initial inverse and determinant
    try:
        invA = np.linalg.inv(A)
        cur_det = np.linalg.det(A)
    except np.linalg.LinAlgError:
        # singular starting matrix – start with determinant zero, compute inverse lazily
        cur_det = np.linalg.det(A)
        invA = None

    flips = 0
    while True:
        # Ensure we have an inverse; recompute if needed.
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(np.float64))
            except np.linalg.LinAlgError:
                break

        # Compute factor = new_det / old_det for flipping each entry.
        factor = 1.0 - 2.0 * mat.astype(np.float64) * invA.T
        improvement = np.abs(factor) - 1.0  # increase in |det| factor.
        max_imp = improvement.max()
        if max_imp <= tol:
            # No beneficial flip found.
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]

        # Apply flip.
        mat[i, j] = -aij
        f = factor[i, j]  # new_det = cur_det * f
        cur_det *= f

        # Sherman‑Morrison update of inverse after rank‑1 change.
        delta = -2.0 * aij          # change = -2*aij * e_i e_j^T
        denom = f
        if abs(denom) < 1e-14:
            # Numerically unstable – recompute the inverse from scratch.
            invA = np.linalg.inv(mat.astype(np.float64))
        else:
            # inv(A - 2*aij*e_i e_j^T) = invA - (delta/denom) * invA[:, i] * invA[j, :]
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

        flips += 1
        if max_iters is not None and flips >= max_iters:
            break
        if flips % recompute_interval == 0:
            # Periodically refresh to keep numerical errors in check.
            A = mat.astype(np.float64)
            invA = np.linalg.inv(A)
            cur_det = np.linalg.det(A)

    # Return the matrix and its absolute determinant (re‑computed for safety).
    try:
        final_det = abs(float(np.linalg.det(mat.astype(np.float64))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def escape_and_optimize(mat, attempts=5, flips_per_attempt=5):
    """
    Perform a few random perturbations followed by a greedy hill‑climb,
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

# Main constructor -----------------------------------------------------------

def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    The routine mixes deterministic seeds, aggressive greedy optimisation and
    a time‑bounded stochastic multi‑restart loop.
    """
    start_time = time.time()
    # Use a generous but safe budget – we have up to 500 s per evaluation.
    time_budget = 480.0   # seconds

    # ---- Optimise a collection of seeds first ----
    seed_funcs = [
        lambda: legendre_matrix(n),
        lambda: sub_hadamard(n),
        lambda: circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        lambda: qr_sign_matrix(n),
        lambda: random_matrix(n)
    ]

    best_mat, best_val = None, -1.0
    for sf in seed_funcs:
        init = sf()
        opt_mat, opt_val = greedy_hill_climb(init)
        if opt_val > best_val:
            best_val, best_mat = opt_val, opt_mat.copy()

    # Fallback in the extremely unlikely case no seed succeeded.
    if best_mat is None:
        best_mat = random_matrix(n)
        best_val = abs(float(np.linalg.det(best_mat.astype(np.float64))))

    # ---- Main stochastic multi‑restart loop ----
    # Probabilities for picking different candidate generators.
    probs = {
        "random":   0.20,
        "sub":      0.20,
        "circ":     0.10,
        "qr":       0.10,
        "perturb":  0.30,
        "best":     0.10,
    }

    # Normalise cumulative thresholds.
    thresholds = []
    cumulative = 0.0
    for p in ["random", "sub", "circ", "qr", "perturb", "best"]:
        cumulative += probs[p]
        thresholds.append((cumulative, p))

    bound = n ** (n / 2.0)   # Hadamard bound – used for early exit only.

    while time.time() - start_time < time_budget:
        r = random.random()
        # Choose generator according to thresholds.
        for th, kind in thresholds:
            if r < th:
                choice = kind
                break

        if choice == "random":
            cand = random_matrix(n)
        elif choice == "sub":
            cand = sub_hadamard(n)
        elif choice == "circ":
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif choice == "qr":
            cand = qr_sign_matrix(n)
        elif choice == "perturb":
            # Small perturbation of the current best (typically 3‑6 % of entries).
            cand = best_mat.copy()
            flip_frac = random.uniform(0.03, 0.06)
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        else:  # "best"
            cand = best_mat.copy()

        # Greedy optimisation.
        cand, cand_val = greedy_hill_climb(cand, recompute_interval=35)

        # Occasionally invoke a more aggressive escape routine.
        if random.random() < 0.15:
            cand, cand_val = escape_and_optimize(cand, attempts=3, flips_per_attempt=4)

        if cand_val > best_val:
            best_val, best_mat = cand_val, cand.copy()

        # Early exit if a very high fraction of the Hadamard bound is reached.
        if best_val > 0.97 * bound:
            break

    # Return an integer matrix with entries exactly ±1.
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
