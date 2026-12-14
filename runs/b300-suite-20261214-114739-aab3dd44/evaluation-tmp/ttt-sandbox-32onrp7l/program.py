# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def _sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit`."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrices (sizes 32 and 64 are enough for n=29)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)
_FULL_HADAMARD_32 = _sylvester_hadamard(32)

def legendre_matrix(p, diag=-1):
    """Paley (Legendre) matrix for a prime p.
    Diagonal entries are set to `diag` (±1)."""
    qr = {(i * i) % p for i in range(1, p)}   # quadratic residues modulo p (excluding 0)
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            if i == j:
                M[i, j] = diag
            else:
                diff = (i - j) % p
                M[i, j] = 1 if diff in qr else -1
    return M

def sub_hadamard(m):
    """Return a random m×m sub‑matrix taken from a pre‑computed Sylvester Hadamard."""
    src = _FULL_HADAMARD_64 if m > 32 else _FULL_HADAMARD_32
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def balanced_random_matrix(n):
    """Create a random ±1 matrix where each row is as balanced as possible."""
    mat = np.empty((n, n), dtype=np.int8)
    half = n // 2
    pos = half + (n % 2)          # number of +1's per row when n is odd
    for i in range(n):
        row = np.array([1] * pos + [-1] * half, dtype=np.int8)
        np.random.shuffle(row)
        mat[i] = row
    return mat

def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """Greedy hill‑climbing that flips the entry giving the biggest absolute‑determinant gain."""
    n = mat.shape[0]
    mat = mat.copy()
    try:
        invA = np.linalg.inv(mat.astype(float))
        cur_det = float(np.linalg.det(mat.astype(float)))
    except np.linalg.LinAlgError:
        invA = None
        cur_det = float(np.linalg.det(mat.astype(float)))

    if max_iters is None:
        max_iters = n * n * 400   # more iterations than the reference

    for _ in range(max_iters):
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break

        # determinant change factor for flipping each entry
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]

        # Apply the flip
        mat[i, j] = -aij
        cur_det *= f

        # Sherman‑Morrison rank‑1 update of the inverse
        delta = -2.0 * aij
        denom = 1.0 + delta * invA[j, i]   # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # Final absolute determinant (for safety)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat, attempts=800):
    """Attempt a random two‑entry flip that improves the absolute determinant."""
    n = mat.shape[0]
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        return mat, False

    best_imp = 0.0
    best_pair = None
    for _ in range(attempts):
        i1 = random.randrange(n)
        j1 = random.randrange(n)
        i2 = random.randrange(n)
        j2 = random.randrange(n)
        if i1 == i2 and j1 == j2:
            continue
        a1 = mat[i1, j1]
        a2 = mat[i2, j2]

        # 2×2 determinant lemma
        k11 = 1.0 - 2.0 * a1 * invA[j1, i1]
        k22 = 1.0 - 2.0 * a2 * invA[j2, i2]
        k12 = -2.0 * a2 * invA[j1, i2]
        k21 = -2.0 * a1 * invA[j2, i1]
        detK = k11 * k22 - k12 * k21
        imp = abs(detK) - 1.0
        if imp > best_imp:
            best_imp = imp
            best_pair = (i1, j1, i2, j2)

    if best_pair and best_imp > 1e-12:
        i1, j1, i2, j2 = best_pair
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        return mat, True
    return mat, False

def escape_and_optimize(mat, attempts=5, flips_per_attempt=6):
    """Perform a few random perturbations followed by steepest ascent (plus optional pair flips)."""
    best = mat.copy()
    best_val = abs(float(np.linalg.det(best.astype(float))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = steepest_ascent(pert)
        pert, improved = pair_flip_optimize(pert, attempts=400)
        if val > best_val:
            best_val = val
            best = pert.copy()
    return best, best_val

def construct_hadamard_matrix(n=29):
    """Search for a ±1 matrix of order n with a large absolute determinant."""
    start_time = time.time()
    time_budget = 470.0   # stay safely below the 500 s per‑run limit

    # ---- Deterministic seeds -------------------------------------------------
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        sub_hadamard(n),
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        balanced_random_matrix(n),
    ]

    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # ---- Multi‑restart stochastic search -------------------------------------
    # Candidate‑generation probabilities
    prob_random = 0.15
    prob_sub    = 0.15
    prob_leg    = 0.15
    prob_leg1   = 0.10
    prob_circ   = 0.10
    prob_bal    = 0.10
    prob_perturb = 0.15
    prob_best   = 0.10   # implicitly used in the final else clause

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_leg:
            cand = legendre_matrix(n, diag=-1)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1:
            cand = legendre_matrix(n, diag=1)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ + prob_bal:
            cand = balanced_random_matrix(n)
        elif r < prob_random + prob_sub + prob_leg + prob_leg1 + prob_circ + prob_bal + prob_perturb:
            # Perturb the current best modestly.
            cand = best_mat.copy()
            flip_frac = random.uniform(0.02, 0.06)   # flip 2‑6 % of entries
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        else:
            cand = best_mat.copy()

        # Greedy steepest‑ascent optimisation.
        cand, cand_val = steepest_ascent(cand)

        # Apply a couple of pair‑flip polishing rounds.
        for _ in range(2):
            cand, improved = pair_flip_optimize(cand, attempts=800)
            if improved:
                cand, cand_val = steepest_ascent(cand)

        # Occasionally invoke a small escape routine.
        if random.random() < 0.2:
            cand, cand_val = escape_and_optimize(cand, attempts=3, flips_per_attempt=5)

        # Update the global best if we have improved.
        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

        # Early exit if we have already reached a very high proportion of the bound.
        bound = n ** (n / 2)
        if best_val > 0.96 * bound:
            break

    # ---- Final polishing on the best matrix ---------------------------------
    if time.time() - start_time < time_budget - 5.0:
        # A longer steepest‑ascent sweep.
        best_mat, best_val = steepest_ascent(best_mat, max_iters=n * n * 800)

        # Repeated pair‑flip polishing until no further gain or time runs out.
        improved = True
        while improved and (time.time() - start_time) < time_budget:
            best_mat, improved = pair_flip_optimize(best_mat, attempts=1200)
            if improved:
                best_mat, best_val = steepest_ascent(best_mat, max_iters=n * n * 200)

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
