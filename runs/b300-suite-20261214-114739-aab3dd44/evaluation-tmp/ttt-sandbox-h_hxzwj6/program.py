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

# Pre‑computed Sylvester matrices for quick sub‑matrix extraction.
_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

# ---------- Seed constructions ----------
def legendre_matrix(p, diag=-1):
    """Paley (Legendre) matrix for a prime p.
    Off‑diagonal entries are 1 if (i‑j) is a quadratic residue, else -1.
    `diag` specifies the diagonal entry (±1)."""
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

# ---------- Core optimiser ----------
def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """Greedy hill‑climbing that flips the single entry giving the biggest
    absolute‑determinant improvement (using Sherman‑Morrison updates)."""
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(float)
    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        cur_det = float(np.linalg.det(A))
        invA = None

    if max_iters is None:
        max_iters = n * n * 200   # generous upper bound

    for _ in range(max_iters):
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break

        factor = 1.0 - 2.0 * mat * invA.T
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
        denom = 1.0 + delta * invA[j, i]   # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def exhaustive_pair_optimize(mat):
    """Find the best improving pair of flips by exhaustive search.
    Returns (new_matrix, factor, improved_flag)."""
    n = mat.shape[0]
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        return mat, 1.0, False

    rows, cols = np.indices((n, n))
    rows = rows.ravel()
    cols = cols.ravel()
    a_flat = mat.ravel()
    k = a_flat.size

    best_imp = 0.0
    best = None
    inv = invA

    for idx1 in range(k - 1):
        i1 = rows[idx1]
        j1 = cols[idx1]
        a1 = a_flat[idx1]
        inv_j1_i1 = inv[j1, i1]
        k11 = 1.0 - 2.0 * a1 * inv_j1_i1
        for idx2 in range(idx1 + 1, k):
            i2 = rows[idx2]
            j2 = cols[idx2]
            a2 = a_flat[idx2]
            k22 = 1.0 - 2.0 * a2 * inv[j2, i2]
            k12 = -2.0 * a2 * inv[j1, i2]
            k21 = -2.0 * a1 * inv[j2, i1]
            det_factor = k11 * k22 - k12 * k21
            imp = abs(det_factor) - 1.0
            if imp > best_imp:
                best_imp = imp
                best = (i1, j1, i2, j2, det_factor)

    if best is not None and best_imp > 1e-12:
        i1, j1, i2, j2, factor = best
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        return mat, factor, True
    return mat, 1.0, False

def random_pair_optimize(mat, attempts=300):
    """Try random two‑entry flips; keep the best improving pair."""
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
        k11 = 1.0 - 2.0 * a1 * invA[j1, i1]
        k22 = 1.0 - 2.0 * a2 * invA[j2, i2]
        k12 = -2.0 * a2 * invA[j1, i2]
        k21 = -2.0 * a1 * invA[j2, i1]
        detK = k11 * k22 - k12 * k21
        imp = abs(detK) - 1.0
        if imp > best_imp:
            best_imp = imp
            best_pair = (i1, j1, i2, j2, detK)

    if best_pair and best_imp > 1e-12:
        i1, j1, i2, j2, _ = best_pair
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        return mat, True
    return mat, False

def random_triple_optimize(mat, attempts=200):
    """Try random three‑entry flips; keep the best improving triple."""
    n = mat.shape[0]
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        return mat, False

    best_imp = 0.0
    best = None
    for _ in range(attempts):
        i1, j1 = random.randrange(n), random.randrange(n)
        i2, j2 = random.randrange(n), random.randrange(n)
        i3, j3 = random.randrange(n), random.randrange(n)

        a1 = mat[i1, j1]
        a2 = mat[i2, j2]
        a3 = mat[i3, j3]

        K = np.empty((3, 3), dtype=np.float64)
        K[0, 0] = 1.0 - 2.0 * a1 * invA[j1, i1]
        K[1, 1] = 1.0 - 2.0 * a2 * invA[j2, i2]
        K[2, 2] = 1.0 - 2.0 * a3 * invA[j3, i3]

        K[0, 1] = -2.0 * a2 * invA[j1, i2]
        K[0, 2] = -2.0 * a3 * invA[j1, i3]
        K[1, 0] = -2.0 * a1 * invA[j2, i1]
        K[1, 2] = -2.0 * a3 * invA[j2, i3]
        K[2, 0] = -2.0 * a1 * invA[j3, i1]
        K[2, 1] = -2.0 * a2 * invA[j3, i2]

        det_factor = np.linalg.det(K)
        imp = abs(det_factor) - 1.0
        if imp > best_imp:
            best_imp = imp
            best = (i1, j1, i2, j2, i3, j3, det_factor)

    if best and best_imp > 1e-12:
        i1, j1, i2, j2, i3, j3, _ = best
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        mat[i3, j3] = -mat[i3, j3]
        return mat, True
    return mat, False

def escape_and_optimize(mat, attempts=3, flips_per_attempt=4):
    """Apply a few random perturbations followed by a steepest‑ascent search."""
    best = mat.copy()
    try:
        best_val = abs(float(np.linalg.det(best.astype(float))))
    except Exception:
        best_val = 0.0
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = steepest_ascent(pert)
        if val > best_val:
            best_val = val
            best = pert.copy()
    return best, best_val

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """Search for a ±1 matrix of order n (default 29) with a large absolute determinant."""
    start_time = time.time()
    time_budget = 480.0   # stay comfortably below the 500 s per‑run limit

    # ---- Deterministic seeds -------------------------------------------------
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        sub_hadamard(n),
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    ]

    best_mat = None
    best_val = -1.0

    for seed in seeds:
        mat, val = steepest_ascent(seed)
        # try exhaustive pair improvement a couple of times
        for _ in range(2):
            mat, _, improved = exhaustive_pair_optimize(mat)
            if not improved:
                break
            mat, val = steepest_ascent(mat, max_iters=n * n * 20)
        try:
            val = abs(float(np.linalg.det(mat.astype(float))))
        except Exception:
            val = 0.0
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # ---- Multi‑restart stochastic search -------------------------------------
    while time.time() - start_time < time_budget:
        r = random.random()
        if r < 0.20:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.35:
            cand = sub_hadamard(n)
        elif r < 0.55:
            cand = legendre_matrix(n, diag=-1)
        elif r < 0.70:
            cand = legendre_matrix(n, diag=1)
        elif r < 0.85:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        else:
            # Perturb the current global best modestly
            cand = best_mat.copy()
            flips = max(1, int(0.05 * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]

        # Core optimisation for this candidate
        cand, cand_val = steepest_ascent(cand)

        # Exhaustive pair improvement (up to two passes)
        for _ in range(2):
            cand, _, improved = exhaustive_pair_optimize(cand)
            if not improved:
                break
            try:
                cand_val = abs(float(np.linalg.det(cand.astype(float))))
            except Exception:
                cand_val = 0.0
            cand, cand_val = steepest_ascent(cand, max_iters=n * n * 10)

        # Occasional random escapes
        if random.random() < 0.15:
            cand, _ = random_pair_optimize(cand, attempts=400)

        if random.random() < 0.10:
            cand, improved = random_triple_optimize(cand, attempts=250)
            if improved:
                cand, cand_val = steepest_ascent(cand, max_iters=n * n * 15)

        # Final determinant evaluation
        try:
            cand_val = abs(float(np.linalg.det(cand.astype(float))))
        except Exception:
            cand_val = 0.0

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()
            bound = n ** (n / 2)
            if best_val > 0.995 * bound:
                break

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
