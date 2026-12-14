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
    """
    Greedy hill‑climbing using Sherman‑Morrison updates.
    Flips the entry giving the biggest absolute‑determinant improvement.
    Returns the locally optimal matrix and its absolute determinant.
    """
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

    # Re‑compute absolute determinant for safety
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat, attempts=300):
    """
    Attempt a random two‑entry flip that improves the absolute determinant.
    The determinant ratio for flipping (i1,j1) and (i2,j2) together can be
    evaluated via a 2×2 determinant lemma using the current inverse.
    Returns the possibly‑modified matrix and a flag indicating whether an
    improving pair was applied.
    """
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
        # 2×2 matrix K = I + Vᵀ A⁻¹ U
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

def escape_and_optimize(mat, attempts=4, flips_per_attempt=3):
    """
    Perform a few random perturbations followed by a steepest‑ascent optimisation.
    Returns the best matrix found and its absolute determinant.
    """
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
        if val > best_val:
            best_val = val
            best = pert.copy()
    return best, best_val

# ---------- Simulated annealing optimiser ----------
def simulated_annealing_optimize(start_mat, time_budget):
    """
    Simulated‑annealing local search starting from `start_mat`.
    Returns a (matrix, absolute_determinant) pair found within `time_budget` seconds.
    """
    n = start_mat.shape[0]
    mat = start_mat.copy()
    A = mat.astype(float)

    # compute initial inverse and log‑determinant
    try:
        invA = np.linalg.inv(A)
        det_val = np.linalg.det(A)
        if det_val == 0.0:
            cur_log_det = -np.inf
        else:
            cur_log_det = np.log(abs(det_val))
    except np.linalg.LinAlgError:
        return mat, 0.0

    cur_mat = mat
    cur_inv = invA
    cur_log = cur_log_det

    best_mat = cur_mat.copy()
    best_log = cur_log

    start = time.time()
    T_start = 0.5
    T_end = 0.001
    accepted_since_recalc = 0

    while time.time() - start < time_budget:
        move_type = random.random()
        if move_type < 0.85:
            # single entry flip
            i = random.randrange(n)
            j = random.randrange(n)
            aij = cur_mat[i, j]
            factor = 1.0 - 2.0 * aij * cur_inv[j, i]
            if abs(factor) < 1e-12:
                continue
            new_log = cur_log + np.log(abs(factor))
        else:
            # two‑entry flip
            i1 = random.randrange(n)
            j1 = random.randrange(n)
            i2 = random.randrange(n)
            j2 = random.randrange(n)
            if i1 == i2 and j1 == j2:
                continue
            a1 = cur_mat[i1, j1]
            a2 = cur_mat[i2, j2]
            k11 = 1.0 - 2.0 * a1 * cur_inv[j1, i1]
            k22 = 1.0 - 2.0 * a2 * cur_inv[j2, i2]
            k12 = -2.0 * a2 * cur_inv[j1, i2]
            k21 = -2.0 * a1 * cur_inv[j2, i1]
            detK = k11 * k22 - k12 * k21
            if abs(detK) < 1e-12:
                continue
            new_log = cur_log + np.log(abs(detK))

        elapsed = time.time() - start
        frac = elapsed / time_budget
        T = T_start * (1 - frac) + T_end * frac

        if new_log > cur_log:
            accept = True
        else:
            prob = np.exp((new_log - cur_log) / max(T, 1e-12))
            accept = random.random() < prob

        if accept:
            if move_type < 0.85:
                # single flip with Sherman‑Morrison
                delta = -2.0 * aij
                denom = 1.0 + delta * cur_inv[j, i]
                if abs(denom) < 1e-12:
                    cur_mat[i, j] = -aij
                    cur_inv = np.linalg.inv(cur_mat.astype(float))
                else:
                    cur_inv = cur_inv - (delta / denom) * np.outer(cur_inv[:, i], cur_inv[j, :])
                    cur_mat[i, j] = -aij
                cur_log = new_log
                accepted_since_recalc += 1
            else:
                # double flip – recompute full inverse afterwards
                cur_mat[i1, j1] = -cur_mat[i1, j1]
                cur_mat[i2, j2] = -cur_mat[i2, j2]
                try:
                    cur_inv = np.linalg.inv(cur_mat.astype(float))
                except np.linalg.LinAlgError:
                    cur_mat[i1, j1] = -cur_mat[i1, j1]
                    cur_mat[i2, j2] = -cur_mat[i2, j2]
                    cur_inv = np.linalg.inv(cur_mat.astype(float))
                cur_log = new_log
                accepted_since_recalc += 2

            if cur_log > best_log:
                best_log = cur_log
                best_mat = cur_mat.copy()

        if accepted_since_recalc >= 500:
            try:
                cur_inv = np.linalg.inv(cur_mat.astype(float))
                cur_log = np.log(abs(np.linalg.det(cur_mat.astype(float))))
                accepted_since_recalc = 0
            except np.linalg.LinAlgError:
                # restart from best if path became singular
                cur_mat = best_mat.copy()
                cur_inv = np.linalg.inv(cur_mat.astype(float))
                cur_log = best_log
                accepted_since_recalc = 0

    final_abs_det = abs(float(np.linalg.det(best_mat.astype(float))))
    return best_mat, final_abs_det

# ---------- Main constructor ----------
def construct_hadamard_matrix(n=29):
    """
    Search for a ±1 matrix of order n (default 29) with a large absolute determinant.
    The algorithm uses deterministic seeds, steepest‑ascent hill‑climbing and a
    time‑limited simulated‑annealing phase to improve the result.
    """
    start_time = time.time()
    time_budget = 470.0   # stay comfortably below the 500 s per‑run limit

    # ---- Deterministic seeds -------------------------------------------------
    seeds = [
        legendre_matrix(n, diag=-1),                     # classic Paley matrix (diag –1)
        legendre_matrix(n, diag=1),                      # same construction with diag +1
        sub_hadamard(n),                                 # random sub‑matrix of a Sylvester Hadamard
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),  # random circulant
        np.random.choice([-1, 1], size=(n, n)).astype(np.int8)  # pure random
    ]

    best_mat = None
    best_val = -1.0

    # Quick steepest‑ascent on each seed.
    for seed in seeds:
        mat, val = steepest_ascent(seed, max_iters=n*n*150)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()
        if time.time() - start_time > time_budget * 0.3:
            break

    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        best_val = abs(float(np.linalg.det(best_mat.astype(float))))

    # ---- Simulated‑annealing search -----------------------------------------
    while time.time() - start_time < time_budget:
        remaining = time_budget - (time.time() - start_time)
        slice_budget = min(12.0, remaining)

        # Light perturbation of the current best.
        start_mat = best_mat.copy()
        flip_frac = 0.02
        flips = max(1, int(flip_frac * n * n))
        indices = random.sample(range(n * n), flips)
        for idx in indices:
            i, j = divmod(idx, n)
            start_mat[i, j] = -start_mat[i, j]

        cand_mat, cand_val = simulated_annealing_optimize(start_mat, slice_budget)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand_mat.copy()

        bound = n ** (n / 2)
        if best_val > 0.99 * bound:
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
