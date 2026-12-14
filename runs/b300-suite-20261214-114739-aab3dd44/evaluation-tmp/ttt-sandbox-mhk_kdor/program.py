# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ---------- Helper constructions ----------
def _build_sylvester_hadamard(limit):
    """Build a Sylvester Hadamard matrix of size at least `limit`."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑compute a 32×32 Sylvester matrix (covers n=29 comfortably)
_FULL_HAD_32 = _build_sylvester_hadamard(32)

def _legendre_matrix(p):
    """Legendre‑symbol matrix of order p (prime). Returns int8 array of ±1."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Flip rows and columns independently by random signs (det magnitude unchanged)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _random_permutation(mat):
    """Apply a random permutation to rows and columns simultaneously."""
    perm = np.random.permutation(mat.shape[0])
    return mat[perm][:, perm]

def _sub_hadamard(m):
    """Extract a random m×m submatrix from the pre‑computed 32×32 Sylvester matrix."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)


# ---------- Local optimisation primitives ----------
def _steepest_ascent(mat, max_iters=None, deadline=None):
    """
    Greedy improvement: repeatedly flip the entry that yields the
    largest multiplicative increase of the absolute determinant.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80
    # Initial inverse (float64)
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    recompute_interval = 200
    steps = 0
    tol = 1e-14

    while True:
        # Potential multiplicative factors for each single‑entry flip
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Apply the flip
        mat[i, j] = -a_ij

        # Sherman‑Morrison rank‑one update of the inverse
        alpha = -2.0 * a_ij
        col_i = invA[:, i].copy()
        row_j = invA[j, :].copy()
        denom = f
        if abs(denom) < 1e-14:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))
        else:
            invA = invA - (alpha * np.outer(col_i, row_j)) / denom

        steps += 1
        if steps % recompute_interval == 0:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))

        if steps >= max_iters:
            break
        if deadline is not None and time.time() > deadline:
            break

    # Fresh determinant for robustness
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det


def _pair_flip_opt(mat, cur_det, trials=1200):
    """
    Randomly try a number of double‑flips; keep any improvement.
    """
    n = mat.shape[0]
    best_mat = mat
    best_det = cur_det
    for _ in range(trials):
        i1, j1 = random.randrange(n), random.randrange(n)
        i2, j2 = random.randrange(n), random.randrange(n)
        if i1 == i2 and j1 == j2:
            continue
        cand = best_mat.copy()
        cand[i1, j1] = -cand[i1, j1]
        cand[i2, j2] = -cand[i2, j2]
        det_val = abs(float(np.linalg.det(cand.astype(float))))
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det


def _triple_flip_opt(mat, cur_det, trials=600):
    """
    Randomly try triple flips; keep any improvement.
    """
    n = mat.shape[0]
    best_mat = mat
    best_det = cur_det
    for _ in range(trials):
        i1, j1 = random.randrange(n), random.randrange(n)
        i2, j2 = random.randrange(n), random.randrange(n)
        i3, j3 = random.randrange(n), random.randrange(n)
        if (i1, j1) == (i2, j2) or (i1, j1) == (i3, j3) or (i2, j2) == (i3, j3):
            continue
        cand = best_mat.copy()
        cand[i1, j1] = -cand[i1, j1]
        cand[i2, j2] = -cand[i2, j2]
        cand[i3, j3] = -cand[i3, j3]
        det_val = abs(float(np.linalg.det(cand.astype(float))))
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det


def _escape_and_optimize(mat, attempts=5, flips_per_attempt=6, deadline=None):
    """
    Apply a few random perturbations (flipping a handful of entries) and
    re‑optimise each perturbed matrix with steepest ascent.
    """
    best = mat.copy()
    best_det = abs(float(np.linalg.det(mat.astype(float))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for __ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = _steepest_ascent(pert, deadline=deadline)
        pert, val = _pair_flip_opt(pert, val, trials=500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det


def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large absolute determinant.
    Mixes deterministic seeds (Legendre symbols, Sylvester sub‑matrices) with
    aggressive local search, random escapes and fine‑grained polishing.
    """
    # --- Deterministic seeds -------------------------------------------------
    base_legendre = _legendre_matrix(n).astype(np.int8)
    base_legendre_plus = base_legendre.copy()
    np.fill_diagonal(base_legendre_plus, 1)

    # Optimise the two Legendre seeds
    cur_mat1, cur_det1 = _steepest_ascent(base_legendre.copy())
    cur_mat2, cur_det2 = _steepest_ascent(base_legendre_plus.copy())

    if cur_det1 >= cur_det2:
        best_mat, best_det = cur_mat1.copy(), cur_det1
    else:
        best_mat, best_det = cur_mat2.copy(), cur_det2

    # --- Light random restarts (quick) --------------------------------------
    for _ in range(8):
        rnd = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        rnd_opt, val = _steepest_ascent(rnd, max_iters=n * n * 40)
        if val > best_det:
            best_mat, best_det = rnd_opt.copy(), val

    # --- Main time‑bounded search -------------------------------------------
    start_time = time.time()
    total_budget = 470.0                # seconds for the whole routine
    final_margin = 30.0                 # seconds reserved for final polishing

    while time.time() - start_time < total_budget - final_margin:
        # Choose a generation strategy for a fresh candidate
        r = random.random()
        if r < 0.16:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.32:
            cand = _sub_hadamard(n)
            cand = _random_equivalent(cand)
        elif r < 0.48:
            cand = _random_equivalent(_legendre_matrix(n).astype(np.int8))
        elif r < 0.64:
            # Perturb the current best solution
            cand = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.13)   # 4‑13 % of entries
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        elif r < 0.80:
            cand = _random_equivalent(best_mat.copy())
        else:
            cand = _random_equivalent(_random_permutation(_sub_hadamard(n)))

        # Local greedy optimisation – generous iteration budget
        cand, det_val = _steepest_ascent(
            cand,
            max_iters=n * n * 80,
            deadline=start_time + total_budget - final_margin
        )

        # Escape routine: a few random perturbations followed by re‑optimisation
        cand, det_val = _escape_and_optimize(
            cand,
            attempts=3,
            flips_per_attempt=5,
            deadline=start_time + total_budget - final_margin
        )

        # Double‑flip polishing
        cand, det_val = _pair_flip_opt(cand, det_val, trials=1500)

        # Triple‑flip polishing (lighter)
        cand, det_val = _triple_flip_opt(cand, det_val, trials=800)

        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # --- Final intensive polishing -------------------------------------------
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 150)

    best_mat, _ = _pair_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=2500,
    )

    best_mat, _ = _triple_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=2000,
    )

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
