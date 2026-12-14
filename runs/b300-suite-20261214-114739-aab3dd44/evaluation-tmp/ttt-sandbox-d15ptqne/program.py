# EVOLVE-BLOCK-START
import numpy as np
import random
import itertools
import time

# ----------------------------------------------------------------------
# Utility constructions
# ----------------------------------------------------------------------
def _build_sylvester_hadamard(limit):
    """Construct a Sylvester Hadamard matrix of size at least `limit`."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑compute a 32×32 Sylvester Hadamard matrix – the basis for many seeds
_FULL_HAD_32 = _build_sylvester_hadamard(32)

def _legendre_matrix(p):
    """Return the Legendre‑symbol matrix of order `p` (prime)."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Apply independent random row/column sign flips (preserves |det|)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _sub_hadamard(m):
    """Extract a random `m×m` sub‑matrix from the 32×32 Sylvester matrix."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)

# ----------------------------------------------------------------------
# Local optimisation primitives
# ----------------------------------------------------------------------
def _steepest_ascent(mat, max_iters=None):
    """
    Greedy optimisation: repeatedly flip the single entry that yields the
    largest multiplicative increase in the absolute determinant.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80                # generous default
    # Initial inverse (float)
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    recompute_interval = 200
    steps = 0
    tol = 1e-14

    while True:
        # factor by which determinant would change if entry (i,j) were flipped
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Flip the entry
        mat[i, j] = -a_ij

        # Sherman‑Morrison update of the inverse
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

        if max_iters is not None and steps >= max_iters:
            break

    # Final determinant (fresh)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det


def _pair_flip_opt(mat, cur_det, trials=1500):
    """
    Random double‑flip search: try a number of random two‑entry flips and keep
    the best improvement.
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
        try:
            det_val = abs(float(np.linalg.det(cand.astype(float))))
        except Exception:
            det_val = 0.0
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det


def _escape_and_optimize(mat, attempts=5, flips_per_attempt=6):
    """
    Apply a few random perturbations (flipping a handful of entries) and
    re‑optimise each perturbed matrix with steepest ascent + pair‑flip polishing.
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
        pert, val = _steepest_ascent(pert)
        pert, val = _pair_flip_opt(pert, val, trials=500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large absolute determinant.
    Combines an exhaustive Sylvester sub‑matrix seed, Legendre seeds and a
    time‑bounded stochastic optimisation loop.
    """
    # ------------------------------------------------------------------
    # 1. Exhaustive Sylvester sub‑matrix seed (fast, strong baseline)
    # ------------------------------------------------------------------
    idx_range = list(range(_FULL_HAD_32.shape[0]))
    best_sub_mat = None
    best_sub_det = -1.0
    # Enumerate all ways to drop three rows/columns (choose 3 indices to delete)
    for drop in itertools.combinations(idx_range, 3):
        keep = [i for i in idx_range if i not in drop]
        M = _FULL_HAD_32[np.ix_(keep, keep)].astype(np.int8)
        try:
            det_val = abs(float(np.linalg.det(M.astype(float))))
        except Exception:
            det_val = 0.0
        if det_val > best_sub_det:
            best_sub_det = det_val
            best_sub_mat = M.copy()

    # ------------------------------------------------------------------
    # 2. Classical Legendre‑symbol seeds
    # ------------------------------------------------------------------
    legendre = _legendre_matrix(n).astype(np.int8)
    legendre_plus = legendre.copy()
    np.fill_diagonal(legendre_plus, 1)

    cur_mat1, cur_det1 = _steepest_ascent(legendre.copy())
    cur_mat2, cur_det2 = _steepest_ascent(legendre_plus.copy())

    # ------------------------------------------------------------------
    # 3. Initialise the current best matrix
    # ------------------------------------------------------------------
    best_mat = best_sub_mat
    best_det = best_sub_det
    if cur_det1 > best_det:
        best_mat, best_det = cur_mat1.copy(), cur_det1
    if cur_det2 > best_det:
        best_mat, best_det = cur_mat2.copy(), cur_det2

    # ------------------------------------------------------------------
    # 4. A few quick random hill‑climbs
    # ------------------------------------------------------------------
    for _ in range(8):
        rnd = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        rnd_opt, val = _steepest_ascent(rnd)
        if val > best_det:
            best_mat, best_det = rnd_opt.copy(), val

    # ------------------------------------------------------------------
    # 5. Main time‑bounded stochastic search
    # ------------------------------------------------------------------
    start_time = time.time()
    time_budget = 460.0                         # seconds (leaves margin for polishing)

    while time.time() - start_time < time_budget:
        r = random.random()
        # Choose a generation strategy for the candidate
        if r < 0.20:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)    # pure random
        elif r < 0.40:
            cand = _sub_hadamard(n)                                         # random Sylvester sub‑matrix
        elif r < 0.60:
            cand = _random_equivalent(_legendre_matrix(n))                  # jittered Legendre
        elif r < 0.80:
            cand = best_mat.copy()                                          # perturb current best
            flip_frac = random.uniform(0.05, 0.10)                           # flip 5‑10 % of entries
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        else:
            cand = _random_equivalent(_legendre_matrix(n))                  # another jittered Legendre

        # Local greedy optimisation (moderate budget)
        cand, det_val = _steepest_ascent(cand, max_iters=n * n * 60)

        # Escape routine adds a few random perturbations and re‑optimises
        cand, det_val = _escape_and_optimize(cand, attempts=3, flips_per_attempt=5)

        # Fine‑grained double‑flip polishing
        cand, det_val = _pair_flip_opt(cand, det_val, trials=1200)

        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # ------------------------------------------------------------------
    # 6. Final intensive polishing
    # ------------------------------------------------------------------
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 200)
    best_mat, _ = _pair_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=4000,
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
