# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Helper constructions
# ----------------------------------------------------------------------
def _build_sylvester_hadamard(limit: int) -> np.ndarray:
    """Construct Sylvester Hadamard matrix of size at least `limit`."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# a 32×32 Sylvester matrix – used for sub‑matrix sampling
_FULL_HAD_32 = _build_sylvester_hadamard(32)

def _legendre_matrix(p: int) -> np.ndarray:
    """Return the Legendre‑symbol matrix of order p (p must be prime)."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat: np.ndarray) -> np.ndarray:
    """Apply independent random row/column sign flips (preserves |det|)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _sub_hadamard(m: int) -> np.ndarray:
    """Extract a random m×m sub‑matrix from the pre‑computed 32×32 Hadamard."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)

# ----------------------------------------------------------------------
# Local optimisation primitives
# ----------------------------------------------------------------------
def _steepest_ascent(mat: np.ndarray, max_iters: int = None,
                     recompute_interval: int = 200) -> tuple[np.ndarray, float]:
    """
    Greedy hill‑climbing: repeatedly flip the entry that yields the
    largest multiplicative increase of the absolute determinant.
    Returns the (optimised matrix, final absolute determinant).
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80

    # initialise inverse (float)
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    steps = 0
    tol = 1e-14

    while True:
        factor = 1.0 - 2.0 * mat * invA.T          # shape (n,n)
        improvement = np.abs(factor) - 1.0        # multiplicative gain
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]                         # denominator for SM

        # flip entry (i,j)
        mat[i, j] = -a_ij

        # Sherman‑Morrison update of the inverse
        alpha = -2.0 * a_ij
        col_i = invA[:, i].copy()
        row_j = invA[j, :].copy()
        denom = f
        if abs(denom) < 1e-14:
            # re‑compute from scratch for numerical stability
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

    # final absolute determinant (fresh compute)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det


def _pair_flip_opt(mat: np.ndarray, cur_det: float, trials: int = 1500) -> tuple[np.ndarray, float]:
    """Try many random double‑flips and keep the best improvement."""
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


def _triple_flip_opt(mat: np.ndarray, cur_det: float, trials: int = 800) -> tuple[np.ndarray, float]:
    """Random triple‑flip search – useful for escaping deeper plateaux."""
    n = mat.shape[0]
    best_mat = mat
    best_det = cur_det
    for _ in range(trials):
        i1, j1 = random.randrange(n), random.randrange(n)
        i2, j2 = random.randrange(n), random.randrange(n)
        i3, j3 = random.randrange(n), random.randrange(n)
        # ensure we have three distinct positions
        if len({(i1, j1), (i2, j2), (i3, j3)}) < 3:
            continue
        cand = best_mat.copy()
        cand[i1, j1] = -cand[i1, j1]
        cand[i2, j2] = -cand[i2, j2]
        cand[i3, j3] = -cand[i3, j3]
        try:
            det_val = abs(float(np.linalg.det(cand.astype(float))))
        except Exception:
            det_val = 0.0
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det


def _escape_and_optimize(mat: np.ndarray, attempts: int = 8,
                         flips_per_attempt: int = 8) -> tuple[np.ndarray, float]:
    """
    Apply a handful of random perturbations (flipping a few entries)
    and re‑optimise each perturbed matrix with steepest ascent.
    """
    best = mat.copy()
    best_det = abs(float(np.linalg.det(mat.astype(float))))
    n = mat.shape[0]

    for _ in range(attempts):
        pert = best.copy()
        # random entry flips
        for __ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        # occasionally perform a random global row/col equivalent move
        if random.random() < 0.3:
            pert = _random_equivalent(pert)

        pert, val = _steepest_ascent(pert, max_iters=n * n * 40)
        # a short pair‑flip polishing after each escape
        pert, val = _pair_flip_opt(pert, val, trials=500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n: int = 29) -> np.ndarray:
    """
    Heuristic construction of an n×n ±1 matrix with a large absolute
    determinant. The algorithm mixes deterministic seeds (Legendre,
    Sylvester sub‑matrices) with intensive hill‑climbing, escape
    procedures and multi‑flip polishing.
    """
    assert n == 29, "This heuristic is tuned for n=29."

    # ------------------------------------------------------------------
    # Deterministic seeds
    # ------------------------------------------------------------------
    base_legendre = _legendre_matrix(n).astype(np.int8)
    base_legendre_plus = base_legendre.copy()
    np.fill_diagonal(base_legendre_plus, 1)

    # optimise the two Legendre seeds
    cur_mat1, cur_det1 = _steepest_ascent(base_legendre.copy())
    cur_mat2, cur_det2 = _steepest_ascent(base_legendre_plus.copy())

    if cur_det1 >= cur_det2:
        best_mat, best_det = cur_mat1, cur_det1
    else:
        best_mat, best_det = cur_mat2, cur_det2

    # ------------------------------------------------------------------
    # Random initial starts
    # ------------------------------------------------------------------
    for _ in range(20):
        rnd = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        rnd_opt, val = _steepest_ascent(rnd)
        if val > best_det:
            best_mat, best_det = rnd_opt, val

    # ------------------------------------------------------------------
    # Main time‑bounded search
    # ------------------------------------------------------------------
    start_time = time.time()
    time_budget = 470.0                 # keep a margin for final polishing

    while time.time() - start_time < time_budget:
        r = random.random()
        # generate a fresh candidate according to a mixed strategy
        if r < 0.20:
            # pure random matrix
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.40:
            # random sub‑Hadamard from the 32×32 Sylvester matrix
            cand = _sub_hadamard(n)
        elif r < 0.60:
            # Legendre matrix with random row/col sign flips
            cand = _random_equivalent(_legendre_matrix(n))
        elif r < 0.80:
            # perturb current best solution (5‑12 % flips)
            cand = best_mat.copy()
            flip_frac = random.uniform(0.05, 0.12)
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        else:
            # jittered Legendre (row/col sign flips) – a cheap diversification
            cand = _random_equivalent(_legendre_matrix(n))

        # local greedy optimisation (moderate budget)
        cand, det_val = _steepest_ascent(cand, max_iters=n * n * 60)

        # escape routine – random perturbations + re‑optimisation
        cand, det_val = _escape_and_optimize(cand, attempts=4, flips_per_attempt=6)

        # fine‑grained double‑flip polishing
        cand, det_val = _pair_flip_opt(cand, det_val, trials=2000)

        # occasional triple‑flip polishing (lighter budget)
        cand, det_val = _triple_flip_opt(cand, det_val, trials=800)

        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # ------------------------------------------------------------------
    # Final intensive polishing
    # ------------------------------------------------------------------
    # A longer steepest‑ascent pass
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 200)

    # Exhaustive double‑flip search
    best_mat, _ = _pair_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=4000,
    )

    # Exhaustive triple‑flip search
    best_mat, _ = _triple_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=2000,
    )

    # A few random equivalent re‑optimisations (might uncover hidden symmetry)
    for _ in range(6):
        cand = _random_equivalent(best_mat)
        cand, val = _steepest_ascent(cand, max_iters=n * n * 30)
        if val > best_det:
            best_det = val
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
