# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Sylvester Hadamard utilities
# ----------------------------------------------------------------------
def _sylvester_hadamard(limit: int) -> np.ndarray:
    """Generate a Sylvester Hadamard matrix of size at least `limit`
    (next power of two).  Entries are int8 (+/-1)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑compute a reasonably large Sylvester matrix – 128×128 is plenty.
_FULL_HAD_128 = _sylvester_hadamard(128)

# ----------------------------------------------------------------------
# Seed constructions
# ----------------------------------------------------------------------
def legendre_matrix(p: int, diag: int = -1) -> np.ndarray:
    """Paley (Legendre) matrix for a prime p (here p can be any odd integer).
    Off‑diagonal entry (i,j) is +1 if i‑j is a quadratic residue modulo p,
    otherwise –1.  The diagonal entries are set to `diag` (±1)."""
    qr = {(i * i) % p for i in range(1, p)}   # quadratic residues modulo p (exclude 0)
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            if i == j:
                M[i, j] = diag
            else:
                diff = (i - j) % p
                M[i, j] = 1 if diff in qr else -1
    return M

def sub_hadamard(m: int) -> np.ndarray:
    """Return a random m×m sub‑matrix taken from the pre‑computed 128‑order Sylvester Hadamard."""
    src = _FULL_HAD_128
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v: np.ndarray) -> np.ndarray:
    """Build a circulant ±1 matrix from a vector v (length n)."""
    n = v.shape[0]
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

# ----------------------------------------------------------------------
# Core optimisation primitives
# ----------------------------------------------------------------------
def steepest_ascent(mat: np.ndarray, max_iters: int = None, tol: float = 1e-12):
    """
    Greedy hill‑climbing with exact Sherman‑Morrison updates.
    Returns a locally optimal matrix and its absolute determinant.
    """
    n = mat.shape[0]
    mat = mat.copy()
    A = mat.astype(float)

    # initialise inverse & determinant (handle singular start)
    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        invA = None
        cur_det = float(np.linalg.det(A))

    if max_iters is None:
        max_iters = n * n * 250   # generous but still modest

    for _ in range(max_iters):
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break

        # factor = determinant change when flipping each entry
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]

        # apply flip
        mat[i, j] = -aij
        cur_det *= f

        # rank‑1 update of the inverse
        delta = -2.0 * aij
        denom = 1.0 + delta * invA[j, i]   # = factor[i, j]
        if abs(denom) < 1e-14:
            # fallback to full inversion if numerical issues arise
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # final absolute determinant (safety recompute)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat: np.ndarray, attempts: int = 2000):
    """
    Search for a pair of entries whose simultaneous flip improves the
    absolute determinant (evaluated via a 2×2 determinant lemma).
    Returns the possibly‑modified matrix and a flag indicating improvement.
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

def escape_and_optimize(mat: np.ndarray, attempts: int = 5, flips_per_attempt: int = 6):
    """
    Apply a few random perturbations (flipping a small fraction of entries)
    followed by a full steepest‑ascent optimisation.  Returns the best matrix
    discovered and its absolute determinant.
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

def crossover(mat1: np.ndarray, mat2: np.ndarray) -> np.ndarray:
    """Create a child matrix by randomly taking entries from either parent."""
    mask = np.random.rand(*mat1.shape) < 0.5
    child = np.where(mask, mat1, mat2).astype(np.int8)
    return child

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n: int = 29) -> np.ndarray:
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    The algorithm mixes deterministic seeds, aggressive hill‑climbing,
    pair‑flips, random perturbations and occasional crossover between
    high‑quality candidates.
    """
    start_time = time.time()
    time_budget = 460.0   # leave a safety margin under the 500 s limit

    # ---- Deterministic / high‑quality seeds --------------------------------
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        sub_hadamard(n),
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
        np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
    ]

    best_mat = None
    best_val = -1.0
    # keep a short elite pool for crossover
    elite = []

    for seed in seeds:
        mat, val = steepest_ascent(seed)
        if val > best_val:
            best_val = val
            best_mat = mat.copy()
        elite.append((val, mat.copy()))

    # keep the top‑few elite candidates sorted descending by value
    elite = sorted(elite, key=lambda x: x[0], reverse=True)[:5]

    # ---- Multi‑restart stochastic search -----------------------------------
    prob_random      = 0.10
    prob_sub         = 0.20
    prob_leg_minus   = 0.12
    prob_leg_plus    = 0.08
    prob_circulant   = 0.10
    prob_perturb_best= 0.15
    prob_crossover   = 0.15
    prob_escape      = 0.10   # directly reuse best (may still improve after hill‑climb)

    bound = n ** (n / 2)    # Hadamard bound for comparison / early exit

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_leg_minus:
            cand = legendre_matrix(n, diag=-1)
        elif r < prob_random + prob_sub + prob_leg_minus + prob_leg_plus:
            cand = legendre_matrix(n, diag=1)
        elif r < prob_random + prob_sub + prob_leg_minus + prob_leg_plus + prob_circulant:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_leg_minus + prob_leg_plus + prob_circulant + prob_perturb_best:
            # start from the current best and apply a moderate random perturbation
            cand = best_mat.copy()
            flip_frac = random.uniform(0.03, 0.10)     # flip 3‑10 % of the entries
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        elif r < prob_random + prob_sub + prob_leg_minus + prob_leg_plus + prob_circulant + prob_perturb_best + prob_crossover and len(elite) >= 2:
            # crossover between two elite individuals
            p1 = random.choice(elite)[1]
            p2 = random.choice(elite)[1]
            cand = crossover(p1, p2)
        else:
            # direct reuse of the current best (acts as a light perturb‑less hill‑climb)
            cand = best_mat.copy()

        # ------------------------------------------------------------------
        # Core improvement steps on the candidate
        # ------------------------------------------------------------------
        cand, cand_val = steepest_ascent(cand)

        # pair‑flip refinement (apply up to two successful rounds)
        for _ in range(2):
            cand, improved = pair_flip_optimize(cand, attempts=3000)
            if improved:
                cand, cand_val = steepest_ascent(cand)

        # occasional larger escape routine
        if random.random() < 0.30:
            cand, cand_val = escape_and_optimize(cand, attempts=4, flips_per_attempt=6)

        # ------------------------------------------------------------------
        # Update global best / elite pool
        # ------------------------------------------------------------------
        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()
            elite.append((cand_val, cand.copy()))
            elite = sorted(elite, key=lambda x: x[0], reverse=True)[:5]

        # early exit if we are extremely close to the Hadamard bound
        if best_val > 0.99 * bound:
            break

    # Return integer‑typed matrix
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
