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

_FULL_HADAMARD_32 = _sylvester_hadamard(32)
_FULL_HADAMARD_64 = _sylvester_hadamard(64)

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

def qr_sign_matrix(n):
    """Generate a ±1 matrix by taking the sign of a random orthogonal matrix."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    return np.where(Q >= 0, 1, -1).astype(np.int8)

def greedy_hill_climb(mat, max_iters=None, recompute_interval=30, tol=1e-12):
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

        mat[i, j] = -aij
        cur_det *= f

        delta = -2.0 * aij
        denom = f
        if abs(denom) < 1e-14:
            invA = None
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
        final_det = abs(np.linalg.det(mat.astype(np.float64)))
    except Exception:
        final_det = 0.0
    return mat, final_det

def annealing_optimize(mat, invA, cur_det, start_time, time_budget,
                       recompute_interval=50,
                       temp_start=2.0, temp_end=0.001):
    """
    Simulated annealing that flips individual entries using a Metropolis criterion.
    Returns the refined matrix, its inverse (may be None), and the absolute determinant.
    """
    n = mat.shape[0]
    mat = mat.copy()
    cur_det_abs = abs(cur_det)
    cur_logdet = np.log(cur_det_abs) if cur_det_abs > 0 else -np.inf
    flips_since_recomp = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed >= time_budget:
            break

        # Linear temperature schedule
        progress = elapsed / time_budget
        T = temp_start * (1 - progress) + temp_end * progress

        # Ensure we have a usable inverse; otherwise recompute.
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(np.float64))
            except np.linalg.LinAlgError:
                break

        i = random.randrange(n)
        j = random.randrange(n)

        aij = mat[i, j]
        f = 1.0 - 2.0 * aij * invA[j, i]

        if f == 0.0:
            delta_log = -np.inf
        else:
            delta_log = np.log(abs(f))

        accept = False
        if delta_log > 0:
            accept = True
        else:
            if T > 0 and random.random() < np.exp(delta_log / T):
                accept = True

        if accept:
            mat[i, j] = -aij
            cur_logdet += delta_log
            cur_det_abs = np.exp(cur_logdet) if cur_logdet > -np.inf else 0.0

            delta = -2.0 * aij
            denom = f
            if abs(denom) < 1e-14:
                invA = None
            else:
                invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

            flips_since_recomp += 1
            if flips_since_recomp >= recompute_interval:
                try:
                    A = mat.astype(np.float64)
                    invA = np.linalg.inv(A)
                    cur_det_abs = abs(np.linalg.det(A))
                    cur_logdet = np.log(cur_det_abs) if cur_det_abs > 0 else -np.inf
                except np.linalg.LinAlgError:
                    invA = None
                flips_since_recomp = 0

    # Re‑compute determinant for safety
    try:
        final_det_abs = abs(np.linalg.det(mat.astype(np.float64)))
    except Exception:
        final_det_abs = cur_det_abs
    return mat, invA, final_det_abs

def construct_hadamard_matrix(n=29):
    """
    Search for an n×n ±1 matrix with a large absolute determinant.
    Combines deterministic seeds, aggressive hill‑climbing,
    and a time‑limited multi‑restart stochastic search with annealing.
    """
    start_time = time.time()
    time_budget = 470.0   # seconds – below the 500 s per‑run limit.

    # ---- Initial seeds (each locally optimised) ----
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

    bound = n ** (n / 2.0)

    # ----- Probabilistic multi‑restart loop -----
    prob_random  = 0.20
    prob_sub     = 0.15
    prob_circ    = 0.10
    prob_qr      = 0.10
    prob_perturb = 0.30
    prob_best    = 0.15

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            cand = sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_circ:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < prob_random + prob_sub + prob_circ + prob_qr:
            cand = qr_sign_matrix(n)
        elif r < prob_random + prob_sub + prob_circ + prob_qr + prob_perturb:
            cand = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.08)
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        else:
            cand = best_mat.copy()

        # Greedy optimisation.
        cand, cand_val = greedy_hill_climb(cand, recompute_interval=40)

        # Optional annealing if time permits.
        remaining = time_budget - (time.time() - start_time)
        if remaining > 5.0:
            try:
                A = cand.astype(np.float64)
                invA = np.linalg.inv(A)
                cur_det = np.linalg.det(A)
            except np.linalg.LinAlgError:
                invA = None
                cur_det = np.linalg.det(cand.astype(np.float64))

            anneal_budget = min(remaining, 20.0)
            cand, invA, cand_val = annealing_optimize(
                cand, invA, cur_det,
                start_time=time.time(),
                time_budget=anneal_budget,
                recompute_interval=70,
                temp_start=1.5,
                temp_end=0.001,
            )

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()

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
