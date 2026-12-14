# EVOLVE-BLOCK-START
"""Optimized simulated‑annealing search for a large‑determinant ±1 matrix (n=29)."""

import numpy as np, math, time

def construct_hadamard_matrix(n=29):
    """
    Return an n×n matrix with entries ±1 whose absolute determinant is heuristically large.
    For n=29 a simulated‑annealing local search is performed starting from a good
    circulant seed (Legendre‑symbol construction). The search is time‑limited to
    stay well within the 500 s evaluator bound.
    """
    # Simple fallback for sizes other than 29.
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(int)

    size = n
    rng = np.random.default_rng(int(time.time() * 1000) & 0xffffffff)

    # ------------------------------------------------------------
    # Initial matrix: circulant construction based on quadratic residues.
    # ------------------------------------------------------------
    residues = {(i*i) % size for i in range(1, size)}
    first_row = np.empty(size, dtype=int)
    first_row[0] = 1
    for i in range(1, size):
        first_row[i] = 1 if i in residues else -1

    H = np.empty((size, size), dtype=int)
    for i in range(size):
        H[i] = np.roll(first_row, i)

    # ------------------------------------------------------------
    # Helper to compute log|det| (fast, robust).
    # ------------------------------------------------------------
    def logabsdet(mat):
        # Use slogdet for numeric stability; return -inf if singular.
        sign, ldet = np.linalg.slogdet(mat.astype(np.float64))
        if sign == 0:
            return -np.inf
        return ldet

    cur_mat = H.copy()
    cur_logdet = logabsdet(cur_mat)
    best_mat = cur_mat.copy()
    best_logdet = cur_logdet

    start_time = time.time()
    TIME_LIMIT = 470.0          # seconds, a bit under the hard limit
    # Simulated‑annealing schedule parameters
    MAX_ITERS = 10_000_000      # generous upper bound; will stop early by TIME_LIMIT
    T_INITIAL = 1.0

    # Periodically perform a small random perturbation to escape plateaus.
    PERTURB_INTERVAL = 300_000
    PERTURB_SIZE = max(1, int(math.sqrt(size)))   # number of random flips

    for it in range(1, MAX_ITERS + 1):
        # ---- Time guard ----
        if time.time() - start_time > TIME_LIMIT:
            break

        # ---- Perturbation (restart) step ----
        if it % PERTURB_INTERVAL == 0:
            # Re‑initialise from the best solution seen so far.
            cur_mat = best_mat.copy()
            # Apply a few random sign flips.
            for _ in range(PERTURB_SIZE):
                r = rng.integers(0, size)
                c = rng.integers(0, size)
                cur_mat[r, c] = -cur_mat[r, c]
            cur_logdet = logabsdet(cur_mat)
            # If this perturbation already improves the global best, record it.
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best_mat = cur_mat.copy()
            continue

        # ---- Propose a single entry flip ----
        r = rng.integers(0, size)
        c = rng.integers(0, size)
        cur_mat[r, c] = -cur_mat[r, c]   # flip sign
        new_logdet = logabsdet(cur_mat)

        # ---- Acceptance rule (simulated annealing) ----
        accept = False
        if new_logdet >= cur_logdet:
            accept = True
        else:
            # Linear cooling schedule.
            T = T_INITIAL * max(0.0, 1.0 - it / MAX_ITERS)
            if T > 0.0:
                # Compute Metropolis probability.
                prob = math.exp((new_logdet - cur_logdet) / T)
                if rng.random() < prob:
                    accept = True

        if accept:
            cur_logdet = new_logdet
            # Record as new global best if better.
            if new_logdet > best_logdet:
                best_logdet = new_logdet
                best_mat = cur_mat.copy()
        else:
            # Revert the flip.
            cur_mat[r, c] = -cur_mat[r, c]

    # Return the best matrix encountered.
    return best_mat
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
