# EVOLVE-BLOCK-START
"""Construct a ±1 matrix of order 29 with a large determinant using fast
determinant updates (Sherman‑Morrison) and simulated annealing."""

import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """Return an n×n matrix with entries ±1 aiming for a large |det|.

    This implementation is tuned for n=29 (the only size used in evaluation).
    It starts from a quadratic‑residue matrix and then performs a
    time‑bounded simulated‑annealing search where the determinant is updated
    efficiently with a Sherman‑Morrison rank‑one update.
    """
    if n != 29:
        # Fallback random matrix for other sizes.
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # ------------------------------------------------------------------
    # 1. Structured starting point – quadratic‑residue matrix
    # ------------------------------------------------------------------
    def quadratic_residue_matrix(size):
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=np.float64)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1.0 if diff in residues else -1.0
        return mat

    # Initialise a non‑singular matrix (fallback to random if necessary)
    while True:
        cur = quadratic_residue_matrix(n)
        try:
            inv = np.linalg.inv(cur)
            sign, logabs = np.linalg.slogdet(cur)
            if sign != 0:
                break
        except np.linalg.LinAlgError:
            pass
        # If the quadratic‑residue matrix was singular, use a random start.
        cur = np.random.choice([-1.0, 1.0], size=(n, n))
        try:
            inv = np.linalg.inv(cur)
            sign, logabs = np.linalg.slogdet(cur)
            if sign != 0:
                break
        except np.linalg.LinAlgError:
            pass

    cur_logabs = logabs          # log|det(cur)|
    best_logabs = cur_logabs
    best_matrix = cur.copy()

    # ------------------------------------------------------------------
    # 2. Simulated‑annealing search with fast updates
    # ------------------------------------------------------------------
    start_time = time.time()
    max_time = 495.0            # safety margin before the 500 s limit
    max_T = 1.0                 # initial temperature
    min_T = 0.001               # final temperature
    iter_count = 0
    last_improvement = 0        # iteration index of the last improvement

    # Helper to recompute the full inverse and log‑determinant (used periodically)
    def recompute_state(matrix):
        """Return (inverse, log|det|) for the given matrix."""
        inv_mat = np.linalg.inv(matrix)
        _, lg = np.linalg.slogdet(matrix)
        return inv_mat, lg

    # Main loop
    while True:
        # ---- time check -------------------------------------------------
        elapsed = time.time() - start_time
        if elapsed >= max_time:
            break

        iter_count += 1

        # ---- propose a single entry flip --------------------------------
        i = random.randrange(n)
        j = random.randrange(n)
        aij = cur[i, j]                     # ±1.0
        delta = -2.0 * aij                   # change needed to flip the sign
        inv_ji = inv[j, i]
        factor = 1.0 + delta * inv_ji        # determinant multiplier

        # Skip singular updates
        if abs(factor) < 1e-12:
            continue

        new_logabs = cur_logabs + math.log(abs(factor))

        # ---- acceptance test (simulated annealing) --------------------
        T = max_T * (1.0 - elapsed / max_time) + min_T
        accept = False
        if new_logabs > cur_logabs:
            accept = True
        else:
            prob = math.exp((new_logabs - cur_logabs) / T)
            if random.random() < prob:
                accept = True

        if accept:
            # ---- apply the flip -----------------------------------------
            cur[i, j] = -aij
            cur_logabs = new_logabs

            # Sherman‑Morrison inverse update
            #   B = A + delta * e_i e_j^T
            #   B⁻¹ = A⁻¹ – (delta / factor) * (A⁻¹ e_i) (e_j^T A⁻¹)
            outer = np.outer(inv[:, i], inv[j, :])          # shape (n,n)
            inv = inv - (delta * outer) / factor

            # ---- keep the best matrix ------------------------------------
            if cur_logabs > best_logabs:
                best_logabs = cur_logabs
                best_matrix = cur.copy()
                last_improvement = iter_count

        # ---- periodic full recomputation to curb numerical drift -------
        if iter_count % 3000 == 0:
            try:
                inv, cur_logabs = recompute_state(cur)
            except np.linalg.LinAlgError:
                # catastrophic numerical issue – re‑initialise from best
                cur = best_matrix.copy()
                inv, cur_logabs = recompute_state(cur)

        # ---- occasional diversification (restart) ----------------------
        if iter_count - last_improvement > 200_000:
            # Restart from the current best with random row/column sign flips
            cur = best_matrix.copy()
            # Random row sign flips
            row_signs = np.random.choice([-1.0, 1.0], size=n)
            cur = cur * row_signs[:, None]
            # Random column sign flips
            col_signs = np.random.choice([-1.0, 1.0], size=n)
            cur = cur * col_signs[None, :]
            inv, cur_logabs = recompute_state(cur)
            last_improvement = iter_count

    # ------------------------------------------------------------------
    # 3. Return the best discovered matrix (as integer ±1)
    # ------------------------------------------------------------------
    return best_matrix.astype(int)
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
