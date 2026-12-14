# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming for a large absolute determinant.
    Uses a greedy determinant‑maximising hill‑climbing approach based on the matrix inverse
    (Sherman‑Morrison updates) and occasional random perturbations.
    """
    # For sizes other than 29 just return a random ±1 matrix.
    if n != 29:
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    rng = np.random.default_rng()
    start_time = time.time()
    # Keep a safety margin below the 500 s evaluation limit.
    max_time = 480.0

    # ------------------------------------------------------------------
    # 1. Initialise a non‑singular random matrix
    # ------------------------------------------------------------------
    while True:
        A = rng.choice([-1, 1], size=(n, n)).astype(int)
        sign, logdet = np.linalg.slogdet(A.astype(float))
        if sign != 0:
            break

    # Compute the inverse and the signed determinant.
    inv = np.linalg.inv(A.astype(float))
    det = sign * math.exp(logdet)   # signed determinant (float)

    # Remember the best matrix seen so far.
    best_A = A.copy()
    best_logabs = logdet if logdet > -np.inf else -1e300

    # ------------------------------------------------------------------
    # 2. Greedy improvement loop (determinant‑maximising hill climbing)
    # ------------------------------------------------------------------
    iter_cnt = 0
    recompute_interval = 80  # recompute the full inverse periodically for stability

    while time.time() - start_time < max_time:
        # Compute the factor by which the determinant would change
        # if a single entry (i,j) were flipped.
        #   factor_ij = 1 - 2 * A[i,j] * inv[j,i]
        factor_mat = 1.0 - 2.0 * (A.astype(float) * inv.T)

        # Determine the best improving flip (if any).
        abs_factor = np.abs(factor_mat)
        improvement = abs_factor - 1.0
        max_impr = improvement.max()

        if max_impr > 1e-12:                     # there exists a beneficial flip
            i, j = np.unravel_index(np.argmax(improvement), (n, n))

            a_old = A[i, j]                       # current entry (+1 / -1)
            delta = -2 * a_old                    # change applied to the entry
            factor_ij = factor_mat[i, j]          # determinant multiplication factor

            # Apply the flip.
            A[i, j] = -a_old

            # Update the determinant (sign is kept inside det).
            det = det * factor_ij

            # Sherman‑Morrison rank‑one update for the inverse:
            #   A'^{-1} = A^{-1} - (delta * col_i * row_j) / factor_ij
            col_i = inv[:, i].copy()
            row_j = inv[j, :].copy()
            inv = inv - (delta * np.outer(col_i, row_j)) / factor_ij

            # Track the best solution encountered.
            cur_logabs = math.log(abs(det))
            if cur_logabs > best_logabs:
                best_logabs = cur_logabs
                best_A = A.copy()

            iter_cnt += 1
            # Periodically recompute the inverse from scratch to avoid drift.
            if iter_cnt % recompute_interval == 0:
                inv = np.linalg.inv(A.astype(float))
                sign, logdet = np.linalg.slogdet(A.astype(float))
                det = sign * math.exp(logdet)

        else:
            # ------------------------------------------------------------------
            # 3. Stuck in a local optimum – perform a small random perturbation.
            # ------------------------------------------------------------------
            # Flip a few random entries, then recompute everything.
            k = random.randint(1, 4)
            for _ in range(k):
                i = random.randrange(n)
                j = random.randrange(n)
                A[i, j] = -A[i, j]

            # Re‑synchronise the inverse and the determinant.
            inv = np.linalg.inv(A.astype(float))
            sign, logdet = np.linalg.slogdet(A.astype(float))
            det = sign * math.exp(logdet)

            # Maybe we have found a new best.
            cur_logabs = math.log(abs(det))
            if cur_logabs > best_logabs:
                best_logabs = cur_logabs
                best_A = A.copy()

    # Return the best matrix discovered during the run.
    return best_A.astype(int)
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
