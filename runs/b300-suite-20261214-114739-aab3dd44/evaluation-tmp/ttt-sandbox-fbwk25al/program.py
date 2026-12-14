# EVOLVE-BLOCK-START
"""Search for a ±1 matrix of order 29 with large determinant using a sub‑matrix of a large Hadamard matrix and simulated annealing."""

import numpy as np
import random
import time


def construct_hadamard_matrix(n=29):
    """Return an n×n matrix with entries ±1 aiming for a large absolute determinant.

    The implementation is specialised for n=29 (the evaluation size). For any
    other dimension a simple random ±1 matrix is produced.
    """
    # Fallback for unexpected sizes
    if n != 29:
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # ----------------------------------------------------------------------
    # 1. Build a large Sylvester‑type Hadamard matrix (order 64 = 2**6)
    # ----------------------------------------------------------------------
    def hadamard_pow2(k):
        """Sylvester construction of a 2**k Hadamard matrix."""
        H = np.array([[1]], dtype=int)
        for _ in range(k):
            H = np.block([[H, H], [H, -H]])
        return H

    H_big = hadamard_pow2(6)                # 64 × 64 matrix
    big_size = H_big.shape[0]               # = 64

    # ----------------------------------------------------------------------
    # 2. Helper to obtain log‑absolute determinant (‑inf when singular)
    # ----------------------------------------------------------------------
    def logabs_det(mat):
        sign, logdet = np.linalg.slogdet(mat.astype(float))
        return -np.inf if sign == 0 else logdet

    # ----------------------------------------------------------------------
    # 3. Initialise a random 29×29 sub‑matrix of H_big (try to avoid singular)
    # ----------------------------------------------------------------------
    rows = random.sample(range(big_size), n)
    cols = random.sample(range(big_size), n)
    cur_mat = H_big[np.ix_(rows, cols)]
    cur_logdet = logabs_det(cur_mat)

    # Occasionally the random pick may be singular; retry a few times.
    attempts = 0
    while cur_logdet == -np.inf and attempts < 10:
        rows = random.sample(range(big_size), n)
        cols = random.sample(range(big_size), n)
        cur_mat = H_big[np.ix_(rows, cols)]
        cur_logdet = logabs_det(cur_mat)
        attempts += 1

    best_mat = cur_mat.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # 4. Simulated‑annealing / hill‑climbing loop (time‑bounded)
    # ----------------------------------------------------------------------
    start_time = time.time()
    max_time = 470.0                     # keep a safety margin for the wrapper
    iter_count = 0

    # Simple exponential cooling schedule parameters
    T0 = 1.0
    cooling_rate = 5e-4

    while time.time() - start_time < max_time:
        iter_count += 1
        move_type = random.random()

        # --------------------------------------------------------------
        # 4.1 Swap a row index with a previously unused index (≈55 %)
        # --------------------------------------------------------------
        if move_type < 0.55:
            i = random.randrange(n)
            old_row = rows[i]
            new_row = random.randrange(big_size)
            while new_row in rows:
                new_row = random.randrange(big_size)

            rows[i] = new_row
            candidate = H_big[np.ix_(rows, cols)]
            cand_log = logabs_det(candidate)

            # Simulated‑annealing acceptance test
            accept = False
            if cand_log >= cur_logdet:
                accept = True
            else:
                T = T0 / (1.0 + cooling_rate * iter_count)
                if random.random() < np.exp((cand_log - cur_logdet) / (T + 1e-12)):
                    accept = True

            if accept:
                cur_mat = candidate
                cur_logdet = cand_log
                if cand_log > best_logdet:
                    best_logdet = cand_log
                    best_mat = candidate.copy()
            else:
                rows[i] = old_row

        # --------------------------------------------------------------
        # 4.2 Swap a column index with a previously unused index (≈35 %)
        # --------------------------------------------------------------
        elif move_type < 0.9:
            j = random.randrange(n)
            old_col = cols[j]
            new_col = random.randrange(big_size)
            while new_col in cols:
                new_col = random.randrange(big_size)

            cols[j] = new_col
            candidate = H_big[np.ix_(rows, cols)]
            cand_log = logabs_det(candidate)

            accept = False
            if cand_log >= cur_logdet:
                accept = True
            else:
                T = T0 / (1.0 + cooling_rate * iter_count)
                if random.random() < np.exp((cand_log - cur_logdet) / (T + 1e-12)):
                    accept = True

            if accept:
                cur_mat = candidate
                cur_logdet = cand_log
                if cand_log > best_logdet:
                    best_logdet = cand_log
                    best_mat = candidate.copy()
            else:
                cols[j] = old_col

        # --------------------------------------------------------------
        # 4.3 Flip a single entry inside the current matrix (≈10 %)
        # --------------------------------------------------------------
        else:
            i = random.randrange(n)
            j = random.randrange(n)

            cur_mat[i, j] = -cur_mat[i, j]          # in‑place sign flip
            cand_log = logabs_det(cur_mat)

            accept = False
            if cand_log >= cur_logdet:
                accept = True
            else:
                T = T0 / (1.0 + cooling_rate * iter_count)
                if random.random() < np.exp((cand_log - cur_logdet) / (T + 1e-12)):
                    accept = True

            if accept:
                cur_logdet = cand_log
                if cand_log > best_logdet:
                    best_logdet = cand_log
                    best_mat = cur_mat.copy()
            else:
                # revert the flip
                cur_mat[i, j] = -cur_mat[i, j]

        # --------------------------------------------------------------
        # 4.4 Periodic random restart to escape deep plateaus
        # --------------------------------------------------------------
        if iter_count % 50000 == 0:
            rows = random.sample(range(big_size), n)
            cols = random.sample(range(big_size), n)
            cur_mat = H_big[np.ix_(rows, cols)]
            cur_logdet = logabs_det(cur_mat)

    # Return the best matrix discovered (entries are still ±1 integers)
    return best_mat.astype(int)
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
