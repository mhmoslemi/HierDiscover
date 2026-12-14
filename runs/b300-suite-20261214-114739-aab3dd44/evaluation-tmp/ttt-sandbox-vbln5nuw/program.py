# EVOLVE-BLOCK-START
import numpy as np
import itertools
import time
import random
import math

def construct_hadamard_matrix(n=29):
    """
    Constructs an n×n matrix with entries ±1 aiming for a large determinant.
    The method starts from a Sylvester Hadamard matrix of the smallest power
    of two ≥ n, exhaustively searches all principal sub‑matrices of size n,
    and then refines the best candidate with a short simulated‑annealing
    hill‑climb.
    """
    # -------------------------------------------------------------------------
    # Helper: normalise first row/col to +1 (does not affect |det|)
    # -------------------------------------------------------------------------
    def normalize(mat):
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    # -------------------------------------------------------------------------
    # Build Sylvester Hadamard matrix of size k = smallest power of two ≥ n
    # -------------------------------------------------------------------------
    k = 1
    while k < n:
        k <<= 1
    H = np.array([[1]], dtype=int)
    while H.shape[0] < k:
        H = np.block([[H, H], [H, -H]])
    # If the target size already matches a Sylvester order, return it
    if k == n:
        return normalize(H.copy())

    # -------------------------------------------------------------------------
    # Exhaustive search over all principal sub‑matrices of size n
    # -------------------------------------------------------------------------
    indices = range(k)
    H_float = H.astype(float)
    best_det = -1.0
    best_mat = None
    # C(k, n) is modest for (k,n) = (32,29) -> 4960 combos
    for combo in itertools.combinations(indices, n):
        sub_int = H[np.ix_(combo, combo)]
        det_val = abs(np.linalg.det(H_float[np.ix_(combo, combo)]))
        if det_val > best_det:
            best_det = det_val
            best_mat = sub_int.copy()

    # Normalise the starting matrix
    current = normalize(best_mat.copy())
    cur_det = abs(np.linalg.det(current.astype(float)))
    cur_log = math.log(cur_det) if cur_det > 0 else -1e300
    best_mat = current.copy()
    best_det = cur_det
    best_log = cur_log

    # -------------------------------------------------------------------------
    # Simulated‑annealing refinement on the selected sub‑matrix
    # -------------------------------------------------------------------------
    TIME_LIMIT = 470.0  # seconds
    start_time = time.time()
    T0 = 1.0
    ROWCOL_FLIP_PROB = 0.001
    STAGNATION_LIMIT = 20000
    stagnation = 0
    n_range = range(1, n)   # interior indices (skip 0 for normalisation)

    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        # Linear temperature schedule
        fraction = elapsed / TIME_LIMIT
        T = T0 * (1.0 - fraction)

        # occasional row/column sign‑flip move (keeps |det| unchanged)
        if random.random() < ROWCOL_FLIP_PROB:
            i = random.choice(n_range)
            current[i, :] = -current[i, :]
            current[:, i] = -current[:, i]
            # Determinant magnitude unchanged → no recomputation needed
            continue

        # Flip a single interior entry
        i = random.choice(n_range)
        j = random.choice(n_range)
        current[i, j] = -current[i, j]

        new_det = abs(np.linalg.det(current.astype(float)))
        new_log = math.log(new_det) if new_det > 0 else -1e300

        # Metropolis acceptance
        accept = False
        if new_log >= cur_log:
            accept = True
        else:
            prob = math.exp((new_log - cur_log) / max(T, 1e-12))
            if random.random() < prob:
                accept = True

        if accept:
            cur_det = new_det
            cur_log = new_log
            stagnation = 0
            if cur_log > best_log:
                best_log = cur_log
                best_det = cur_det
                best_mat = current.copy()
        else:
            # revert the flip
            current[i, j] = -current[i, j]
            stagnation += 1

        # restart if stuck too long
        if stagnation >= STAGNATION_LIMIT:
            # re‑initialise from the current best and perturb a little
            current = best_mat.copy()
            for _ in range(5):
                ii = random.choice(n_range)
                jj = random.choice(n_range)
                current[ii, jj] = -current[ii, jj]
            cur_det = abs(np.linalg.det(current.astype(float)))
            cur_log = math.log(cur_det) if cur_det > 0 else -1e300
            stagnation = 0

    # Final normalisation (safety)
    best_mat = normalize(best_mat)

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
