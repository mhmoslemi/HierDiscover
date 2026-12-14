# EVOLVE-BLOCK-START
import numpy as np
import random
import math
import time

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for an n×n {+1,-1} matrix with a large absolute determinant.
    The algorithm combines a deterministic hill‑climbing phase that uses a fast
    Sherman‑Morrison update for the matrix inverse with a short simulated‑annealing
    refinement.  Several random restarts are performed until the time budget expires.
    """
    # -------------------------------------------------------------------------
    # Helper functions
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force the first row and first column to be all +1 by flipping rows/columns."""
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    def quadratic_residue_matrix():
        """Paley‑type construction using quadratic residues modulo n."""
        residues = set((i * i) % n for i in range(1, n))
        m = np.empty((n, n), dtype=int)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                m[i, j] = 1 if diff in residues else -1
        return m

    # -------------------------------------------------------------------------
    # Search parameters
    # -------------------------------------------------------------------------
    TIME_LIMIT = 480.0                     # seconds; leave margin for wrapper
    start_time = time.time()

    best_mat = None
    best_abs_det = -1.0

    # -------------------------------------------------------------------------
    # Main loop – random restarts until time runs out
    # -------------------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # --------------------------------------------------------------
        # Initialise a candidate matrix
        # --------------------------------------------------------------
        if random.random() < 0.7:
            mat = normalize(quadratic_residue_matrix())
        else:
            mat = normalize(np.random.choice([-1, 1], size=(n, n)))

        # Compute its determinant and inverse (float64)
        mat_float = mat.astype(float)
        try:
            inv = np.linalg.inv(mat_float)
            signed_det = np.linalg.det(mat_float)
        except np.linalg.LinAlgError:
            continue                      # singular – restart
        abs_det = abs(signed_det)

        # --------------------------------------------------------------
        # Deterministic hill‑climbing phase (fast updates)
        # --------------------------------------------------------------
        MAX_SWEEPS = 15
        for sweep in range(MAX_SWEEPS):
            if time.time() - start_time >= TIME_LIMIT:
                break
            improved_this_sweep = False

            # Random order of interior positions (i>0, j>0)
            interior = [(i, j) for i in range(1, n) for j in range(1, n)]
            random.shuffle(interior)

            for (i, j) in interior:
                if time.time() - start_time >= TIME_LIMIT:
                    break
                m = mat[i, j]
                # Sherman‑Morrison factor r = 1 - 2*m * inv[j,i]
                r = 1.0 - 2.0 * m * inv[j, i]
                if abs(r) <= 1.0:
                    continue    # no improvement
                # Accept the flip
                mat[i, j] = -m
                signed_det *= r
                abs_det = abs(signed_det)

                # Update the inverse via Sherman‑Morrison
                # Denominator is exactly r
                col_i = inv[:, i].copy()
                row_j = inv[j, :].copy()
                inv = inv + (2.0 * m) * np.outer(col_i, row_j) / r
                improved_this_sweep = True

            # Refresh the inverse and determinant from scratch to avoid drift
            if improved_this_sweep:
                mat_float = mat.astype(float)
                inv = np.linalg.inv(mat_float)
                signed_det = np.linalg.det(mat_float)
                abs_det = abs(signed_det)
            else:
                break   # no further improvement in this restart

        # --------------------------------------------------------------
        # Short simulated‑annealing refinement (optional)
        # --------------------------------------------------------------
        SA_ITERS = 2000
        T0 = 1.0
        for it in range(SA_ITERS):
            if time.time() - start_time >= TIME_LIMIT:
                break
            # Linear temperature schedule
            T = T0 * (1.0 - it / SA_ITERS)

            i = random.randrange(1, n)
            j = random.randrange(1, n)
            m = mat[i, j]
            r = 1.0 - 2.0 * m * inv[j, i]
            abs_r = abs(r)

            # Metropolis acceptance on log‑determinant
            if abs_r > 1.0:
                accept = True
            else:
                # log‑ratio = log(|r|) (non‑positive)
                delta_log = math.log(abs_r) if abs_r > 0 else -1e300
                accept = random.random() < math.exp(delta_log / max(T, 1e-12))

            if accept:
                # Apply the flip and update structures
                mat[i, j] = -m
                signed_det *= r
                abs_det = abs(signed_det)
                col_i = inv[:, i].copy()
                row_j = inv[j, :].copy()
                inv = inv + (2.0 * m) * np.outer(col_i, row_j) / r

                if abs_det > best_abs_det:
                    best_abs_det = abs_det
                    best_mat = mat.copy()

                # Occasionally recompute from scratch for stability
                if it % 250 == 0:
                    mat_float = mat.astype(float)
                    inv = np.linalg.inv(mat_float)
                    signed_det = np.linalg.det(mat_float)
                    abs_det = abs(signed_det)

        # --------------------------------------------------------------
        # Record the best matrix found in this restart
        # --------------------------------------------------------------
        if abs_det > best_abs_det:
            best_abs_det = abs_det
            best_mat = mat.copy()

    # Fallback in the unlikely event that nothing was found
    if best_mat is None:
        best_mat = normalize(quadratic_residue_matrix())

    # Final normalisation – guarantees first row/col are all +1
    best_mat = normalize(best_mat)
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
