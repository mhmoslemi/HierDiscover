# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of a ±1 matrix of order n (here 29) with a large
    absolute determinant.  The algorithm uses a greedy steepest‑ascent
    hill‑climber driven by exact determinant‑ratio updates via the
    Sherman‑Morrison formula, combined with many random restarts.
    """
    # -------------------------------------------------------------------------
    # Helper utilities
    # -------------------------------------------------------------------------
    def normalize(mat):
        """Force first row and column to +1 by flipping whole rows/columns."""
        # Flip rows (i>0) whose first column entry is -1
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        # Flip columns (j>0) whose first row entry is -1
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        # Ensure (0,0) is +1
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    def quadratic_residue_matrix(size):
        """Paley‑type construction using quadratic residues modulo `size`."""
        residues = { (i * i) % size for i in range(1, size) }
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # -------------------------------------------------------------------------
    # Global search parameters
    # -------------------------------------------------------------------------
    TIME_LIMIT = 480.0                     # seconds (stay safely below 500 s)
    start_time = time.time()
    best_mat = None
    best_logdet = -float('inf')

    # Pre‑compute a logarithmic bound (Barba bound) for early exit
    # Barba: |det| ≤ n^{(n-1)/2} * (n-1)^{1/2}
    log_bound = ((n - 1) / 2.0) * math.log(n) + 0.5 * math.log(n - 1)

    # -------------------------------------------------------------------------
    # Core hill‑climbing routine
    # -------------------------------------------------------------------------
    def hill_climb(init_mat):
        """
        Perform greedy ascent on the log‑determinant using exact Sherman‑Morrison
        updates for a single entry flip. Returns the locally optimal matrix and
        its log‑determinant.
        """
        mat = normalize(init_mat.copy())
        # Ensure dtype is int for entry flips
        mat = mat.astype(int)

        # Compute initial inverse and log‑determinant
        M = mat.astype(float)
        inv = np.linalg.inv(M)
        sign, logdet = np.linalg.slogdet(M)
        cur_log = logdet if sign > 0 else -float('inf')

        flip_counter = 0
        # Main ascent loop
        while True:
            # Extract interior sub‑matrices (indices 1..n-1)
            a = mat[1:, 1:]                # ±1 entries
            inv_sub = inv[1:, 1:]           # corresponding inverse elements

            # Determinant‑ratio factor for flipping each interior entry:
            #   factor = 1 - 2 * a_ij * inv_{j,i}
            factor = 1.0 - 2.0 * a * inv_sub
            abs_factor = np.abs(factor)

            # Positive improvement means |factor| > 1
            improvement_mask = abs_factor > (1.0 + 1e-12)
            if not np.any(improvement_mask):
                # No single‑flip improvement left – local optimum reached
                break

            # Compute improvement magnitude (log of absolute factor)
            log_improve = np.full_like(abs_factor, -np.inf, dtype=float)
            log_improve[improvement_mask] = np.log(abs_factor[improvement_mask])

            # Choose the flip giving the largest increase
            i_rel, j_rel = np.unravel_index(np.argmax(log_improve), log_improve.shape)
            i = i_rel + 1        # map back to full matrix index
            j = j_rel + 1

            # Current entry and its determinant‑ratio factor
            a_ij = mat[i, j]                     # currently ±1
            factor_ij = 1.0 - 2.0 * a_ij * inv[j, i]

            # Update log‑determinant (add log|factor|)
            cur_log += math.log(abs(factor_ij))

            # Flip the entry
            mat[i, j] = -a_ij

            # Sherman‑Morrison rank‑1 update of the inverse
            #   inv' = inv + (2*a_ij) * (col_i ⊗ row_j) / factor_ij
            col_i = inv[:, i]                     # column i of current inverse
            row_j = inv[j, :]                     # row j of current inverse
            inv = inv + (2.0 * a_ij) * np.outer(col_i, row_j) / factor_ij

            flip_counter += 1

            # Periodically refresh the inverse to control numerical drift
            if flip_counter % 50 == 0:
                M = mat.astype(float)
                inv = np.linalg.inv(M)
                sign, logdet = np.linalg.slogdet(M)
                cur_log = logdet if sign > 0 else -float('inf')

        return mat, cur_log

    # -------------------------------------------------------------------------
    # Random‑restart search loop
    # -------------------------------------------------------------------------
    attempt = 0
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_LIMIT:
            break

        # Choose a starting point: the structured QR matrix for the first try,
        # random ±1 matrices thereafter.
        if attempt == 0:
            start_mat = quadratic_residue_matrix(n)
        else:
            start_mat = np.random.choice([-1, 1], size=(n, n))
        # Normalise the start matrix (first row/col → +1)
        start_mat = normalize(start_mat)

        # Run greedy hill‑climber
        local_mat, local_log = hill_climb(start_mat)

        # Keep the best solution seen so far
        if local_log > best_logdet:
            best_logdet = local_log
            best_mat = local_mat.copy()

            # Early exit if we are within 0.99 of the theoretical bound
            if best_logdet / log_bound > 0.99:
                break

        attempt += 1

    # Defensive fallback (should never trigger)
    if best_mat is None:
        best_mat = normalize(quadratic_residue_matrix(n))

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
