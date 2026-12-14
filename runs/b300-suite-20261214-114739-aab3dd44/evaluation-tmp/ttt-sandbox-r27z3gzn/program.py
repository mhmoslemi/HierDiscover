# EVOLVE-BLOCK-START
"""Greedy hill climbing algorithm using Sherman‑Morrison updates to maximise |det| for n=29."""

import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """Construct an n×n matrix with entries ±1 aiming for a large absolute determinant.
    The algorithm uses a greedy sign‑flip search based on the exact determinant change
    given by a rank‑1 update (Sherman‑Morrison). It restarts repeatedly until the
    time budget expires and returns the best matrix found.
    """
    # Simple fallback for sizes other than 29
    if n != 29:
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    max_total_time = 470.0          # seconds – keep some margin for the wrapper
    epsilon = 1e-12
    start_time = time.time()

    best_mat = None
    best_logdet = -np.inf
    shape = (n, n)

    while time.time() - start_time < max_total_time:
        # ---- Random initial matrix ----
        A = np.random.choice([-1, 1], size=shape).astype(np.int64)
        Af = A.astype(np.float64)

        # Ensure the matrix is invertible; otherwise restart
        sign, logdet = np.linalg.slogdet(Af)
        if sign == 0:
            continue

        # Compute the initial inverse
        try:
            Ainv = np.linalg.inv(Af)
        except np.linalg.LinAlgError:
            continue

        # Greedy improvement loop
        improved = True
        while improved and time.time() - start_time < max_total_time:
            # Factor for flipping each entry: factor_ij = 1 - 2 * A_ij * (Ainv)_{j,i}
            factor_mat = 1.0 - 2.0 * A * Ainv.T   # shape (n, n)
            improvement = np.abs(factor_mat) - 1.0
            idx_flat = np.argmax(improvement)
            i, j = divmod(idx_flat, n)
            max_impr = improvement[i, j]

            if max_impr > epsilon:
                old_val = A[i, j]
                factor = factor_mat[i, j]      # = 1 - 2*old_val*Ainv[j,i]

                # Apply the sign flip
                A[i, j] = -old_val
                # Update the log‑determinant
                logdet += np.log(abs(factor))

                # Sherman‑Morrison update of the inverse:
                # A' = A - 2*old_val * e_i e_j^T
                if abs(factor) < 1e-15:
                    # Numerically unstable step – abandon this hill‑climb
                    improved = False
                    break
                col_i = Ainv[:, i].copy()
                row_j = Ainv[j, :].copy()
                # Ainv_new = Ainv - (Ainv @ u @ v^T @ Ainv) / factor,
                # where u = -2*old_val*e_i, v = e_j.
                Ainv -= ((-2.0 * old_val) / factor) * np.outer(col_i, row_j)
                # Continue searching
                continue
            else:
                improved = False

        # Record the best matrix discovered so far
        if logdet > best_logdet:
            best_logdet = logdet
            best_mat = A.copy()

    # If nothing succeeded (extremely unlikely), fall back to a random matrix
    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=shape).astype(int)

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
