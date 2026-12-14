# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming to maximize |det|.
    The method:
      1. Initialise with a Paley‑type quadratic‑residue matrix for n=29
         (or a random matrix for other sizes).
      2. Run a greedy local search that repeatedly flips the single entry
         giving the largest increase in absolute determinant.
         Determinant updates use the matrix‑determinant lemma, i.e. a rank‑1
         update, together with the Sherman‑Morrison formula to keep the matrix
         inverse up‑to‑date (O(n²) per flip).
      3. Occasionally recompute the inverse from scratch to curb numerical
         drift and to obtain the exact log‑determinant.
      4. Perform many random‑restart trials within the time budget and keep
         the best matrix found.
    Returns
    -------
    np.ndarray
        An (n, n) array of dtype int8 whose entries are +1 or –1.
    """
    # ----------------------------------------------------------------------
    # Helper: Paley construction for prime n ≡ 1 (mod 4) – works for n=29
    # ----------------------------------------------------------------------
    def paley_start():
        if n == 29:
            # Set of non‑zero quadratic residues mod n
            residues = { (i * i) % n for i in range(1, n) }
            mat = np.empty((n, n), dtype=np.int8)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    mat[i, j] = 1 if diff in residues else -1
            return mat
        # Fallback: completely random ±1 matrix
        return np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # Greedy optimiser using the determinant lemma + Sherman‑Morrison
    # ----------------------------------------------------------------------
    def greedy_optimize(A):
        """
        Starting from matrix A (int8, entries ±1) perform greedy single‑entry
        flips that strictly increase |det|. The routine returns the improved
        matrix together with the (exact) log‑absolute‑determinant.
        """
        # Work with float copy for linear‑algebra operations
        A_float = A.astype(float)

        # Initial determinant
        sign, logdet = np.linalg.slogdet(A_float)
        if sign == 0:
            # Singular start – treat as worst possible
            return A, -np.inf

        # Initial inverse
        inv = np.linalg.inv(A_float)

        flips_since_recalc = 0
        eps = 1e-12

        while True:
            # Compute the improvement factor for every entry:
            # f_ij = 1 - 2 * a_ij * inv[j,i]
            # Use transposed inverse for direct indexing
            inv_T = inv.T
            f = 1.0 - 2.0 * A.astype(float) * inv_T
            abs_f = np.abs(f)

            # Identify the best improving flip
            max_idx = np.unravel_index(np.argmax(abs_f), abs_f.shape)
            max_factor = abs_f[max_idx]

            # If no flip yields a strict increase, stop
            if max_factor <= 1.0 + eps:
                break

            i, j = max_idx
            a_old = float(A[i, j])          # current value (+1 or -1)

            # Update the log‑determinant
            logdet += np.log(max_factor)

            # Flip the entry
            A[i, j] = -A[i, j]

            # Sherman‑Morrison update of the inverse
            # denom = f_ij (the factor we just used)
            denom = f[i, j]

            # Columns / rows of the old inverse
            col_i = inv[:, i].copy()          # column i
            row_j = inv[j, :].copy()          # row    j

            # u = -2 * a_old * e_i  --> inv_u = A^{-1} u = -2 * a_old * col_i
            inv_u = -2.0 * a_old * col_i

            # inv ← inv - (inv_u * row_j) / denom
            inv -= np.outer(inv_u, row_j) / denom

            flips_since_recalc += 1
            # Re‑compute inverse (and logdet) periodically to avoid drift
            if flips_since_recalc % 100 == 0:
                A_float = A.astype(float)
                inv = np.linalg.inv(A_float)
                sign, logdet = np.linalg.slogdet(A_float)
                if sign == 0:
                    logdet = -np.inf

        return A, logdet

    # ----------------------------------------------------------------------
    # Main optimisation loop with random restarts
    # ----------------------------------------------------------------------
    best_mat = None
    best_logdet = -np.inf

    start_time = time.time()
    max_seconds = 470.0          # leave a safety margin for the harness

    # First trial: deterministic Paley start
    cur_mat = paley_start()
    cur_mat, cur_logdet = greedy_optimize(cur_mat.copy())
    if cur_logdet > best_logdet:
        best_mat, best_logdet = cur_mat.copy(), cur_logdet

    # Subsequent random‑restart trials
    while time.time() - start_time < max_seconds:
        # Initialise a new candidate
        if best_mat is not None and random.random() < 0.7:
            # Perturb the current best slightly (5 % of entries)
            cur_mat = best_mat.copy()
            num_flips = max(1, int(0.05 * n * n))
            for _ in range(num_flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
        else:
            # Fresh random matrix
            cur_mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

        # Greedy improvement
        cur_mat, cur_logdet = greedy_optimize(cur_mat.copy())

        # Keep the best result seen so far
        if cur_logdet > best_logdet:
            best_mat, best_logdet = cur_mat.copy(), cur_logdet

    # ----------------------------------------------------------------------
    # Return the best matrix found (as int8 of ±1)
    # ----------------------------------------------------------------------
    result = best_mat.astype(np.int8)
    # Defensive: ensure no zeros (should never happen)
    result[result == 0] = 1
    return result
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
