# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 that seeks to maximise the absolute
    determinant. The algorithm starts from a Legendre‑symbol based matrix (a
    well‑known good initialisation for prime orders) and performs a steepest‑ascent
    local search using the matrix‑inverse update formula (Sherman‑Morrison). When
    no single‑entry flip can improve the determinant, a small random perturbation
    is applied and the search continues. The best matrix encountered during the
    470 s time budget is returned.
    """
    # ----- Helper functions -------------------------------------------------
    def legendre_initial(k):
        """Quadratic‑residue construction for a prime order k (here k=29)."""
        residues = set(pow(i, 2, k) for i in range(1, k))
        mat = np.empty((k, k), dtype=int)
        for i in range(k):
            for j in range(k):
                if i == j:
                    mat[i, j] = 1
                else:
                    diff = (i - j) % k
                    mat[i, j] = 1 if diff in residues else -1
        return mat

    def random_initial(k):
        """Random ±1 matrix."""
        return np.where(np.random.rand(k, k) < 0.5, 1, -1).astype(int)

    # ----- Main optimisation loop -------------------------------------------
    start_time = time.time()
    TIME_LIMIT = 470.0   # seconds (a bit under the evaluator limit)

    best_mat = None
    best_logdet = -np.inf

    # We'll try a few different seeds (Legendre first, then random restarts)
    seed_counter = 0
    while time.time() - start_time < TIME_LIMIT:
        # initialise matrix
        if seed_counter == 0:
            A = legendre_initial(n)
        else:
            # deterministic but varied random seed
            np.random.seed(seed_counter)
            A = random_initial(n)

        # Ensure the matrix is invertible; if singular, skip this start.
        try:
            invA = np.linalg.inv(A.astype(float))
            sign, cur_logdet = np.linalg.slogdet(A.astype(float))
            if sign == 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            seed_counter += 1
            continue

        # Record the start matrix as a candidate
        if cur_logdet > best_logdet:
            best_logdet = cur_logdet
            best_mat = A.copy()

        flips_since_reinv = 0

        # ----- Local ascent -------------------------------------------------
        while time.time() - start_time < TIME_LIMIT:
            # Compute improvement factor for flipping each entry
            # factor_ij = 1 - 2 * A_ij * (A^{-1})_{j,i}
            factor = 1.0 - 2.0 * A * invA.T

            # Compute log‑absolute improvement; improvement iff |factor|>1
            abs_factor = np.abs(factor)
            with np.errstate(divide='ignore'):
                improve_log = np.log(abs_factor)

            # Mask entries that actually improve the determinant
            improve_log_masked = np.where(improve_log > 0.0, improve_log, -np.inf)

            # Find the best improving flip
            max_improve = improve_log_masked.max()
            if max_improve == -np.inf:
                # No single‑flip improvement found – perform a random perturbation
                # (flip a handful of entries) and recompute the inverse from scratch.
                for _ in range(5):
                    i = random.randrange(n)
                    j = random.randrange(n)
                    A[i, j] = -A[i, j]
                try:
                    invA = np.linalg.inv(A.astype(float))
                    sign, cur_logdet = np.linalg.slogdet(A.astype(float))
                    if sign == 0:
                        # singular after perturbation, restart with a fresh seed
                        break
                except np.linalg.LinAlgError:
                    # singular, abort this seed
                    break
                flips_since_reinv = 0
                continue

            # Retrieve coordinates of the best flip
            i_best, j_best = np.unravel_index(np.argmax(improve_log_masked), (n, n))

            # Apply the flip
            old_val = A[i_best, j_best]
            A[i_best, j_best] = -old_val

            # Update log‑determinant using the improvement factor
            cur_logdet += max_improve

            # Update inverse with the Sherman‑Morrison formula
            # Δ = -2*old_val * e_i e_j^T
            denom = factor[i_best, j_best]               # = 1 - 2*old_val*invA[j,i]
            col_i = invA[:, i_best].copy()
            row_j = invA[j_best, :].copy()
            invA = invA - ((-2.0 * old_val) * np.outer(col_i, row_j)) / denom

            flips_since_reinv += 1

            # Occasionally recompute the inverse to curb numerical drift
            if flips_since_reinv >= 500:
                invA = np.linalg.inv(A.astype(float))
                flips_since_reinv = 0

            # Track the best matrix seen so far
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best_mat = A.copy()

        seed_counter += 1

    # In the unlikely event that no matrix was found, fall back to a random one
    if best_mat is None:
        best_mat = random_initial(n)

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
