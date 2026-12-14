# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n with a large absolute determinant.
    Combines a Paley quadratic‑residue start with a fast greedy local search
    based on the matrix determinant lemma (Sherman‑Morrison updates).
    """
    # ----------------------------------------------------------------------
    # Helper: Paley quadratic‑residue construction (works for prime n≡1 (mod 4))
    # ----------------------------------------------------------------------
    def quadratic_residue_start():
        if n == 29:  # prime and 1 mod 4, the known good case
            qr = { (i * i) % n for i in range(1, n) }   # non‑zero quadratic residues
            mat = np.empty((n, n), dtype=np.float64)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    mat[i, j] = 1.0 if diff in qr else -1.0
            return mat
        # Fallback: random ±1 matrix
        return np.random.choice([-1.0, 1.0], size=(n, n))

    # ----------------------------------------------------------------------
    # Initialise current matrix and its inverse/determinant
    # ----------------------------------------------------------------------
    cur = quadratic_residue_start()
    # Ensure we have a full‑rank matrix; if determinant is zero, perturb a bit.
    det_cur = np.linalg.det(cur)
    if det_cur == 0.0:
        i0, j0 = random.randrange(n), random.randrange(n)
        cur[i0, j0] = -cur[i0, j0]
        det_cur = np.linalg.det(cur)

    inv_cur = np.linalg.inv(cur)

    best = cur.copy()
    best_det = abs(det_cur)

    # ----------------------------------------------------------------------
    # Greedy search parameters
    # ----------------------------------------------------------------------
    start_time = time.time()
    max_seconds = 470.0          # keep below the 500 s hard limit
    eps = 1e-12                  # tolerance for “improvement”
    no_improve = 0
    RESTART_AFTER = 5000        # iterations without improvement before a restart
    flips_since_recalc = 0
    RECALC_EVERY = 200          # recompute inverse from scratch periodically

    while time.time() - start_time < max_seconds:
        # Compute the factor matrix for flipping each entry:
        # factor[i,j] = det(new)/det(old) = 1 - 2 * A[i,j] * inv[j,i]
        factor_mat = 1.0 - 2.0 * cur * inv_cur.T
        abs_factor = np.abs(factor_mat)

        # Locate the best improvement
        max_idx = np.unravel_index(np.argmax(abs_factor), (n, n))
        max_factor = abs_factor[max_idx]

        if max_factor > 1.0 + eps:
            i, j = max_idx
            old_val = cur[i, j]
            factor = factor_mat[i, j]          # may be negative

            # Update determinant
            det_cur *= factor

            # Sherman‑Morrison update for the inverse
            # inv_new = inv + (2*old_val / factor) * outer(inv[:,i], inv[j,:])
            upd = (2.0 * old_val / factor) * np.outer(inv_cur[:, i], inv_cur[j, :])
            inv_cur = inv_cur + upd

            # Apply the sign flip
            cur[i, j] = -old_val

            flips_since_recalc += 1
            # Periodically recompute inverse/det to cure numerical drift
            if flips_since_recalc >= RECALC_EVERY:
                det_cur = np.linalg.det(cur)
                inv_cur = np.linalg.inv(cur)
                flips_since_recalc = 0

            # Record best matrix if improved
            cur_abs_det = abs(det_cur)
            if cur_abs_det > best_det:
                best_det = cur_abs_det
                best = cur.copy()
                no_improve = 0
            else:
                no_improve += 1
        else:
            # No single‑flip improvement available – random perturbation / restart
            no_improve += 1
            if no_improve >= RESTART_AFTER:
                # Perturb the current best and start a new local search
                cur = best.copy()
                # Flip a modest number of random entries (≈5 % of the matrix)
                num_flip = max(1, int(0.05 * n * n))
                for _ in range(num_flip):
                    ii = random.randrange(n)
                    jj = random.randrange(n)
                    cur[ii, jj] = -cur[ii, jj]
                # Re‑initialise determinant and inverse exactly
                det_cur = np.linalg.det(cur)
                inv_cur = np.linalg.inv(cur)
                no_improve = 0
                flips_since_recalc = 0
                continue
            else:
                # Occasionally try a tiny random move to escape shallow plateaus
                if random.random() < 0.02:
                    ii = random.randrange(n)
                    jj = random.randrange(n)
                    old_val = cur[ii, jj]
                    factor = 1.0 - 2.0 * old_val * inv_cur[jj, ii]
                    if factor != 0.0:
                        det_cur *= factor
                        upd = (2.0 * old_val / factor) * np.outer(inv_cur[:, ii], inv_cur[jj, :])
                        inv_cur = inv_cur + upd
                        cur[ii, jj] = -old_val
                        flips_since_recalc += 1
                        if flips_since_recalc >= RECALC_EVERY:
                            det_cur = np.linalg.det(cur)
                            inv_cur = np.linalg.inv(cur)
                            flips_since_recalc = 0

    # ----------------------------------------------------------------------
    # Return the best integer matrix (+1 / -1) found
    # ----------------------------------------------------------------------
    # Ensure exact ±1 entries (floating‑point rounding may produce ±1.0000002)
    best_int = np.where(best > 0, 1, -1).astype(np.int8)
    return best_int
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
