# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming to maximize |det|.
    Uses a simulated‑annealing search with fast rank‑1 determinant updates
    via Sherman‑Morrison. The algorithm starts from a quadratic‑residue
    matrix (Paley type) when n is prime ≡ 1 (mod 4) and falls back to random
    matrices if necessary.
    """
    # ----------------------------------------------------------------------
    # Helper: quadratic‑residue start (Paley construction) for n prime ≡ 1 (mod 4)
    # ----------------------------------------------------------------------
    def quadratic_residue_start():
        # Works well for n == 29 (prime ≡ 1 mod 4)
        qr = { (i * i) % n for i in range(1, n) }
        mat = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                mat[i, j] = 1 if diff in qr else -1
        return mat

    # ----------------------------------------------------------------------
    # Initialise a non‑singular matrix and its inverse
    # ----------------------------------------------------------------------
    cur_int = None
    inv = None
    cur_logabs = None
    cur_sign = None
    best = None
    best_logabs = -np.inf
    best_sign = 1

    # Try a few starting points; prefer the QR construction.
    for attempt in range(10):
        if attempt == 0:
            candidate = quadratic_residue_start()
        else:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

        cand_f = candidate.astype(np.float64)
        try:
            det = np.linalg.det(cand_f)
            if abs(det) < 1e-12:
                continue
            inv_candidate = np.linalg.inv(cand_f)
        except np.linalg.LinAlgError:
            continue

        # Successful initialisation
        cur_int = candidate.copy()
        inv = inv_candidate
        cur_logabs = np.log(abs(det))
        cur_sign = np.sign(det)
        best = cur_int.copy()
        best_logabs = cur_logabs
        best_sign = cur_sign
        break

    if cur_int is None:
        raise RuntimeError("Failed to obtain an invertible start matrix.")

    # ----------------------------------------------------------------------
    # Simulated‑annealing parameters (time‑based cooling)
    # ----------------------------------------------------------------------
    max_seconds = 495.0                     # stay under the 500 s limit
    start_time = time.time()
    max_temp = 3.0
    min_temp = 1e-4

    def temperature(elapsed):
        """Exponential cooling from max_temp to min_temp."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Restart control
    no_improve_iters = 0
    RESTART_AFTER = 300_000                 # iterations without improvement before restart
    PERTURB_FRACTION = 0.07                 # fraction of entries to flip on restart

    # Periodic re‑orthogonalisation (full inversion) to combat drift
    accepted_flips = 0
    RECOMPUTE_EVERY = 2000                  # recompute full inverse every N accepted flips

    # ----------------------------------------------------------------------
    # Main search loop
    # ----------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break

        T = temperature(elapsed)

        # Random single‑entry proposal
        i = random.randrange(n)
        j = random.randrange(n)
        aij = cur_int[i, j]                  # current ±1 value

        # Sherman‑Morrison denominator (determinant ratio)
        factor = 1.0 - 2.0 * aij * inv[j, i]

        # Reject proposals that would make the matrix singular
        if factor == 0.0:
            no_improve_iters += 1
            continue

        # Log‑determinant update
        new_logabs = cur_logabs + np.log(abs(factor))
        delta_log = new_logabs - cur_logabs

        # Acceptance test (Metropolis)
        accept = False
        if delta_log >= 0:
            accept = True
        else:
            prob = np.exp(delta_log / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            cur_int[i, j] = -aij
            cur_logabs = new_logabs
            cur_sign *= np.sign(factor)

            # Rank‑1 update of the inverse (Sherman‑Morrison)
            # u = -2*aij*e_i, v = e_j, denominator = factor
            # inv_new = inv - (inv*u*v.T*inv) / (1 + v.T*inv*u)
            # Simplified: inv -= (-2*aij/factor) * outer(inv[:, i], inv[j, :])
            col_i = inv[:, i].copy()
            row_j = inv[j, :].copy()
            coeff = (-2.0 * aij) / factor
            inv -= coeff * np.outer(col_i, row_j)

            accepted_flips += 1

            # Update the best solution if improved
            if cur_logabs > best_logabs:
                best_logabs = cur_logabs
                best = cur_int.copy()
                best_sign = cur_sign
                no_improve_iters = 0
            else:
                no_improve_iters += 1

            # Periodically recompute the full inverse to limit numerical drift
            if accepted_flips % RECOMPUTE_EVERY == 0:
                try:
                    inv = np.linalg.inv(cur_int.astype(np.float64))
                except np.linalg.LinAlgError:
                    # If something went wrong, fall back to the best known matrix
                    cur_int = best.copy()
                    cur_logabs = best_logabs
                    cur_sign = best_sign
                    inv = np.linalg.inv(cur_int.astype(np.float64))

        else:
            # Rejection: nothing changes
            no_improve_iters += 1

        # ------------------------------------------------------------------
        # Restart on stagnation to explore a new region of the search space
        # ------------------------------------------------------------------
        if no_improve_iters >= RESTART_AFTER:
            # Start from the current best and perturb it slightly
            cur_int = best.copy()
            cur_logabs = best_logabs
            cur_sign = best_sign

            # Randomly flip a modest fraction of entries
            num_flips = int(PERTURB_FRACTION * n * n)
            for _ in range(num_flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur_int[ii, jj] = -cur_int[ii, jj]

            # Re‑initialise the inverse and log‑determinant after perturbation
            inv = np.linalg.inv(cur_int.astype(np.float64))
            det_perturb = np.linalg.det(cur_int.astype(np.float64))
            cur_logabs = np.log(abs(det_perturb))
            cur_sign = np.sign(det_perturb)

            no_improve_iters = 0
            accepted_flips = 0

    # Return the best matrix found (as int8 with entries ±1)
    return best.astype(np.int8)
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
