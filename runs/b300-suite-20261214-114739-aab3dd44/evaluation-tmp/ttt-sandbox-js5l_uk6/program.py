# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    The algorithm starts from a Paley quadratic‑residue matrix (when n=29) and
    performs a fast simulated‑annealing / hill‑climbing optimisation.
    Determinant changes are evaluated using the Sherman‑Morrison rank‑1 update,
    which allows O(1) evaluation of the new determinant magnitude and an
    O(n²) update of the matrix inverse after an accepted flip.
    """
    # ----------------------------------------------------------------------
    # Helper: quadratic‑residue start (Paley construction) for n=29
    # ----------------------------------------------------------------------
    def quadratic_residue_start():
        # Works well for prime n ≡ 1 (mod 4); otherwise fall back to a random start.
        if n == 29:
            qr = { (i * i) % n for i in range(1, n) }   # non‑zero quadratic residues
            mat = np.empty((n, n), dtype=np.int8)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    mat[i, j] = 1 if diff in qr else -1
            return mat
        else:
            # Random ±1 start
            return np.random.choice(np.array([-1, 1], dtype=np.int8), size=(n, n))

    # ----------------------------------------------------------------------
    # Initialise matrix, its float copy, inverse and log‑determinant
    # ----------------------------------------------------------------------
    cur = quadratic_residue_start().astype(np.int8)
    cur_f = cur.astype(np.float64)
    inv = np.linalg.inv(cur_f)                     # inverse of current matrix
    sign, cur_logdet = np.linalg.slogdet(cur_f)    # log‑determinant (absolute)
    if sign == 0:
        cur_logdet = -np.inf

    best = cur.copy()
    best_inv = inv.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # Simulated‑annealing parameters
    # ----------------------------------------------------------------------
    max_seconds = 480.0                # keep safely under the 500 s limit
    start_time = time.time()
    max_temp = 2.0
    min_temp = 1e-5

    def temperature(elapsed):
        """Exponential cooling from max_temp down to min_temp."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Restart control
    no_improve_iters = 0
    RESTART_AFTER = 200_000            # iterations without improvement before restart
    PERTURB_FRACTION = 0.04            # fraction of entries to flip on restart

    iteration = 0

    # ----------------------------------------------------------------------
    # Main simulated‑annealing loop
    # ----------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break

        iteration += 1
        T = temperature(elapsed)

        # --------------------------------------------------------------
        # Propose a single‑entry sign flip (rank‑1 update)
        # --------------------------------------------------------------
        i = random.randrange(n)
        j = random.randrange(n)

        aij = cur[i, j]
        delta = -2 * aij                     # change applied to the (i,j) entry
        factor = 1.0 + delta * inv[j, i]     # Sherman‑Morrison factor

        # If factor is zero the matrix would become singular – reject immediately
        if factor == 0.0:
            no_improve_iters += 1
            continue

        new_logdet = cur_logdet + math.log(abs(factor))

        # Metropolis acceptance test
        accept = False
        if new_logdet >= cur_logdet:
            accept = True
        else:
            prob = math.exp((new_logdet - cur_logdet) / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            cur[i, j] = -aij
            cur_f[i, j] = -aij

            # Update the inverse via Sherman‑Morrison
            col_i = inv[:, i].copy()
            row_j = inv[j, :].copy()
            inv -= (delta * np.outer(col_i, row_j)) / factor

            cur_logdet = new_logdet

            # Record global best
            if cur_logdet > best_logdet:
                best = cur.copy()
                best_inv = inv.copy()
                best_logdet = cur_logdet
                no_improve_iters = 0
            else:
                no_improve_iters += 1
        else:
            # Rejection – nothing changes
            no_improve_iters += 1

        # --------------------------------------------------------------
        # Occasionally perform a cheap greedy sweep (local hill‑climb)
        # --------------------------------------------------------------
        if iteration % 3000 == 0:
            # Up to a few passes of deterministic improvement
            passes = 0
            improved = True
            while improved and passes < 3:
                improved = False
                passes += 1
                idxs = [(r, c) for r in range(n) for c in range(n)]
                random.shuffle(idxs)
                for (r, c) in idxs:
                    aij = cur[r, c]
                    delta = -2 * aij
                    factor = 1.0 + delta * inv[c, r]
                    if factor == 0.0:
                        continue
                    if abs(factor) > 1.0 + 1e-12:   # genuine improvement
                        # Apply flip
                        cur[r, c] = -aij
                        cur_f[r, c] = -aij
                        col_r = inv[:, r].copy()
                        row_c = inv[c, :].copy()
                        inv -= (delta * np.outer(col_r, row_c)) / factor
                        cur_logdet += math.log(abs(factor))
                        improved = True
                        if cur_logdet > best_logdet:
                            best = cur.copy()
                            best_inv = inv.copy()
                            best_logdet = cur_logdet
                            no_improve_iters = 0

        # --------------------------------------------------------------
        # Restart if stagnation detected
        # --------------------------------------------------------------
        if no_improve_iters >= RESTART_AFTER:
            # Perturb the current best and continue from there
            cur = best.copy()
            cur_f = cur.astype(np.float64)
            # Randomly flip a small fraction of entries
            num_flips = int(PERTURB_FRACTION * n * n)
            for _ in range(num_flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]
                cur_f[ii, jj] = -cur_f[ii, jj]

            # Recompute inverse and log‑determinant from scratch
            inv = np.linalg.inv(cur_f)
            sign, cur_logdet = np.linalg.slogdet(cur_f)
            if sign == 0:
                cur_logdet = -np.inf

            no_improve_iters = 0
            # best stays unchanged (it may still be superior)

    # ----------------------------------------------------------------------
    # Final greedy refinement on the best matrix found
    # ----------------------------------------------------------------------
    cur = best.copy()
    cur_f = cur.astype(np.float64)
    inv = best_inv.copy()
    cur_logdet = best_logdet

    improved = True
    while improved:
        improved = False
        idxs = [(r, c) for r in range(n) for c in range(n)]
        random.shuffle(idxs)
        for (r, c) in idxs:
            aij = cur[r, c]
            delta = -2 * aij
            factor = 1.0 + delta * inv[c, r]
            if factor == 0.0:
                continue
            if abs(factor) > 1.0 + 1e-12:
                # Apply flip
                cur[r, c] = -aij
                cur_f[r, c] = -aij
                col_r = inv[:, r].copy()
                row_c = inv[c, :].copy()
                inv -= (delta * np.outer(col_r, row_c)) / factor
                cur_logdet += math.log(abs(factor))
                improved = True
                if cur_logdet > best_logdet:
                    best = cur.copy()
                    best_logdet = cur_logdet
                    best_inv = inv.copy()

    # Return the best integer matrix (entries +1 / –1)
    result = best.astype(np.int8)
    # Safety net – ensure only ±1 remain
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
