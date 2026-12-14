# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    The algorithm starts from a quadratic‑residue (Paley) seed and then repeatedly
    applies single‑entry flips that are guaranteed to improve the determinant.
    Determinant changes are evaluated exactly via the Sherman‑Morrison formula,
    allowing a fast greedy hill‑climb.  When no improving flip exists a simple
    simulated‑annealing step (random flip accepted with Metropolis probability)
    provides occasional escape from local optima.  Periodic perturbations of the
    current best matrix prevent stagnation.
    """
    # ----------------------------------------------------------------------
    # 1. Quadratic‑residue (Paley) seed – works well for prime n ≡ 1 (mod 4)
    # ----------------------------------------------------------------------
    qr = { (i * i) % n for i in range(1, n) }   # non‑zero quadratic residues mod n
    cur = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            cur[i, j] = 1 if diff in qr else -1

    # ----------------------------------------------------------------------
    # 2. Initialise determinant, inverse and bookkeeping
    # ----------------------------------------------------------------------
    cur_float = cur.astype(float)
    inv = np.linalg.inv(cur_float)                     # exact inverse (float64)
    cur_logdet = np.linalg.slogdet(cur_float)[1]       # log(|det|)
    best = cur.copy()
    best_logdet = cur_logdet

    max_seconds = 470.0          # safety margin under the 500 s limit
    start_time = time.time()

    stagnation = 0               # counts iterations without improvement
    RESTART_THRESHOLD = 3000    # after this many non‑improving steps we perturb
    flips_since_recalc = 0       # triggers periodic full recomputation of inverse

    # Helper to recompute inverse and log‑det from scratch (keeps numerical drift low)
    def recompute():
        M_f = cur.astype(float)
        return np.linalg.inv(M_f), np.linalg.slogdet(M_f)[1]

    # ----------------------------------------------------------------------
    # 3. Main optimisation loop
    # ----------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break

        # --------------------------------------------------------------
        # Greedy search for the best single‑entry flip
        # --------------------------------------------------------------
        best_i = -1
        best_j = -1
        best_ratio = 1.0
        best_abs_ratio = 1.0  # we look for |ratio| > 1

        # Scan all n² entries (n=29 → 841 evaluations, cheap)
        for i in range(n):
            inv_col_i = inv[:, i]          # column i of the current inverse
            for j in range(n):
                # Determinant ratio after flipping entry (i,j):
                #   det(M') / det(M) = 1 - 2 * M[i,j] * inv[j,i]
                ratio = 1.0 - 2.0 * cur[i, j] * inv[j, i]
                abs_r = abs(ratio)
                if abs_r > best_abs_ratio:
                    best_abs_ratio = abs_r
                    best_ratio = ratio
                    best_i, best_j = i, j

        # --------------------------------------------------------------
        # If a genuine improvement exists, take it deterministically
        # --------------------------------------------------------------
        if best_abs_ratio > 1.0 + 1e-12:
            old_val = cur[best_i, best_j]            # value before the flip
            # Apply the flip
            cur[best_i, best_j] = -old_val

            # Sherman‑Morrison update of the inverse:
            #   inv' = inv + (2*old_val/ratio) * inv[:,i] * inv[j,:]
            factor = (2.0 * old_val) / best_ratio
            inv = inv + factor * np.outer(inv[:, best_i], inv[best_j, :])

            # Update log‑determinant
            cur_logdet += np.log(best_abs_ratio)

            # Reset stagnation counter
            stagnation = 0
            flips_since_recalc += 1

            # Track global best
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best = cur.copy()
        else:
            # ----------------------------------------------------------
            # No improving flip found – perform a Metropolis step on a
            # random entry (simulated annealing fallback)
            # ----------------------------------------------------------
            i = random.randrange(n)
            j = random.randrange(n)
            old_val = cur[i, j]
            ratio = 1.0 - 2.0 * old_val * inv[j, i]
            abs_r = abs(ratio)
            delta_log = np.log(abs_r) if abs_r > 0 else -np.inf   # ≤ 0

            # Linear temperature schedule: T falls from 1 to a tiny ε
            T = max(1e-4, 1.0 - elapsed / max_seconds)

            accept = False
            if delta_log >= 0:
                accept = True
            else:
                prob = np.exp(delta_log / T)   # Metropolis probability
                if random.random() < prob:
                    accept = True

            if accept:
                # Apply the flip
                cur[i, j] = -old_val
                factor = (2.0 * old_val) / ratio
                inv = inv + factor * np.outer(inv[:, i], inv[j, :])
                cur_logdet += delta_log
                flips_since_recalc += 1

                # Update best if we inadvertently improved the absolute determinant
                if cur_logdet > best_logdet:
                    best_logdet = cur_logdet
                    best = cur.copy()

                stagnation = 0
            else:
                stagnation += 1

        # --------------------------------------------------------------
        # Periodic re‑orthogonalisation of the inverse to curb drift
        # --------------------------------------------------------------
        if flips_since_recalc >= 500:
            inv, cur_logdet = recompute()
            flips_since_recalc = 0

        # --------------------------------------------------------------
        # Restart / perturbation if we have been stuck for a while
        # --------------------------------------------------------------
        if stagnation >= RESTART_THRESHOLD:
            # Start from the current best and perturb modestly
            cur = best.copy()

            # Randomly flip a few whole rows (neutral moves, keep |det| unchanged)
            num_row_flips = max(1, n // 20)   # ≈5 % of rows
            for _ in range(num_row_flips):
                r = random.randrange(n)
                cur[r, :] = -cur[r, :]

            # Random entry perturbation (≈5 % of the matrix)
            num_entry_flips = int(0.05 * n * n)
            for _ in range(num_entry_flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]

            inv, cur_logdet = recompute()
            stagnation = 0
            flips_since_recalc = 0

    # ----------------------------------------------------------------------
    # Return the best matrix found (as int8 with entries ±1)
    # ----------------------------------------------------------------------
    result = best.astype(np.int8)
    # Sanity: replace any zeroes (should not occur) with +1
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
