# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    This implementation uses a deterministic Paley start, fixes the first row and
    column to +1 (which does not affect |det|), then performs a fast greedy
    hill‑climb using rank‑1 Sherman‑Morrison updates for single‑entry flips.
    A simulated‑annealing stage with restarts is applied afterwards to escape
    local optima.
    """
    # ----------------------------------------------------------------------
    # 1. Paley-type quadratic‑residue start (good deterministic baseline)
    # ----------------------------------------------------------------------
    if n == 29:  # Paley construction works for prime n ≡ 1 (mod 4)
        qr = {(i * i) % n for i in range(1, n)}  # non‑zero quadratic residues
        H = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                H[i, j] = 1 if diff in qr else -1
    else:
        H = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ----------------------------------------------------------------------
    # 2. Canonicalize: fix first row and column to +1 by sign‑flipping rows/cols.
    #    This does not change |det| but reduces the search space.
    # ----------------------------------------------------------------------
    # Flip rows where the first column entry is -1
    row_mul = np.ones(n, dtype=np.int8)
    row_mul[H[:, 0] == -1] = -1
    H = (row_mul[:, None] * H).astype(np.int8)

    # Flip columns where the first row entry is -1
    col_mul = np.ones(n, dtype=np.int8)
    col_mul[H[0, :] == -1] = -1
    H = (H * col_mul[None, :]).astype(np.int8)

    # ----------------------------------------------------------------------
    # 3. Helper: compute inverse and log‑determinant safely.
    # ----------------------------------------------------------------------
    def init_state(matrix):
        """Return (float matrix, inverse, sign, logdet) for a given int matrix."""
        A = matrix.astype(np.float64)
        sign, logdet = np.linalg.slogdet(A)
        # In the unlikely event of singularity, fall back to a random start.
        if sign == 0:
            raise ValueError("Singular start matrix.")
        inv = np.linalg.inv(A)
        return A, inv, sign, logdet

    try:
        cur_A, cur_inv, cur_sign, cur_logdet = init_state(H)
    except Exception:
        # Fallback: random start (still canonicalized)
        H = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        # canonicalize again
        row_mul = np.ones(n, dtype=np.int8)
        row_mul[H[:, 0] == -1] = -1
        H = (row_mul[:, None] * H).astype(np.int8)
        col_mul = np.ones(n, dtype=np.int8)
        col_mul[H[0, :] == -1] = -1
        H = (H * col_mul[None, :]).astype(np.int8)
        cur_A, cur_inv, cur_sign, cur_logdet = init_state(H)

    best_H = H.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # 4. Greedy hill‑climb using exact rank‑1 updates.
    #    Flip any interior entry (i>0, j>0) that strictly improves |det|.
    # ----------------------------------------------------------------------
    interior = [(i, j) for i in range(1, n) for j in range(1, n)]
    improved = True
    while improved:
        improved = False
        random.shuffle(interior)
        for i, j in interior:
            h_ij = H[i, j]
            # Sherman–Morrison denominator (determinant ratio)
            ratio = 1.0 - 2.0 * h_ij * cur_inv[j, i]
            if abs(ratio) > 1.0 + 1e-12:                # genuine improvement
                # ----- accept flip -------------------------------------------------
                H[i, j] = -h_ij
                # Update inverse via rank‑1 SM formula
                col_i = cur_inv[:, i].copy()           # A^{-1} e_i
                row_j = cur_inv[j, :].copy()           # e_j^T A^{-1}
                outer = (-2.0 * h_ij) * np.outer(col_i, row_j) / ratio
                cur_inv = cur_inv - outer
                cur_logdet += math.log(abs(ratio))
                improved = True
                # Track the best seen so far
                if cur_logdet > best_logdet:
                    best_logdet = cur_logdet
                    best_H = H.copy()
        # Periodically refresh the inverse to limit numeric drift
        if random.random() < 0.01:
            cur_inv = np.linalg.inv(H.astype(np.float64))

    # ----------------------------------------------------------------------
    # 5. Simulated‑annealing phase with restarts.
    # ----------------------------------------------------------------------
    max_seconds = 470.0                     # stay safely under the evaluator limit
    start_time = time.time()
    max_temp = 1.0
    min_temp = 1e-4

    def temperature(elapsed):
        """Exponential cooling schedule."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Restart parameters
    no_improve = 0
    RESTART_AFTER = 150_000
    PERTURB_FRACTION = 0.07  # about 5% of interior entries

    iteration = 0
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break

        iteration += 1
        T = temperature(elapsed)

        # Choose a random interior entry to propose flipping
        i = random.randint(1, n - 1)
        j = random.randint(1, n - 1)
        h_ij = H[i, j]
        ratio = 1.0 - 2.0 * h_ij * cur_inv[j, i]

        if ratio == 0.0:
            # Singular move – reject outright
            no_improve += 1
            continue

        new_logdet = cur_logdet + math.log(abs(ratio))

        # Metropolis acceptance
        accept = False
        if new_logdet > cur_logdet:
            accept = True
        else:
            prob = math.exp((new_logdet - cur_logdet) / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip and update the inverse exactly
            H[i, j] = -h_ij
            col_i = cur_inv[:, i].copy()
            row_j = cur_inv[j, :].copy()
            outer = (-2.0 * h_ij) * np.outer(col_i, row_j) / ratio
            cur_inv = cur_inv - outer
            cur_logdet = new_logdet

            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best_H = H.copy()
                no_improve = 0
            else:
                no_improve += 1
        else:
            no_improve += 1

        # Small occasional perturbations (3×3 block) – optional but cheap
        if iteration % 7000 == 0 and random.random() < 0.015:
            bi = random.randint(1, n - 3)
            bj = random.randint(1, n - 3)
            # Flip a 3×3 block all at once using the SM updates sequentially
            block_coords = [(bi + di, bj + dj) for di in range(3) for dj in range(3)]
            # Compute overall ratio product to decide acceptance
            block_ratio = 1.0
            temp_inv = cur_inv.copy()
            temp_logdet = cur_logdet
            for (ii, jj) in block_coords:
                h_val = H[ii, jj]
                r = 1.0 - 2.0 * h_val * temp_inv[jj, ii]
                if r == 0.0:
                    block_ratio = 0.0
                    break
                block_ratio *= r
                # Update temporary inverse for subsequent flips in the block
                col = temp_inv[:, ii].copy()
                row = temp_inv[jj, :].copy()
                outer = (-2.0 * h_val) * np.outer(col, row) / r
                temp_inv = temp_inv - outer
                temp_logdet += math.log(abs(r))
            if block_ratio != 0.0:
                # Acceptance for the whole block
                if temp_logdet > cur_logdet or random.random() < math.exp((temp_logdet - cur_logdet) / T):
                    # Commit the block
                    for (ii, jj) in block_coords:
                        H[ii, jj] = -H[ii, jj]
                    cur_inv = temp_inv
                    cur_logdet = temp_logdet
                    if cur_logdet > best_logdet:
                        best_logdet = cur_logdet
                        best_H = H.copy()
                        no_improve = 0
                    else:
                        no_improve += 1

        # Restart if stagnated
        if no_improve >= RESTART_AFTER:
            # Perturb the best solution and continue from there
            H = best_H.copy()
            # Apply a modest random perturbation
            num_perturb = int(PERTURB_FRACTION * (n - 1) * (n - 1))
            for _ in range(num_perturb):
                ii = random.randint(1, n - 1)
                jj = random.randint(1, n - 1)
                H[ii, jj] = -H[ii, jj]
            # Re‑initialise inverse and log‑det
            cur_inv = np.linalg.inv(H.astype(np.float64))
            cur_logdet = np.linalg.slogdet(H.astype(np.float64))[1]
            no_improve = 0

        # Refresh inverse periodically to keep numerical errors in check
        if iteration % 25000 == 0:
            cur_inv = np.linalg.inv(H.astype(np.float64))

    # Return the best matrix found (as int8 with entries exactly ±1)
    result = best_H.astype(np.int8)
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
