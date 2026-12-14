# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    Uses a simulated‑annealing search with efficient Sherman‑Morrison updates.
    """
    # ----------------------------------------------------------------------
    # Initial matrix: Paley quadratic‑residue construction for the prime 29.
    # ----------------------------------------------------------------------
    if n == 29:
        qr = { (i * i) % n for i in range(1, n) }   # non‑zero quadratic residues modulo n
        A = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                A[i, j] = 1 if diff in qr else -1
    else:
        # Fallback: random ±1 matrix
        A = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # Work with a floating‑point copy for numerical updates
    cur = A.astype(np.float64)

    # Initial determinant (logarithmic) and inverse
    sign, cur_logdet = np.linalg.slogdet(cur)
    if sign == 0:
        cur_logdet = -math.inf
    invA = np.linalg.inv(cur)

    # Keep the best matrix seen so far
    best = A.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # Simulated‑annealing parameters
    # ----------------------------------------------------------------------
    max_seconds = 480.0   # stay safely under the 500 s limit
    start_time = time.time()
    max_temp = 1.5
    min_temp = 1e-4

    def temperature(elapsed):
        """Exponential cooling schedule."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Restart control – if we stall, perturb the current best and continue
    no_improve_iters = 0
    RESTART_AFTER = 300_000          # iterations without improvement before restart
    PERTURB_FRACTION = 0.07          # fraction of entries to flip on a restart

    iteration = 0
    n_sq = n * n

    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break

        iteration += 1
        T = temperature(elapsed)

        # --------------------------------------------------------------
        # Propose a single entry flip (rank‑1 update)
        # --------------------------------------------------------------
        i = random.randrange(n)
        j = random.randrange(n)
        aij = cur[i, j]                     # current value (+1 or –1)

        # Determinant factor for the flip
        factor = 1.0 - 2.0 * aij * invA[j, i]
        if factor == 0.0:
            # Would make the matrix singular – reject immediately
            no_improve_iters += 1
            continue

        new_logdet = cur_logdet + math.log(abs(factor))

        # Acceptance test (Metropolis)
        accept = False
        if new_logdet >= cur_logdet:
            accept = True
        else:
            if T > 0.0:
                prob = math.exp((new_logdet - cur_logdet) / T)
                if random.random() < prob:
                    accept = True

        if accept:
            # Apply the flip to the matrix
            cur[i, j] = -aij

            # Update inverse with Sherman‑Morrison formula
            # u = -2*aij*e_i, v = e_j  →  coeff = 2*aij / factor
            coeff = 2.0 * aij / factor
            invA += coeff * np.outer(invA[:, i], invA[j, :])

            cur_logdet = new_logdet

            # Record best solution
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best = cur.astype(np.int8)
                no_improve_iters = 0
            else:
                no_improve_iters += 1
        else:
            # Flip rejected
            no_improve_iters += 1

        # --------------------------------------------------------------
        # Occasionally try a small 3×3 block perturbation (full recompute)
        # --------------------------------------------------------------
        if iteration % 4000 == 0 and random.random() < 0.025:
            bi = random.randrange(n - 2)
            bj = random.randrange(n - 2)
            trial = cur.copy()
            trial[bi:bi+3, bj:bj+3] *= -1     # flip a 3×3 sub‑matrix
            sign_t, logdet_t = np.linalg.slogdet(trial)
            if sign_t != 0:
                if logdet_t >= cur_logdet or (T > 0.0 and random.random() < math.exp((logdet_t - cur_logdet) / T)):
                    # Accept the block move
                    cur = trial
                    cur_logdet = logdet_t
                    invA = np.linalg.inv(cur)   # recompute exact inverse after block change
                    if cur_logdet > best_logdet:
                        best_logdet = cur_logdet
                        best = cur.astype(np.int8)
                        no_improve_iters = 0
                else:
                    no_improve_iters += 1

        # --------------------------------------------------------------
        # Restart if we have been stagnant for a while
        # --------------------------------------------------------------
        if no_improve_iters >= RESTART_AFTER:
            # Start from the current best and perturb it slightly
            cur = best.astype(np.float64).copy()
            invA = np.linalg.inv(cur)
            cur_logdet = best_logdet

            flips = int(PERTURB_FRACTION * n_sq)
            for _ in range(flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]

            # Re‑evaluate after perturbation
            invA = np.linalg.inv(cur)
            sign, cur_logdet = np.linalg.slogdet(cur)
            if sign == 0:
                cur_logdet = -math.inf

            no_improve_iters = 0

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
