# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """Return a ±1 matrix of order n (n=29) with a large absolute determinant."""
    # ----------------------------------------------------------------------
    # Initialise the matrix
    # ----------------------------------------------------------------------
    if n == 29:
        # Paley start using quadratic residues modulo the prime 29 (≡1 mod 4)
        qr = {(i * i) % n for i in range(1, n)}
        A = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                A[i, j] = 1 if diff in qr else -1
    else:
        # Generic fallback: random ±1 matrix
        A = np.random.choice(np.array([-1, 1], dtype=np.int8), size=(n, n))

    # Ensure the start matrix is invertible (very unlikely to be singular, but guard)
    Af = A.astype(np.float64)
    sign, logdet = np.linalg.slogdet(Af)
    while sign == 0:
        # Flip a random entry and try again
        i = random.randrange(n)
        j = random.randrange(n)
        A[i, j] = -A[i, j]
        Af = A.astype(np.float64)
        sign, logdet = np.linalg.slogdet(Af)

    # Inverse of the current matrix (float64)
    invA = np.linalg.inv(Af)

    best = A.copy()
    best_logdet = logdet

    # ----------------------------------------------------------------------
    # Simulated‑annealing / greedy search
    # ----------------------------------------------------------------------
    max_seconds = 480.0          # leave a safety margin below the 500 s hard limit
    start_time = time.time()
    max_temp = 2.0
    min_temp = 1e-4

    def temperature(elapsed):
        """Exponential cooling from max_temp to min_temp."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Stagnation / restart handling
    no_improve_iters = 0
    RESTART_AFTER = 50000          # iterations without improvement -> restart
    PERTURB_FRACTION = 0.10        # fraction of entries to flip on restart
    RECOMPUTE_INTERVAL = 5000      # recompute full inverse to curb numerical drift

    iteration = 0
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break

        T = temperature(elapsed)

        # --------------------------------------------------------------
        # Propose a single entry flip
        # --------------------------------------------------------------
        i = random.randrange(n)
        j = random.randrange(n)
        a = int(A[i, j])                 # current value (+1 or –1)

        # Determinant change factor using matrix‑determinant lemma
        factor = 1.0 - 2.0 * a * invA[j, i]   # = det(A') / det(A)

        # Avoid singular updates
        if abs(factor) < 1e-12:
            continue

        delta_log = math.log(abs(factor))    # change in log‑abs‑determinant

        # --------------------------------------------------------------
        # Acceptance test (Metropolis criterion)
        # --------------------------------------------------------------
        accept = False
        if delta_log >= 0.0:
            accept = True
        else:
            prob = math.exp(delta_log / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            A[i, j] = -a

            # Sherman‑Morrison rank‑1 update of the inverse
            coeff = -2.0 * a               # = u_i component
            col_i = invA[:, i].copy()
            row_j = invA[j, :].copy()
            invA -= (coeff * np.outer(col_i, row_j)) / factor

            # Update log‑determinant
            logdet += delta_log

            # Track the best‑ever matrix
            if logdet > best_logdet:
                best_logdet = logdet
                best = A.copy()
                no_improve_iters = 0
            else:
                no_improve_iters += 1
        else:
            no_improve_iters += 1

        iteration += 1

        # --------------------------------------------------------------
        # Periodic full recomputation of the inverse (numerical stability)
        # --------------------------------------------------------------
        if iteration % RECOMPUTE_INTERVAL == 0:
            Af = A.astype(np.float64)
            try:
                invA = np.linalg.inv(Af)
                sign, logdet = np.linalg.slogdet(Af)
                if sign == 0:
                    logdet = -np.inf
            except np.linalg.LinAlgError:
                # Should be extremely rare; fall back to the best matrix
                A = best.copy()
                Af = A.astype(np.float64)
                invA = np.linalg.inv(Af)
                sign, logdet = np.linalg.slogdet(Af)
                if sign == 0:
                    logdet = -np.inf

        # --------------------------------------------------------------
        # Restart on prolonged stagnation
        # --------------------------------------------------------------
        if no_improve_iters >= RESTART_AFTER:
            # Return to the best and perturb a fraction of entries
            A = best.copy()
            flips = int(PERTURB_FRACTION * n * n)
            for _ in range(flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                A[ii, jj] = -A[ii, jj]
            Af = A.astype(np.float64)
            invA = np.linalg.inv(Af)
            sign, logdet = np.linalg.slogdet(Af)
            if sign == 0:
                logdet = -np.inf
            no_improve_iters = 0
            # continue searching from this perturbed state

    # ----------------------------------------------------------------------
    # Return the highest‑determinant matrix encountered
    # ----------------------------------------------------------------------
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
