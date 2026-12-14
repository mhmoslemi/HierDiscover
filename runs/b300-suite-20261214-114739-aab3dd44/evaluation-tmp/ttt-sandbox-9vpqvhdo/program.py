# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Heuristic search for a ±1 matrix of order n (default 29) with a large
    absolute determinant. The algorithm:
      1. Initialise with the Paley construction when applicable, otherwise with
         a random ±1 matrix.
      2. Perform a greedy “single‑entry” hill‑climb based on the exact
         determinant change obtained via the Sherman‑Morrison formula
         (implemented efficiently using the matrix inverse).
      3. When no improving single flip exists, apply a modest random perturb
         (flip a fraction of entries) and repeat the hill‑climb.
      4. Keep the best matrix seen until the time budget expires.
    Returns
    -------
    np.ndarray
        An (n, n) array of dtype int8 with entries +1 or –1.
    """
    # ------------------------------------------------------------------
    # Helper: Paley construction for prime n ≡ 1 (mod 4)
    # ------------------------------------------------------------------
    def is_prime(p):
        if p < 2:
            return False
        if p % 2 == 0:
            return p == 2
        r = int(p**0.5) + 1
        for i in range(3, r, 2):
            if p % i == 0:
                return False
        return True

    def paley_start():
        if is_prime(n) and n % 4 == 1:
            # quadratic residues modulo n (excluding 0)
            qr = { (i * i) % n for i in range(1, n) }
            mat = np.empty((n, n), dtype=np.int8)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    mat[i, j] = 1 if diff in qr else -1
            return mat
        else:
            # fallback random start
            return np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ------------------------------------------------------------------
    # Core optimisation routine
    # ------------------------------------------------------------------
    TIME_BUDGET = 470.0            # seconds, a bit below the external limit
    start_time = time.time()

    # Initialise with Paley (or random) and guarantee invertibility
    cur = paley_start()
    sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
    while sign == 0:
        cur = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        sign, cur_logdet = np.linalg.slogdet(cur.astype(float))

    best = cur.copy()
    best_logdet = cur_logdet

    # Parameters controlling the random perturbations
    PERTURB_FRACTION = 0.07       # ≈7 % of entries flipped on each restart
    MIN_IMPROVEMENT = 1e-12       # required log‑improvement to accept a flip

    # Main optimisation loop
    while time.time() - start_time < TIME_BUDGET:
        # --------------------------------------------------------------
        # Greedy hill‑climb using the exact determinant change formula
        # --------------------------------------------------------------
        improved = True
        while improved and (time.time() - start_time < TIME_BUDGET):
            # Inverse of the current matrix (as float)
            A = cur.astype(float)
            invA = np.linalg.inv(A)

            # Determinant multiplier for a sign flip at (i, j):
            #   |1 - 2 * a_ij * (invA)_{j,i}|
            multiplier = 1.0 - 2.0 * cur * invA.T

            # Log‑absolute multiplier; ignore non‑improving flips (log ≤ 0)
            with np.errstate(divide='ignore'):
                log_abs_multiplier = np.log(np.abs(multiplier))

            max_log = np.max(log_abs_multiplier)
            if max_log > MIN_IMPROVEMENT:
                i, j = np.unravel_index(np.argmax(log_abs_multiplier), log_abs_multiplier.shape)
                # Apply the flip
                cur[i, j] = -cur[i, j]

                # Re‑evaluate determinant (more robust than using the log‑multiplier)
                sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
                if sign == 0:
                    # Flip produced a singular matrix – revert and stop this phase
                    cur[i, j] = -cur[i, j]
                    improved = False
                    continue

                # Record a new global optimum if obtained
                if cur_logdet > best_logdet:
                    best = cur.copy()
                    best_logdet = cur_logdet
            else:
                improved = False

        # --------------------------------------------------------------
        # Random perturbation (restart) when the greedy phase stalls
        # --------------------------------------------------------------
        if time.time() - start_time >= TIME_BUDGET:
            break

        # Start from the best matrix and perturb a fraction of entries
        cur = best.copy()
        num_flips = max(1, int(PERTURB_FRACTION * n * n))
        for _ in range(num_flips):
            i = random.randrange(n)
            j = random.randrange(n)
            cur[i, j] = -cur[i, j]

        # Update determinant after perturbation
        sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
        if sign == 0:
            # If we accidentally hit a singular matrix, replace with a fresh random one
            cur = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
            sign, cur_logdet = np.linalg.slogdet(cur.astype(float))

        if sign != 0 and cur_logdet > best_logdet:
            best = cur.copy()
            best_logdet = cur_logdet

    # Return the best matrix discovered (int8, values exactly ±1)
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
