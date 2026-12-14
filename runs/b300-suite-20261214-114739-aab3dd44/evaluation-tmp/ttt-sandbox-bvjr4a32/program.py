# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    The algorithm uses a Paley‑type start matrix (for n=29) and a simulated‑annealing
    search with ultra‑fast determinant updates via the Sherman‑Morrison formula.
    """
    # ----------------------------------------------------------------------
    # 1.  Paley‑type quadratic‑residue start (exact for n=29, prime ≡ 1 (mod 4))
    # ----------------------------------------------------------------------
    def paley_start():
        if n == 29:  # prime, 1 (mod 4)
            residues = { (i * i) % n for i in range(1, n) }
            M = np.empty((n, n), dtype=np.float64)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    M[i, j] = 1.0 if diff in residues else -1.0
            return M
        # fallback: random ±1 matrix
        return np.random.choice([-1.0, 1.0], size=(n, n))

    # ----------------------------------------------------------------------
    # Initialise current matrix, its inverse and log‑determinant
    # ----------------------------------------------------------------------
    cur = paley_start()
    # Ensure invertibility (very unlikely to be singular, but guard)
    sign, cur_logdet = np.linalg.slogdet(cur)
    tries = 0
    while sign == 0 and tries < 10:
        i, j = random.randrange(n), random.randrange(n)
        cur[i, j] = -cur[i, j]
        sign, cur_logdet = np.linalg.slogdet(cur)
        tries += 1
    cur_inv = np.linalg.inv(cur)

    # Keep the best matrix seen so far
    best = cur.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # 2. Simulated‑annealing loop (fast rank‑1 updates)
    # ----------------------------------------------------------------------
    start_time = time.time()
    max_seconds = 480.0            # stay comfortably below the 500 s timeout
    max_temp = 2.0
    min_temp = 1e-5

    def temperature(elapsed):
        """Exponential cooling schedule."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Stagnation‑handling parameters
    no_improve_iters = 0
    RESTART_AFTER = 200_000        # iterations without a new best before restart
    PERTURB_FRACTION = 0.06        # fraction of entries to flip on a restart

    iteration = 0
    accepted_since_recalc = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break
        iteration += 1
        T = temperature(elapsed)

        # ------------------------------------------------------------------
        # Propose a single‑entry sign flip
        # ------------------------------------------------------------------
        i = random.randrange(n)
        j = random.randrange(n)
        a = cur[i, j]                     # current entry (+1 or –1)
        factor = 1.0 - 2.0 * a * cur_inv[j, i]   # determinant ratio factor

        if factor == 0.0:                 # would make the matrix singular – reject
            continue

        new_logdet = cur_logdet + np.log(abs(factor))
        delta = new_logdet - cur_logdet   # = log(|factor|)

        # Metropolis acceptance on log‑absolute‑determinant
        accept = False
        if delta >= 0.0:
            accept = True
        else:
            prob = np.exp(delta / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            # Apply the flip
            cur[i, j] = -a

            # Sherman‑Morrison rank‑1 update of the inverse
            u_scalar = -2.0 * a                 # u = u_scalar * e_i
            w = cur_inv[:, i] * u_scalar        # M⁻¹ u
            # denominator = 1 + vᵀ M⁻¹ u = factor
            cur_inv = cur_inv - np.outer(w, cur_inv[j, :]) / factor

            cur_logdet = new_logdet
            accepted_since_recalc += 1

            # Record a new global best, if any
            if cur_logdet > best_logdet:
                best = cur.copy()
                best_logdet = cur_logdet
                no_improve_iters = 0
            else:
                no_improve_iters += 1
        else:
            no_improve_iters += 1

        # ------------------------------------------------------------------
        # Periodically recompute the inverse exactly to curb numerical drift
        # ------------------------------------------------------------------
        if accepted_since_recalc >= 500:
            cur_inv = np.linalg.inv(cur)
            sign, cur_logdet = np.linalg.slogdet(cur)
            if sign == 0:
                cur_logdet = -np.inf
            accepted_since_recalc = 0

        # ------------------------------------------------------------------
        # Restart after long stagnation
        # ------------------------------------------------------------------
        if no_improve_iters >= RESTART_AFTER:
            cur = best.copy()
            flips = int(PERTURB_FRACTION * n * n)
            for _ in range(flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]
            cur_inv = np.linalg.inv(cur)
            sign, cur_logdet = np.linalg.slogdet(cur)
            if sign == 0:
                cur_logdet = -np.inf
            no_improve_iters = 0
            accepted_since_recalc = 0

    # ----------------------------------------------------------------------
    # 3. Greedy deterministic refinement starting from the best matrix found
    # ----------------------------------------------------------------------
    cur = best.copy()
    cur_inv = np.linalg.inv(cur)
    cur_logdet = best_logdet

    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(n):
                a = cur[i, j]
                factor = 1.0 - 2.0 * a * cur_inv[j, i]
                if factor == 0.0:
                    continue
                if abs(factor) > 1.0 + 1e-12:          # strict improvement
                    # Apply flip
                    cur[i, j] = -a
                    u_scalar = -2.0 * a
                    w = cur_inv[:, i] * u_scalar
                    cur_inv = cur_inv - np.outer(w, cur_inv[j, :]) / factor
                    cur_logdet += np.log(abs(factor))
                    improved = True
        # Re‑stabilise the inverse occasionally (cheap for n=29)
        if improved:
            cur_inv = np.linalg.inv(cur)
            sign, cur_logdet = np.linalg.slogdet(cur)
            if sign == 0:
                cur_logdet = -np.inf

    if cur_logdet > best_logdet:
        best = cur.copy()
        best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # 4. Return the integer ±1 matrix
    # ----------------------------------------------------------------------
    result = best.astype(np.int8)
    # Guard against any 0 values that could appear from floating‑point noise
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
