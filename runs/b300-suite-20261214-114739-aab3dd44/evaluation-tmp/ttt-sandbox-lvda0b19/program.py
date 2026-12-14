# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming to maximize |det|.
    Uses a Paley quadratic‑residue start (for the prime case n=29)
    followed by a long simulated‑annealing search that updates the matrix
    and its inverse via the Sherman‑Morrison formula.  The algorithm
    periodically recomputes the exact inverse to avoid numerical drift
    and performs random restarts with a small perturbation when the
    search stagnates.
    """
    # ----------------------------------------------------------------------
    # 1. Initialise matrix (Paley construction for n=29, else random)
    # ----------------------------------------------------------------------
    if n == 29:
        # non‑zero quadratic residues modulo n
        qr = {(i * i) % n for i in range(1, n)}
        cur = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                cur[i, j] = 1 if diff in qr else -1
    else:
        cur = np.random.choice(np.array([-1, 1], dtype=np.int8), size=(n, n))

    # Float copy for determinant / inverse calculations
    cur_float = cur.astype(float)

    # Initial log‑absolute determinant and inverse
    sign, cur_logabs = np.linalg.slogdet(cur_float)
    if sign == 0:
        cur_logabs = -np.inf
    inv = np.linalg.inv(cur_float)

    best = cur.copy()
    best_logabs = cur_logabs

    # ----------------------------------------------------------------------
    # 2. Simulated‑annealing parameters
    # ----------------------------------------------------------------------
    max_seconds = 480.0                     # leave margin to the 500 s limit
    start_time = time.time()
    max_temp = 3.0
    min_temp = 1e-5

    def temperature(elapsed):
        """Exponential cooling, bounded between max_temp and min_temp."""
        frac = elapsed / max_seconds
        if frac > 1.0:
            frac = 1.0
        return max_temp * (min_temp / max_temp) ** frac

    # Stagnation handling
    no_improve_iters = 0
    RESTART_AFTER = 200_000                  # flips without improvement
    PERTURB_FRACTION = 0.05                  # fraction of entries to flip on restart
    recompute_interval = 5_000               # periodic exact recompute
    iteration = 0

    # ----------------------------------------------------------------------
    # 3. Main annealing loop
    # ----------------------------------------------------------------------
    while True:
        elapsed = time.time() - start_time
        if elapsed >= max_seconds:
            break
        T = temperature(elapsed)

        # --- propose a single entry flip ---
        i = random.randrange(n)
        j = random.randrange(n)
        delta = -2 * cur[i, j]                # change to entry: +2 or –2

        # Sherman‑Morrison denominator (determinant ratio)
        denom = 1.0 + delta * inv[j, i]
        if abs(denom) < 1e-12:               # would make matrix singular – reject
            no_improve_iters += 1
            iteration += 1
            continue

        delta_log = np.log(abs(denom))
        new_logabs = cur_logabs + delta_log

        # --- Metropolis acceptance ---
        accept = False
        if new_logabs >= cur_logabs:
            accept = True
        else:
            prob = np.exp((new_logabs - cur_logabs) / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            # flip the sign
            cur[i, j] = -cur[i, j]

            # update inverse via Sherman‑Morrison
            # inv' = inv - (delta * inv[:, i] * inv[j, :]) / denom
            col_i = inv[:, i].reshape(-1, 1)   # n×1
            row_j = inv[j, :].reshape(1, -1)   # 1×n
            inv = inv - (delta * (col_i @ row_j)) / denom

            cur_logabs = new_logabs

            if cur_logabs > best_logabs:
                best = cur.copy()
                best_logabs = cur_logabs
                no_improve_iters = 0
            else:
                no_improve_iters += 1
        else:
            no_improve_iters += 1

        iteration += 1

        # --- periodic exact recompute for numerical stability ---
        if iteration % recompute_interval == 0:
            cur_float = cur.astype(float)
            try:
                sign, cur_logabs = np.linalg.slogdet(cur_float)
                if sign == 0:
                    cur_logabs = -np.inf
                inv = np.linalg.inv(cur_float)
            except np.linalg.LinAlgError:
                # Fall back to the best known matrix if singularity occurs
                cur = best.copy()
                cur_float = cur.astype(float)
                sign, cur_logabs = np.linalg.slogdet(cur_float)
                inv = np.linalg.inv(cur_float)
                no_improve_iters = 0
            else:
                # Update global best if recomputed value is better
                if cur_logabs > best_logabs:
                    best = cur.copy()
                    best_logabs = cur_logabs
                    no_improve_iters = 0

        # --- restart on stagnation ---
        if no_improve_iters >= RESTART_AFTER:
            # restart from the current best, perturbing a few entries
            cur = best.copy()
            num_flips = int(PERTURB_FRACTION * n * n)
            for _ in range(num_flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]
            cur_float = cur.astype(float)
            sign, cur_logabs = np.linalg.slogdet(cur_float)
            if sign == 0:
                cur_logabs = -np.inf
            inv = np.linalg.inv(cur_float)
            no_improve_iters = 0
            # continue searching

    # ----------------------------------------------------------------------
    # 4. Final greedy refinement (exhaustive single‑flip hill climb)
    # ----------------------------------------------------------------------
    cur = best.copy()
    cur_logabs = best_logabs
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(n):
                # Try flipping (i, j)
                cur[i, j] = -cur[i, j]
                sign, new_logabs = np.linalg.slogdet(cur.astype(float))
                if sign != 0 and new_logabs > cur_logabs:
                    cur_logabs = new_logabs
                    improved = True
                else:
                    # Revert the flip
                    cur[i, j] = -cur[i, j]
            if improved:
                break

    best = cur.astype(np.int8)
    return best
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
