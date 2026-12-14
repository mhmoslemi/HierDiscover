# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of order n (target n=29) with a large absolute determinant.
    The algorithm combines a deterministic Paley start with a long simulated‑annealing
    search, periodic restarts, and a final greedy local optimisation.
    """
    # ----------------------------------------------------------------------
    # Deterministic Paley‑type start for n = 29 (prime, 1 (mod 4))
    # ----------------------------------------------------------------------
    random.seed(0)
    np.random.seed(0)

    def paley_start():
        if n == 29:               # the special case we care about
            qr = { (i * i) % n for i in range(1, n) }   # quadratic residues
            M = np.empty((n, n), dtype=np.int8)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    M[i, j] = 1 if diff in qr else -1
            return M.astype(np.float64)
        # fallback – pure random ±1 matrix
        return np.random.choice([-1.0, 1.0], size=(n, n))

    cur = paley_start()
    best = cur.copy()

    # ----------------------------------------------------------------------
    # Initialise bookkeeping (log‑determinant for numerical stability)
    # ----------------------------------------------------------------------
    sign, best_logdet = np.linalg.slogdet(best)
    if sign == 0:
        best_logdet = -np.inf
    cur_logdet = best_logdet

    # ----------------------------------------------------------------------
    # Simulated‑annealing parameters
    # ----------------------------------------------------------------------
    MAX_SECONDS = 470.0                     # leave a few seconds for final greedy
    start_time = time.time()
    MAX_TEMP = 8.0
    MIN_TEMP = 1e-6

    def temperature(elapsed):
        """Exponential cooling from MAX_TEMP to MIN_TEMP."""
        frac = elapsed / MAX_SECONDS
        if frac > 1.0:
            frac = 1.0
        return MAX_TEMP * (MIN_TEMP / MAX_TEMP) ** frac

    # restart control
    no_improve_iters = 0
    RESTART_AFTER = 80000                    # iterations with no improvement triggers a restart
    PERTURB_FRACTION = 0.03                  # fraction of entries flipped on a restart

    iteration = 0
    while True:
        elapsed = time.time() - start_time
        if elapsed >= MAX_SECONDS:
            break

        T = temperature(elapsed)
        iteration += 1

        # --------------------------------------------------------------
        # Choose a move: single flip (70%), pair flip (20%), 3×3 block flip (10%)
        # --------------------------------------------------------------
        r = random.random()
        if r < 0.70:                         # single entry flip
            i = random.randrange(n)
            j = random.randrange(n)
            cur[i, j] = -cur[i, j]
            move = ('single', i, j)

        elif r < 0.90:                       # flip two independent entries
            i1 = random.randrange(n); j1 = random.randrange(n)
            i2 = random.randrange(n); j2 = random.randrange(n)
            cur[i1, j1] = -cur[i1, j1]
            cur[i2, j2] = -cur[i2, j2]
            move = ('pair', (i1, j1, i2, j2))

        else:                                # flip a 3×3 sub‑block
            bi = random.randrange(n - 2)
            bj = random.randrange(n - 2)
            cur[bi:bi+3, bj:bj+3] *= -1
            move = ('block', bi, bj)

        # --------------------------------------------------------------
        # Evaluate new state
        # --------------------------------------------------------------
        sign, new_logdet = np.linalg.slogdet(cur)
        if sign == 0:
            new_logdet = -np.inf

        # --------------------------------------------------------------
        # Metropolis acceptance test
        # --------------------------------------------------------------
        accept = False
        if new_logdet >= cur_logdet:
            accept = True
        else:
            delta = new_logdet - cur_logdet          # ≤ 0
            prob = np.exp(delta / T) if T > 0 else 0.0
            if random.random() < prob:
                accept = True

        if accept:
            cur_logdet = new_logdet
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best = cur.copy()
                no_improve_iters = 0
            else:
                no_improve_iters += 1
        else:
            # revert the move
            if move[0] == 'single':
                i, j = move[1], move[2]
                cur[i, j] = -cur[i, j]
            elif move[0] == 'pair':
                i1, j1, i2, j2 = move[1]
                cur[i1, j1] = -cur[i1, j1]
                cur[i2, j2] = -cur[i2, j2]
            else:  # block
                bi, bj = move[1], move[2]
                cur[bi:bi+3, bj:bj+3] *= -1
            no_improve_iters += 1

        # --------------------------------------------------------------
        # Restart if we have been stuck too long
        # --------------------------------------------------------------
        if no_improve_iters >= RESTART_AFTER:
            cur = best.copy()
            flips = max(1, int(PERTURB_FRACTION * n * n))
            for _ in range(flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]
            sign, cur_logdet = np.linalg.slogdet(cur)
            if sign == 0:
                cur_logdet = -np.inf
            no_improve_iters = 0

    # ----------------------------------------------------------------------
    # Final greedy local optimisation (single flips only)
    # ----------------------------------------------------------------------
    cur = best.copy()
    sign, cur_logdet = np.linalg.slogdet(cur)
    if sign == 0:
        cur_logdet = -np.inf

    improved = True
    while improved:
        improved = False
        # random order helps avoid cycling
        indices = [(i, j) for i in range(n) for j in range(n)]
        random.shuffle(indices)
        for (i, j) in indices:
            cur[i, j] = -cur[i, j]
            sign, new_logdet = np.linalg.slogdet(cur)
            if sign == 0:
                new_logdet = -np.inf
            if new_logdet > cur_logdet:
                cur_logdet = new_logdet
                improved = True
            else:
                cur[i, j] = -cur[i, j]   # revert

    # ----------------------------------------------------------------------
    # Return integer ±1 matrix
    # ----------------------------------------------------------------------
    result = cur.astype(np.int8)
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
