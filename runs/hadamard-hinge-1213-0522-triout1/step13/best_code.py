# EVOLVE-BLOCK-START
import numpy as np, math, time

def construct_hadamard_matrix(n=29):
    """Construct an n×n ±1 matrix with a large absolute determinant.

    This implementation builds several deterministic seed matrices, then
    performs a time‑bounded stochastic search that repeatedly perturbs a
    candidate, refines it with a greedy Sherman‑Morrison hill‑climber and
    occasionally explores more aggressive moves (strong perturbations,
    random restarts and row/column permutations).  The best matrix found
    within the time limit is returned, normalized so that the first row
    and column consist entirely of +1.
    """
    # ------------------------------------------------------------------
    # Helper: Normalise matrix (first row & column all +1)
    # ------------------------------------------------------------------
    def normalize(M: np.ndarray) -> np.ndarray:
        # Flip rows where first column is -1
        row_signs = M[:, 0].copy()
        M = M * row_signs[:, None]
        # Flip columns where first row is -1
        col_signs = M[0, :].copy()
        M = M * col_signs[None, :]
        return M

    # ------------------------------------------------------------------
    # Helper: Legendre‑symbol seed (quadratic‑residue construction)
    # ------------------------------------------------------------------
    def legendre_start(size: int) -> np.ndarray:
        residues = {(i * i) % size for i in range(1, size)}
        mask = np.zeros(size, dtype=bool)
        for r in residues:
            mask[r] = True
        idx = np.arange(size)
        M = np.empty((size, size), dtype=np.int8)
        for i in range(size):
            diffs = (i - idx) % size
            M[i, :] = np.where(mask[diffs], 1, -1)
        return M

    # ------------------------------------------------------------------
    # Helper: Sylvester Hadamard matrix (order a power of two)
    # ------------------------------------------------------------------
    def sylvester(order: int) -> np.ndarray:
        H = np.array([[1]], dtype=np.int8)
        while H.shape[0] < order:
            H = np.block([[H, H],
                          [H, -H]])
        return H

    # ------------------------------------------------------------------
    # Helper: Random circulant matrix (row i = row0 shifted i positions)
    # ------------------------------------------------------------------
    def random_circulant(rng, size: int) -> np.ndarray:
        first = rng.choice([-1, 1], size=size).astype(np.int8)
        M = np.empty((size, size), dtype=np.int8)
        for i in range(size):
            M[i] = np.roll(first, i)
        return M

    # ------------------------------------------------------------------
    # Greedy hill‑climbing with Sherman‑Morrison rank‑1 updates
    # ------------------------------------------------------------------
    def hill_climb(cur_int: np.ndarray):
        """Perform deterministic greedy hill climbing on cur_int.

        Returns the improved matrix and the log‑absolute determinant.
        """
        nloc = cur_int.shape[0]
        # Initial determinant (log‑abs) and inverse
        cur_float = cur_int.astype(np.float64)
        sign, logdet = np.linalg.slogdet(cur_float)
        if sign == 0:
            # Singular start – give up early
            return cur_int, -math.inf
        cur_inv = np.linalg.inv(cur_float)
        cur_logabs = logdet

        eps = 1e-12
        flips = 0
        RECOMPUTE_EVERY = 20   # recompute from scratch periodically for numerical stability

        while True:
            # Factor = det' / det when flipping entry (i,j)
            factor = 1.0 - 2.0 * cur_int * cur_inv.T   # shape (n, n)
            abs_factor = np.abs(factor)

            # Look for any flip that strictly increases |det|
            mask = abs_factor > (1.0 + eps)
            if not np.any(mask):
                break

            # Choose the flip with the largest improvement
            candidate = np.where(mask, abs_factor, -np.inf)
            flat = int(np.argmax(candidate))
            i, j = divmod(flat, nloc)
            best_factor = factor[i, j]          # |best_factor| > 1
            s_old = cur_int[i, j]

            # Update log‑determinant
            cur_logabs += math.log(abs(best_factor))

            # Sherman‑Morrison rank‑1 update of the inverse
            delta = -2.0 * s_old                # = new entry - old entry
            col_i = cur_inv[:, i].copy()
            row_j = cur_inv[j, :].copy()
            cur_inv = cur_inv - (delta * np.outer(col_i, row_j)) / best_factor

            # Apply the sign flip
            cur_int[i, j] = -s_old
            flips += 1

            # Periodic full recompute to avoid drift
            if flips % RECOMPUTE_EVERY == 0:
                cur_float = cur_int.astype(np.float64)
                sign, logdet = np.linalg.slogdet(cur_float)
                if sign == 0:
                    break
                cur_inv = np.linalg.inv(cur_float)
                cur_logabs = logdet

        return cur_int, cur_logabs

    # ------------------------------------------------------------------
    # Prepare deterministic seeds and RNG
    # ------------------------------------------------------------------
    rng = np.random.default_rng()

    legendre_seed = normalize(legendre_start(n))
    syl_full = sylvester(1 << (n - 1).bit_length())   # smallest power of two ≥ n
    sylvester_seed = normalize(syl_full[:n, :n])
    circulant_seed = normalize(random_circulant(rng, n))

    seeds = [legendre_seed, sylvester_seed, circulant_seed]

    # ------------------------------------------------------------------
    # Stochastic search loop (time‑bounded)
    # ------------------------------------------------------------------
    TIME_LIMIT = 495.0               # seconds (margin below 500 s)
    start_time = time.time()

    best_mat = None
    best_logabs = -math.inf

    # Theoretical Hadamard bound for a quick early‑stop hint
    max_possible_log = (n / 2.0) * math.log(n)

    while True:
        if time.time() - start_time >= TIME_LIMIT:
            break

        # --------------------------------------------------------------
        # Choose a starting configuration
        # --------------------------------------------------------------
        if best_mat is not None and rng.random() < 0.55:
            # Start from current best with a modest perturbation
            cur = best_mat.copy()
            # Occasionally also permute rows/cols (preserving first index)
            if rng.random() < 0.30:
                perm = np.arange(n)
                rng.shuffle(perm[1:])   # keep index 0 fixed for normalization
                cur = cur[perm][:, perm]
            max_perturb = max(1, n * n // 15)   # ≈ 6 %
        else:
            # Start from a deterministic seed, apply a larger perturbation
            seed = seeds[rng.integers(len(seeds))]
            cur = seed.copy()
            max_perturb = max(1, n * n // 6)    # ≈ 15 %

        # Apply a random number of sign flips (the perturbation)
        num_perturb = rng.integers(0, max_perturb + 1)
        if num_perturb:
            idxs = rng.integers(0, n * n, size=num_perturb)
            rows = idxs // n
            cols = idxs % n
            cur[rows, cols] = -cur[rows, cols]

        # --------------------------------------------------------------
        # Local optimisation (greedy hill climbing)
        # --------------------------------------------------------------
        cur, cur_logabs = hill_climb(cur)

        # Normalise before comparison (does not affect absolute determinant)
        cur = normalize(cur)

        # Keep the best matrix seen so far
        if cur_logabs > best_logabs:
            best_logabs = cur_logabs
            best_mat = cur.copy()
            # Early stop if we are extremely close to the theoretical bound
            if best_logabs > max_possible_log - 0.05:   # within ~5 % of bound in log‑scale
                break

        # --------------------------------------------------------------
        # Occasionally launch a completely random start to diversify
        # --------------------------------------------------------------
        if rng.random() < 0.07:
            cur_rand = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
            cur_rand, rand_logabs = hill_climb(cur_rand)
            cur_rand = normalize(cur_rand)
            if rand_logabs > best_logabs:
                best_logabs = rand_logabs
                best_mat = cur_rand.copy()

        # --------------------------------------------------------------
        # Occasionally perform a stronger perturbation of the current best
        # --------------------------------------------------------------
        if best_mat is not None and rng.random() < 0.18:
            cur_big = best_mat.copy()
            # Strong perturbation up to ~30 % of entries
            big_perturb = rng.integers(n * n // 10, n * n // 3 + 1)
            idxs = rng.choice(n * n, size=big_perturb, replace=False)
            rows = idxs // n
            cols = idxs % n
            cur_big[rows, cols] = -cur_big[rows, cols]
            cur_big, cur_big_logabs = hill_climb(cur_big)
            cur_big = normalize(cur_big)
            if cur_big_logabs > best_logabs:
                best_logabs = cur_big_logabs
                best_mat = cur_big.copy()

    # ------------------------------------------------------------------
    # Fallback in the unlikely event no matrix was found
    # ------------------------------------------------------------------
    if best_mat is None:
        best_mat = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
    else:
        best_mat = normalize(best_mat)

    return best_mat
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
