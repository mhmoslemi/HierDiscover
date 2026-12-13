# EVOLVE-BLOCK-START
import numpy as np, time, math

def construct_hadamard_matrix(n=29):
    """Construct an n×n ±1 matrix with a large absolute determinant.

    The algorithm combines deterministic seeds (Legendre‑symbol matrix and a
    Sylvester Hadamard sub‑matrix) with stochastic perturbations and a greedy
    hill‑climbing optimiser that uses Sherman‑Morrison updates for cheap
    determinant‑gain evaluation.
    """
    # ----------------------------------------------------------------------
    # Helper: Legendre‑symbol seed (quadratic‑residue construction)
    # ----------------------------------------------------------------------
    def legendre_start(size: int) -> np.ndarray:
        residues = {(i * i) % size for i in range(1, size)}    # non‑zero residues
        mask = np.zeros(size, dtype=bool)
        for r in residues:
            mask[r] = True
        M = np.empty((size, size), dtype=np.int8)
        idx = np.arange(size)
        for i in range(size):
            diffs = (i - idx) % size
            M[i, :] = np.where(mask[diffs], 1, -1)
        return M

    # ----------------------------------------------------------------------
    # Helper: Sylvester Hadamard matrix (order is a power of two)
    # ----------------------------------------------------------------------
    def sylvester(order: int) -> np.ndarray:
        H = np.array([[1]], dtype=np.int8)
        while H.shape[0] < order:
            H = np.block([[H, H],
                          [H, -H]])
        return H

    # ----------------------------------------------------------------------
    # Helper: Normalise – make first row and column all +1 (does not change |det|)
    # ----------------------------------------------------------------------
    def normalize(M: np.ndarray) -> np.ndarray:
        row_signs = M[:, 0].copy()
        M = M * row_signs[:, None]
        col_signs = M[0, :].copy()
        M = M * col_signs[None, :]
        return M

    # ----------------------------------------------------------------------
    # Greedy hill‑climbing using Sherman‑Morrison rank‑1 updates
    # ----------------------------------------------------------------------
    def hill_climb(cur_int: np.ndarray):
        n_loc = cur_int.shape[0]
        cur_float = cur_int.astype(np.float64)
        sign, logdet = np.linalg.slogdet(cur_float)
        if sign == 0:
            return cur_int, -math.inf
        cur_inv = np.linalg.inv(cur_float)
        cur_logabs = logdet

        flips = 0
        RECOMPUTE_EVERY = 40
        eps = 1e-12

        while True:
            # factor = det' / det for flipping entry (i,j)
            factor = 1.0 - 2.0 * cur_int * cur_inv.T
            abs_factor = np.abs(factor)
            mask = abs_factor > (1.0 + eps)          # improvement possible?
            if not np.any(mask):
                break

            # choose the flip giving the biggest multiplicative gain
            candidate = np.where(mask, abs_factor, -np.inf)
            flat = int(np.argmax(candidate))
            i, j = divmod(flat, n_loc)
            best_factor = factor[i, j]                # |best_factor| > 1
            s_old = cur_int[i, j]

            # update log‑determinant
            cur_logabs += math.log(abs(best_factor))

            # Sherman‑Morrison update of the inverse after the flip
            col_i = cur_inv[:, i].copy()
            row_j = cur_inv[j, :].copy()
            cur_inv = cur_inv - ((-2.0 * s_old) * np.outer(col_i, row_j)) / best_factor

            # apply the sign flip
            cur_int[i, j] = -s_old

            flips += 1
            if flips % RECOMPUTE_EVERY == 0:
                # refresh to avoid numeric drift
                cur_float = cur_int.astype(np.float64)
                sign, logdet = np.linalg.slogdet(cur_float)
                if sign == 0:
                    break
                cur_inv = np.linalg.inv(cur_float)
                cur_logabs = logdet

        return cur_int, cur_logabs

    # ----------------------------------------------------------------------
    # Prepare deterministic seeds
    # ----------------------------------------------------------------------
    legendre_seed = normalize(legendre_start(n))

    # Sylvester seed – use the top‑left n×n sub‑matrix of a Hadamard of size
    # the next power of two ≥ n.
    syl_full = sylvester(1 << (n - 1).bit_length())
    sylvester_seed = normalize(syl_full[:n, :n])

    seeds = [legendre_seed, sylvester_seed]

    # ----------------------------------------------------------------------
    # Stochastic search loop (time‑bounded)
    # ----------------------------------------------------------------------
    rng = np.random.default_rng()
    TIME_LIMIT = 495.0               # seconds, safely under the 500 s budget
    start_time = time.time()

    best_mat = None
    best_logabs = -math.inf

    while True:
        if time.time() - start_time >= TIME_LIMIT:
            break

        # --------------------------------------------------------------
        # Choose a starting configuration
        # --------------------------------------------------------------
        if best_mat is not None and rng.random() < 0.5:
            # Slightly perturb the current best solution
            cur_int = best_mat.copy()
            max_perturb = max(1, n * n // 20)          # ≈ 5 % of entries
        else:
            # Start from a deterministic seed and add random noise
            seed = seeds[rng.integers(len(seeds))]
            cur_int = seed.copy()
            max_perturb = max(1, n * n // 7)           # ≈ 15 % of entries

        # apply a random number of sign flips (the perturbation)
        num_perturb = rng.integers(0, max_perturb + 1)
        for _ in range(num_perturb):
            i = rng.integers(0, n)
            j = rng.integers(0, n)
            cur_int[i, j] = -cur_int[i, j]

        # --------------------------------------------------------------
        # Local optimisation
        # --------------------------------------------------------------
        cur_int, cur_logabs = hill_climb(cur_int)

        # keep the best matrix seen so far
        if cur_logabs > best_logabs:
            best_logabs = cur_logabs
            best_mat = cur_int.copy()

        # Occasionally launch a completely random start to increase diversity
        if best_mat is not None and rng.random() < 0.07:
            cur_int = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
            cur_int, cur_logabs = hill_climb(cur_int)
            if cur_logabs > best_logabs:
                best_logabs = cur_logabs
                best_mat = cur_int.copy()

    # ----------------------------------------------------------------------
    # Fallback (practically never reached)
    # ----------------------------------------------------------------------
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
