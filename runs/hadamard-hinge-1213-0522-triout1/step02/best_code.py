# EVOLVE-BLOCK-START
import numpy as np, time, math

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n ±1 matrix with a large absolute determinant.
    Uses a Legendre‑symbol seed, greedy single‑flip hill‑climbing with
    Sherman‑Morrison updates, and occasional random perturbations /
    simulated‑annealing style shakes to escape local optima.
    """
    # ------------------------------------------------------------------
    # Helper: Legendre‑symbol seed matrix (quadratic residues)
    # ------------------------------------------------------------------
    def legendre_start(size: int):
        """Return a size×size ±1 matrix based on quadratic residues modulo size."""
        residues = { (i * i) % size for i in range(1, size) }  # non‑zero residues
        M = np.empty((size, size), dtype=np.int8)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                M[i, j] = 1 if diff in residues else -1
        return M

    # ------------------------------------------------------------------
    # Helper: Normalise so first row and column are all +1 (det magnitude unchanged)
    # ------------------------------------------------------------------
    def normalize(M: np.ndarray):
        # Make first column +1
        row_signs = M[:, 0].copy()
        M = M * row_signs[:, None]
        # Make first row +1
        col_signs = M[0, :].copy()
        M = M * col_signs[None, :]
        return M

    # ------------------------------------------------------------------
    # Greedy hill‑climbing using Sherman‑Morrison inverse updates
    # ------------------------------------------------------------------
    def hill_climb(mat_int, inv_mat, logabs):
        """Improve matrix by repeatedly flipping the entry that most increases |det|."""
        while True:
            # factor[i,j] = 1 - 2 * a_ij * inv[j,i]
            factor = 1.0 - 2.0 * mat_int * inv_mat.T
            abs_factor = np.abs(factor)
            improvement = abs_factor - 1.0
            eps = 1e-12
            mask = improvement > eps
            if not np.any(mask):
                break
            # Choose the flip with maximal |factor|
            candidate = np.where(mask, abs_factor, -np.inf)
            flat = int(np.argmax(candidate))
            i, j = divmod(flat, n)
            best_factor = factor[i, j]          # guaranteed |best_factor| > 1
            # Apply the flip
            s_old = mat_int[i, j]
            mat_int[i, j] = -s_old
            # Update log‑determinant
            logabs += math.log(abs(best_factor))
            # Sherman‑Morrison update of the inverse
            col_i = inv_mat[:, i].copy()
            row_j = inv_mat[j, :].copy()
            denom = best_factor
            inv_mat = inv_mat - ((-2.0 * s_old) * np.outer(col_i, row_j)) / denom
        return mat_int, inv_mat, logabs

    # ------------------------------------------------------------------
    # Initialise random generator and bookkeeping
    # ------------------------------------------------------------------
    TIME_LIMIT = 480.0              # seconds – leave a safety margin
    start_time = time.time()
    rng = np.random.default_rng(123456789)

    best_mat = None
    best_logabs = -math.inf

    # Baseline from the Legendre seed (no perturbation)
    baseline = normalize(legendre_start(n))
    bas_float = baseline.astype(np.float64)
    sign, logdet = np.linalg.slogdet(bas_float)
    if sign != 0:
        best_mat = baseline.copy()
        best_logabs = logdet

    # Helper: compute inverse and log‑det from an integer matrix, safe‑guarding singularity
    def init_state(mat_int):
        mat_float = mat_int.astype(np.float64)
        sign, logdet = np.linalg.slogdet(mat_float)
        if sign == 0:
            return None, None, None
        try:
            inv = np.linalg.inv(mat_float)
        except np.linalg.LinAlgError:
            return None, None, None
        return mat_int.copy(), inv, logdet

    # ------------------------------------------------------------------
    # Main search loop: repeated restarts with occasional perturbations
    # ------------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # Either perturb the current best (70 % chance) or start from a fresh Legendre seed
        if best_mat is not None and rng.random() < 0.7:
            cur_int = best_mat.copy()
            max_perturb = n * n // 7 + 1      # ≈15 % of entries
        else:
            cur_int = normalize(legendre_start(n))
            max_perturb = n * n // 5 + 1      # up to ≈20 % of entries

        # Apply a modest random perturbation
        num_perturb = rng.integers(0, max_perturb)
        for _ in range(num_perturb):
            i = rng.integers(0, n)
            j = rng.integers(0, n)
            cur_int[i, j] = -cur_int[i, j]

        cur_int, cur_inv, cur_logabs = init_state(cur_int)
        if cur_int is None:
            continue

        # Greedy improvement phase
        cur_int, cur_inv, cur_logabs = hill_climb(cur_int, cur_inv, cur_logabs)

        # ------------------------------------------------------------------
        # Short “shake” phase: random flips with a simple simulated‑annealing acceptance,
        # followed by another greedy climb. Helps escape shallow local optima.
        # ------------------------------------------------------------------
        shake_trials = 0
        while shake_trials < 5 and (time.time() - start_time) < TIME_LIMIT:
            i = rng.integers(0, n)
            j = rng.integers(0, n)
            s_old = cur_int[i, j]
            factor = 1.0 - 2.0 * s_old * cur_inv[j, i]
            if factor == 0.0:
                shake_trials += 1
                continue
            accept = False
            if abs(factor) > 1.0:
                accept = True
            else:
                # Temperature decays quickly; higher T makes acceptance more likely
                T = max(0.5 * (0.8 ** shake_trials), 1e-3)
                prob = abs(factor) ** (1.0 / T)
                if rng.random() < prob:
                    accept = True
            if accept:
                # Apply the flip (Sherman‑Morrison)
                cur_int[i, j] = -s_old
                cur_logabs += math.log(abs(factor))
                col_i = cur_inv[:, i].copy()
                row_j = cur_inv[j, :].copy()
                cur_inv = cur_inv - ((-2.0 * s_old) * np.outer(col_i, row_j)) / factor
                # After a successful flip, finish with greedy hill‑climb again
                cur_int, cur_inv, cur_logabs = hill_climb(cur_int, cur_inv, cur_logabs)
            shake_trials += 1

        # Record the best matrix found so far
        if cur_logabs > best_logabs:
            best_logabs = cur_logabs
            best_mat = cur_int.copy()

    # ------------------------------------------------------------------
    # Final normalisation (first row/column all +1) – does not affect |det|
    # ------------------------------------------------------------------
    if best_mat is None:
        # Extremely unlikely – fall back to a random ±1 matrix
        best_mat = rng.choice([-1, 1], size=(n, n), dtype=np.int8)
        best_mat = normalize(best_mat)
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
