# EVOLVE-BLOCK-START
import numpy as np, random, time, math

def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n {±1} matrix with a large absolute determinant.
    Uses a fast hill‑climbing scheme based on the matrix determinant lemma:
    the effect of flipping a single entry can be evaluated from the current
    matrix inverse, allowing O(n²) evaluation of all interior flips.
    Random restarts, occasional random perturbations and a simple cooling
    schedule help to escape local optima.
    """
    # --------------------------------------------------------------
    # Helper utilities
    # --------------------------------------------------------------
    def normalize(mat):
        """Force first row and first column to all +1 by sign‑flipping rows/columns."""
        # Flip rows where the first column is -1
        for i in range(n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        # Flip columns where the first row is -1
        for j in range(n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        # Ensure the (0,0) entry is +1
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    def logdet_float(mat_f):
        """Return log(|det|) of a floating‑point matrix."""
        sign, ld = np.linalg.slogdet(mat_f)
        if sign == 0:
            return -1e300
        return ld

    # --------------------------------------------------------------
    # Main search
    # --------------------------------------------------------------
    start_time = time.time()
    TIME_LIMIT = 470.0                     # seconds; keep margin under 500 s

    best_mat = None
    best_log = -1e300

    # Pre‑compute interior index list (skip first row/col)
    interior = [(i, j) for i in range(1, n) for j in range(1, n)]

    # --------------------------------------------------------------
    # Hill‑climbing from a given start matrix
    # --------------------------------------------------------------
    def hill_climb(start_mat):
        """
        Perform deterministic ascent: repeatedly flip the interior entry that
        yields the largest increase in log‑determinant (computed via the
        determinant‑lemma). Stop when no improving flip exists or time expires.
        """
        mat = normalize(start_mat.copy())
        mat_f = mat.astype(float)
        cur_log = logdet_float(mat_f)

        # Current inverse (used to evaluate flips)
        try:
            inv = np.linalg.inv(mat_f)
        except np.linalg.LinAlgError:
            # Singular start – fall back to a random invertible matrix
            return mat, cur_log

        stagnation = 0
        while True:
            # Time check
            if time.time() - start_time >= TIME_LIMIT:
                break

            # Compute the “ratio” for flipping each interior entry:
            # det(M') = det(M) * (1 - 2 * M[i,j] * inv[j,i])
            mat_int = mat[1:, 1:]                # shape (n-1, n-1)
            inv_T_int = inv.T[1:, 1:]            # inv[j,i] for i,j>0
            ratio = 1.0 - 2.0 * mat_int * inv_T_int

            # Log‑absolute factor; suppress warnings for zeros
            with np.errstate(divide='ignore', invalid='ignore'):
                log_factor = np.log(np.abs(ratio))
            # Replace -inf (zero ratio) with a very negative number
            log_factor = np.where(np.isfinite(log_factor), log_factor, -1e300)

            # Find the best improvement
            max_gain = np.max(log_factor)
            if max_gain <= 1e-12:                # no improving flip
                stagnation += 1
                if stagnation >= 5:
                    break
                # Small random perturbation to try to escape a plateau
                for _ in range(3):
                    i = random.randrange(1, n)
                    j = random.randrange(1, n)
                    mat[i, j] = -mat[i, j]
                mat_f = mat.astype(float)
                cur_log = logdet_float(mat_f)
                try:
                    inv = np.linalg.inv(mat_f)
                except np.linalg.LinAlgError:
                    # Revert if we accidentally hit singularity
                    for _ in range(3):
                        mat[i, j] = -mat[i, j]
                    mat_f = mat.astype(float)
                    inv = np.linalg.inv(mat_f)
                continue

            # Apply the best flip
            idx_flat = np.argmax(log_factor)
            i_rel, j_rel = np.unravel_index(idx_flat, ratio.shape)
            i_flip = i_rel + 1
            j_flip = j_rel + 1
            mat[i_flip, j_flip] = -mat[i_flip, j_flip]
            cur_log += max_gain

            # Re‑compute inverse (exact, cheap for 29×29)
            mat_f = mat.astype(float)
            try:
                inv = np.linalg.inv(mat_f)
            except np.linalg.LinAlgError:
                # Flip led to singular matrix – revert and stop this climb
                mat[i_flip, j_flip] = -mat[i_flip, j_flip]
                break
            stagnation = 0

        return mat, cur_log

    # --------------------------------------------------------------
    # Random restarts until time runs out
    # --------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # 50 % chance to start from a random matrix, 50 % from a quadratic‑residue seed
        if random.random() < 0.5:
            start = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        else:
            # Paley‑type construction based on quadratic residues (works for any odd prime)
            residues = set((k * k) % n for k in range(1, n))
            start = np.empty((n, n), dtype=np.int8)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    start[i, j] = 1 if diff in residues else -1

        mat_opt, log_opt = hill_climb(start)

        if log_opt > best_log:
            best_log = log_opt
            best_mat = mat_opt.copy()

        # Occasionally perform a cheap “global” move: flip an interior row and the
        # corresponding column (does not change |det|), then continue hill‑climbing.
        if random.random() < 0.05 and best_mat is not None:
            idx = random.randrange(1, n)
            best_mat[idx, :] = -best_mat[idx, :]
            best_mat[:, idx] = -best_mat[:, idx]
            # Re‑normalise and continue climbing from this perturbed state
            mat_opt, log_opt = hill_climb(best_mat)
            if log_opt > best_log:
                best_log = log_opt
                best_mat = mat_opt.copy()

    # --------------------------------------------------------------
    # Return the best matrix found (ensure normalisation)
    # --------------------------------------------------------------
    if best_mat is None:
        best_mat = normalize(np.random.choice([-1, 1], size=(n, n)).astype(np.int8))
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
