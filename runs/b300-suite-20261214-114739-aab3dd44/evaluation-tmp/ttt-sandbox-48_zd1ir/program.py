# EVOLVE-BLOCK-START
"""Hill‑climbing construction of a ±1 matrix of order 29 with large determinant.

The algorithm starts from a structured quadratic‑residue matrix (a good
baseline) and then repeatedly flips single entries that give the greatest
increase of |det|.  The effect of flipping entry (i,j) can be evaluated
exactly from the current inverse matrix:

    det(M′) = det(M)·(1 − 2·M[i,j]·(M⁻¹)[j,i]).

After each accepted flip the inverse is recomputed (the matrix is only
29×29, so this is cheap).  When no improving flip exists we restart from a
new random matrix (or a lightly perturbed copy of the current best) until
the time budget (≈ 480 s) is exhausted.  The best matrix found is returned.
"""

import numpy as np
import time
import random

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 that (heuristically) maximises
    |det|.  The implementation is specialised for n=29 (the only size used
    by the evaluator) but works for any n≥1.

    Returns:
        np.ndarray of shape (n, n) with dtype int containing -1 and +1.
    """
    # ------------------------------------------------------------------
    # Helper: quadratic‑residue matrix (good deterministic start for prime n)
    # ------------------------------------------------------------------
    def quadratic_residue_matrix(size):
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    if n != 29:
        # For other sizes fall back to a simple random matrix.
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    TIME_LIMIT = 480.0                     # seconds – leave margin for wrapper
    start_time = time.time()

    best_mat = None
    best_det_abs = -1.0

    # ------------------------------------------------------------------
    # Core routine: greedy hill‑climbing using exact determinant updates
    # ------------------------------------------------------------------
    def hill_climb(start_mat):
        """
        Greedily flip the single entry that yields the largest increase of
        |det| until no improving flip exists or time runs out.
        Returns (final_matrix, final_det, final_inverse) or (None, None, None)
        if the start matrix is singular.
        """
        M = start_mat.astype(int)

        # Initial determinant and inverse (float).  Singular start is rejected.
        det = float(np.linalg.det(M.astype(float)))
        if abs(det) < 1e-12:
            return None, None, None
        try:
            inv = np.linalg.inv(M.astype(float))
        except np.linalg.LinAlgError:
            return None, None, None

        # Greedy improvement loop
        while True:
            # Abort early if overall time budget is exhausted.
            if time.time() - start_time >= TIME_LIMIT:
                break

            # factor_ij = 1 - 2 * M[i,j] * (M^{-1})[j,i]
            factor = 1.0 - 2.0 * M * inv.T           # shape (n, n) float
            abs_factor = np.abs(factor)

            # We need |factor| > 1 to increase |det|
            mask = abs_factor > (1.0 + 1e-12)
            if not np.any(mask):
                break

            # Choose the entry giving the largest |factor|
            # Use -inf for non‑candidates so argmax ignores them.
            candidate_vals = np.where(mask, abs_factor, -np.inf)
            flat_index = int(np.argmax(candidate_vals))
            i, j = divmod(flat_index, n)
            chosen_factor = factor[i, j]

            # Apply the flip
            M[i, j] = -M[i, j]

            # Re‑compute determinant and inverse for the new matrix.
            # (Both are cheap for 29×29.)
            det = float(np.linalg.det(M.astype(float)))
            if abs(det) < 1e-12:     # became singular – revert and stop this climb
                M[i, j] = -M[i, j]   # undo
                break
            try:
                inv = np.linalg.inv(M.astype(float))
            except np.linalg.LinAlgError:
                # Numerical issues – revert and stop.
                M[i, j] = -M[i, j]
                break

        return M, det, inv

    # ------------------------------------------------------------------
    # 1️⃣ Deterministic start based on quadratic residues
    # ------------------------------------------------------------------
    base_mat = quadratic_residue_matrix(n)
    mat, det, _ = hill_climb(base_mat)
    if mat is not None:
        det_abs = abs(det)
        if det_abs > best_det_abs:
            best_det_abs = det_abs
            best_mat = mat.copy()

    # ------------------------------------------------------------------
    # 2️⃣ Repeated random (or perturbed) restarts until time runs out
    # ------------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # Occasionally perturb the current best matrix instead of a fresh random one.
        if best_mat is not None and random.random() < 0.5:
            start = best_mat.copy()
            # Flip a small random number of entries (1‑4) to create a new neighbourhood.
            for _ in range(random.randint(1, 4)):
                ii = random.randrange(n)
                jj = random.randrange(n)
                start[ii, jj] = -start[ii, jj]
        else:
            start = np.random.choice([-1, 1], size=(n, n)).astype(int)

        mat, det, _ = hill_climb(start)
        if mat is None:
            continue   # singular start – try another

        det_abs = abs(det)
        if det_abs > best_det_abs:
            best_det_abs = det_abs
            best_mat = mat.copy()

        # Early‑exit heuristic: if we already reach ~75 % of the Hadamard bound,
        # and we have spent most of the budget, stop searching.
        bound = n ** (n / 2.0)                # theoretical Hadamard bound for n
        if best_det_abs / bound > 0.75 and (time.time() - start_time) > TIME_LIMIT * 0.9:
            break

    # ------------------------------------------------------------------
    # Fallback (should never be needed)
    # ------------------------------------------------------------------
    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=(n, n)).astype(int)

    # Ensure the returned matrix has integer dtype with values exactly -1 or +1.
    return best_mat.astype(int)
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
