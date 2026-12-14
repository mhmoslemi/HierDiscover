# EVOLVE-BLOCK-START
"""Improved maximal determinant construction for n=29 using greedy entry flips guided by cofactor values."""

import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """Return an n×n matrix with entries ±1 that (heuristically) maximizes |det|.

    The routine is tailored for n=29 (the size used by the evaluator). It
    starts from a quadratic‑residue matrix (a classic Paley‑type construction),
    then repeatedly applies greedy single‑entry flips that increase the absolute
    determinant. Cofactor information, obtained from the matrix inverse,
    tells exactly how each flip will affect the determinant, allowing a fast
    “best‑improvement” step. The process is repeated with many random restarts
    within the allotted time budget.
    """
    # ------------------------------------------------------------------
    # Helper: quadratic‑residue matrix (Legendre symbol based)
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
    # Helper: log‑absolute determinant (robust for comparison)
    # ------------------------------------------------------------------
    def log_abs_det(mat):
        sign, logabs = np.linalg.slogdet(mat.astype(float))
        return -np.inf if sign == 0 else logabs

    # ------------------------------------------------------------------
    # Main search
    # ------------------------------------------------------------------
    best_mat = None
    best_log = -np.inf
    start_time = time.time()
    max_time = 470.0                     # safety margin before the 500 s limit

    # The search budget is split into many short restarts.
    while time.time() - start_time < max_time:
        # ---- 1. Initialise a randomised quadratic‑residue matrix ----------
        cur = quadratic_residue_matrix(n)

        # Randomly flip signs of whole rows/columns – this does not affect
        # |det| but changes the cofactor pattern, aiding exploration.
        for i in range(n):
            if random.random() < 0.5:
                cur[i, :] = -cur[i, :]
            if random.random() < 0.5:
                cur[:, i] = -cur[:, i]

        # Apply a few random single‑entry flips to diversify the start.
        for _ in range(n):
            i, j = random.randrange(n), random.randrange(n)
            cur[i, j] = -cur[i, j]

        # ---- 2. Greedy hill‑climbing using cofactors --------------------
        while True:
            A = cur.astype(float)
            try:
                det = np.linalg.det(A)
                if det == 0.0:
                    break
                inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                break

            cur_abs = abs(det)

            # Cofactor matrix C where flipping entry a_ij changes det by
            #   Δ = -2 * a_ij * C_{ij}
            cof = (det * inv).T                     # shape (n,n)

            # Vectorised evaluation of every possible single flip.
            # new_det = det - 2 * cur * cof
            new_det = det - 2.0 * cur * cof
            new_abs = np.abs(new_det)

            # Guard against NaNs/Infs that may arise from extreme values.
            # Treat such entries as non‑improving.
            mask = np.isfinite(new_abs)
            if not np.any(mask):
                break
            gains = np.where(mask, new_abs - cur_abs, -np.inf)

            max_gain = np.max(gains)
            if max_gain > 1e-12:                     # a genuine improvement
                i_best, j_best = np.unravel_index(np.argmax(gains), gains.shape)
                cur[i_best, j_best] = -cur[i_best, j_best]
                continue  # continue hill‑climbing

            # No improving single flip exists – try a tiny stochastic
            # perturbation to possibly escape local optima.
            perturb_success = False
            for _ in range(3):
                i, j = random.randrange(n), random.randrange(n)
                cur[i, j] = -cur[i, j]                # tentative flip
                det2 = np.linalg.det(cur.astype(float))
                if abs(det2) > cur_abs:
                    perturb_success = True
                    break
                else:
                    cur[i, j] = -cur[i, j]            # revert
            if not perturb_success:
                break  # local optimum reached

        # ---- 3. Record the best matrix found so far --------------------
        cur_log = log_abs_det(cur)
        if cur_log > best_log:
            best_log = cur_log
            best_mat = cur.copy()

        # Early exit if we have already reached 99 % of the Hadamard bound.
        hadamard_log = (n / 2.0) * math.log(n)   # log of n^{n/2}
        if best_log >= 0.99 * hadamard_log:
            break

    # As a fallback (should never happen) we return a random ±1 matrix.
    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=(n, n)).astype(int)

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
