# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """Search for a ±1 matrix of order n with a large absolute determinant.

    The algorithm uses a greedy “cofactor‑ascent” heuristic:
    – start from a structured or random matrix,
    – repeatedly flip the interior entry that gives the biggest increase
      in |det| (computed from the cofactor matrix = det·A⁻¹),
    – restart from new random seeds while the overall time budget allows.
    The first row and column are kept all +1 (sign‑flipping rows/columns does
    not affect |det|), which reduces the search space without loss of optimality.
    """
    # -----------------------------------------------------------------
    # Helper utilities
    # -----------------------------------------------------------------
    def normalize(mat):
        """Force the first row and first column to be all +1 by sign‑flipping rows/columns."""
        for i in range(1, n):
            if mat[i, 0] == -1:
                mat[i, :] = -mat[i, :]
        for j in range(1, n):
            if mat[0, j] == -1:
                mat[:, j] = -mat[:, j]
        if mat[0, 0] == -1:
            mat[:, :] = -mat[:, :]
        return mat

    def quadratic_residue_matrix(p):
        """Paley‑type construction using quadratic residues modulo a prime p (p odd)."""
        residues = { (i * i) % p for i in range(1, p) }
        mat = np.empty((p, p), dtype=int)
        for i in range(p):
            for j in range(p):
                diff = (i - j) % p
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # -----------------------------------------------------------------
    # Search parameters
    # -----------------------------------------------------------------
    TIME_LIMIT = 495.0                # seconds – leave a small safety margin
    start_time = time.time()

    best_mat = None
    best_abs_det = -1.0

    # maximum number of greedy flips per restart (prevents pathological loops)
    MAX_FLIPS_PER_RESTART = 500

    # -----------------------------------------------------------------
    # Main random‑restart loop
    # -----------------------------------------------------------------
    while time.time() - start_time < TIME_LIMIT:
        # ---- initialise a candidate matrix ----
        if random.random() < 0.75:
            cand = quadratic_residue_matrix(n)
        else:
            cand = np.random.choice([-1, 1], size=(n, n))
        cand = normalize(cand)

        # ---- compute its determinant (skip singular matrices) ----
        sign, logabs = np.linalg.slogdet(cand.astype(float))
        if sign == 0:
            continue
        det_cur = sign * math.exp(logabs)
        if abs(det_cur) < 1e-12:
            continue

        # ---- greedy cofactor ascent ----
        flips_done = 0
        while flips_done < MAX_FLIPS_PER_RESTART:
            # compute adjugate = det * inv(A)
            try:
                inv_mat = np.linalg.inv(cand.astype(float))
            except np.linalg.LinAlgError:
                # singular – give up on this restart
                break
            adj = det_cur * inv_mat          # adj[i, j] = C_{j,i}

            # evaluate all interior flips in a vectorised fashion
            interior = cand[1:, 1:]                     # shape (n‑1, n‑1)
            cof_sub = adj[1:, 1:].T                     # cofactors C_{i,j} for interior entries
            delta_mat = -2.0 * interior * cof_sub       # change in determinant for each possible flip
            new_det_mat = det_cur + delta_mat
            new_abs_mat = np.abs(new_det_mat)
            improvement_mat = new_abs_mat - abs(det_cur)

            # find the best improving flip
            best_idx = np.unravel_index(np.argmax(improvement_mat), improvement_mat.shape)
            best_imp = improvement_mat[best_idx]

            # tolerance to ignore numerical noise
            if best_imp > 1e-8:
                i = best_idx[0] + 1   # map back to original indices
                j = best_idx[1] + 1
                # apply the flip
                cand[i, j] = -cand[i, j]
                # update determinant using the previously computed delta
                det_cur = det_cur + delta_mat[best_idx]
                flips_done += 1

                # update global best if we have improved
                cur_abs = abs(det_cur)
                if cur_abs > best_abs_det:
                    best_abs_det = cur_abs
                    best_mat = cand.copy()

                # if time is exhausted, break out immediately
                if time.time() - start_time >= TIME_LIMIT:
                    break
                # continue with a fresh adjugate next iteration
                continue
            else:
                # no improving flip exists – local optimum reached
                break

        # after finishing this restart, check if the current matrix beats the best
        cur_abs = abs(det_cur)
        if cur_abs > best_abs_det:
            best_abs_det = cur_abs
            best_mat = cand.copy()

    # -----------------------------------------------------------------
    # Fallback (should never be needed) and final normalisation
    # -----------------------------------------------------------------
    if best_mat is None:
        best_mat = normalize(np.random.choice([-1, 1], size=(n, n)))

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
