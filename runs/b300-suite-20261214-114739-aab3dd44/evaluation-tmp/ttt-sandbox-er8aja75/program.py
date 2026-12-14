# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a (locally) maximised
    determinant using a steepest‑ascent search guided by the exact
    determinant‑update formula.  The algorithm starts from the quadratic‑
    residue construction (Legendre) and repeatedly flips the entry that
    gives the largest multiplicative increase in |det|.  When no single‑
    entry improves the determinant, a small random perturbation is applied
    to escape the local optimum.
    """
    size = n

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    # For a prime order p the quadratic residues give a good starter.
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)  # ensure 0 is not treated as a residue
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Ensure the matrix is invertible; if not, fall back to a random matrix.
    try:
        sign, cur_log = np.linalg.slogdet(mat.astype(float))
        cur_inv = np.linalg.inv(mat.astype(float))
        if sign == 0:
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        mat = np.ones((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                if i != j:
                    mat[i, j] = random.choice((-1, 1))
        sign, cur_log = np.linalg.slogdet(mat.astype(float))
        cur_inv = np.linalg.inv(mat.astype(float))

    best_mat = mat.copy()
    best_log = cur_log

    start_time = time.time()
    TIME_BUDGET = 460.0  # seconds, stay safely below the 500 s hard limit

    # ----- Main optimisation loop -----
    while time.time() - start_time < TIME_BUDGET:
        # Evaluate the effect of flipping every entry using the determinant lemma:
        # det(B) = det(A) * (1 - 2*a_ij * A⁻¹_{j,i})
        # The change in log|det| is log|1 - 2*a_ij * inv[j,i]|.
        best_delta = 0.0
        best_pos = None

        for i in range(size):
            row = mat[i]
            for j in range(size):
                aij = row[j]
                factor = 1.0 - 2.0 * aij * cur_inv[j, i]
                if factor == 0.0:
                    continue  # would make the matrix singular
                delta = math.log(abs(factor))
                if delta > best_delta:
                    best_delta = delta
                    best_pos = (i, j)

        if best_delta > 0.0 and best_pos is not None:
            # Apply the best improving flip.
            i, j = best_pos
            mat[i, j] = -mat[i, j]
            cur_log += best_delta
            # Recompute inverse; if something goes wrong, revert.
            try:
                cur_inv = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                # Revert the flip and skip this improvement.
                mat[i, j] = -mat[i, j]
                cur_log -= best_delta
                continue
            # Record if this is the best overall.
            if cur_log > best_log:
                best_log = cur_log
                best_mat = mat.copy()
            continue

        # ----- No improving single flip: random perturbation -----
        perturbed = False
        for _ in range(5):  # try a few times to obtain a non‑singular matrix
            trial = mat.copy()
            # Flip a modest number of entries (1 .. size//2)
            k = random.randint(1, max(1, size // 2))
            for __ in range(k):
                i = random.randrange(size)
                j = random.randrange(size)
                trial[i, j] = -trial[i, j]

            sign, logabs = np.linalg.slogdet(trial.astype(float))
            if sign != 0.0:
                # Accept this perturbation.
                mat = trial
                cur_log = logabs
                cur_inv = np.linalg.inv(trial.astype(float))
                perturbed = True
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = mat.copy()
                break
        if not perturbed:
            # Could not find a non‑singular perturbation; exit early.
            break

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
