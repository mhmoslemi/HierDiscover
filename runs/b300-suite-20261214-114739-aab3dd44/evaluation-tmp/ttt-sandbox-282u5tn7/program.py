# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 that has a large absolute determinant.
    The algorithm proceeds as follows:
      1. Initialise with a Paley‑type quadratic‑residue matrix (exact for n=29).
      2. Perform a greedy local search: repeatedly flip a single entry if the flip
         strictly increases |det|, using the matrix determinant lemma for fast
         evaluation (the determinant ratio for flipping A[i,j] is
         1 − 2·A[i,j]·(A⁻¹)[j,i]).
      3. When no single‑flip improvement exists, apply a modest random
         perturbation (≈4% of the entries) to escape the local optimum and
         resume the greedy climb.
    The process is repeated until the allocated time budget (≈480 s) is exhausted.
    The best matrix encountered is returned.
    """
    # ----------------------------------------------------------------------
    # 1. Paley‑type start (exact for n=29, a prime ≡ 1 (mod 4))
    # ----------------------------------------------------------------------
    def paley_start():
        qr = {(i * i) % n for i in range(1, n)}          # non‑zero quadratic residues
        mat = np.empty((n, n), dtype=np.int8)
        for i in range(n):
            for j in range(n):
                diff = (i - j) % n
                mat[i, j] = 1 if diff in qr else -1
        return mat

    # ----------------------------------------------------------------------
    # 2. Obtain an invertible starting matrix
    # ----------------------------------------------------------------------
    cur = paley_start()
    # Guard against singularity (very unlikely for the Paley matrix, but safe)
    while True:
        sign, _ = np.linalg.slogdet(cur.astype(float))
        if sign != 0:
            break
        cur = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # Initialise bookkeeping structures
    sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
    cur_inv = np.linalg.inv(cur.astype(float))
    best = cur.copy()
    best_logdet = cur_logdet

    # ----------------------------------------------------------------------
    # 3. Main optimisation loop (greedy + random perturbation)
    # ----------------------------------------------------------------------
    start_time = time.time()
    max_seconds = 480.0                         # leave a safety margin below 500 s

    while time.time() - start_time < max_seconds:
        # ---- Greedy phase: look for a single‑entry flip that raises |det| ----
        # Ratio of determinants after flipping A[i,j]:
        #   det(new) / det(old) = 1 - 2 * A[i,j] * (A⁻¹)[j,i]
        ratio = 1.0 - 2.0 * cur.astype(np.float64) * cur_inv.T
        improvement = np.abs(ratio) - 1.0          # >0 ⇒ strict increase in |det|
        max_idx = np.argmax(improvement)
        max_gain = improvement.flat[max_idx]

        if max_gain > 1e-12:
            # Apply the most beneficial flip
            i, j = np.unravel_index(max_idx, (n, n))
            cur[i, j] = -cur[i, j]                # flip sign

            # Re‑compute inverse and log‑determinant exactly (matrix is tiny)
            cur_inv = np.linalg.inv(cur.astype(float))
            sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
            # Update the best matrix if this is a new record
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best = cur.copy()
            continue  # restart the greedy check immediately

        # ---- No improving single flip found: perform a modest random perturbation ----
        flips = max(1, int(0.04 * n * n))          # about 4 % of entries
        for _ in range(flips):
            i = random.randrange(n)
            j = random.randrange(n)
            cur[i, j] = -cur[i, j]

        # Re‑evaluate matrix after perturbation; if singular, restart from scratch
        try:
            cur_inv = np.linalg.inv(cur.astype(float))
            sign, cur_logdet = np.linalg.slogdet(cur.astype(float))
            if sign == 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            # Singular matrix – restart with a fresh random ±1 matrix
            cur = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
            cur_inv = np.linalg.inv(cur.astype(float))
            sign, cur_logdet = np.linalg.slogdet(cur.astype(float))

        # Track the perturbed matrix as a candidate for the best solution
        if cur_logdet > best_logdet:
            best_logdet = cur_logdet
            best = cur.copy()

    # ----------------------------------------------------------------------
    # Return the best matrix discovered (entries are ±1, dtype int8)
    # ----------------------------------------------------------------------
    return best.astype(np.int8)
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
