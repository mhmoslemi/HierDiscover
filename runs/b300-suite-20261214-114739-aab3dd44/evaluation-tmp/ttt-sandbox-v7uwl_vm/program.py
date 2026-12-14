# EVOLVE-BLOCK-START
def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 aiming for a large absolute determinant.
    Uses a combination of a structured start (quadratic residues), greedy
    hill‑climbing based on co‑factor information, random restarts and
    perturbations of the current best solution.
    """
    import numpy as np
    import random
    import time

    # ------------------------------------------------------------------
    # Parameters and utilities
    # ------------------------------------------------------------------
    start_time = time.time()
    max_time = 470.0                      # safety margin below the 500 s limit
    bound = n ** (n / 2)                  # Hadamard bound (n^{n/2}); used for early stop
    IMPROVEMENT_EPS = 1e6                 # absolute improvement needed to accept a flip
                                            # (chosen > floating‑point noise at this scale)

    def quadratic_residue_start(size):
        """Return a ±1 matrix built from quadratic residues modulo `size`."""
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=int)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
        return mat

    # ------------------------------------------------------------------
    # Greedy hill‑climbing using exact co‑factor updates
    # ------------------------------------------------------------------
    def hill_climb(mat):
        """
        Repeatedly flip the single entry that yields the biggest increase in
        |determinant|, based on the exact co‑factor matrix.
        Stops when no flip improves the determinant by at least IMPROVEMENT_EPS.
        Returns the improved matrix and its absolute determinant.
        """
        mat = mat.copy()
        det = np.linalg.det(mat.astype(float))
        if det == 0.0:
            return mat, 0.0
        det_abs = abs(det)

        while True:
            # time safeguard
            if time.time() - start_time >= max_time:
                break

            # compute cofactor matrix C = det * (inv(mat))^T
            try:
                inv = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break  # singular – cannot proceed
            C = det * inv.T

            # determinant after flipping each entry: det - 2 * a_ij * C_ij
            new_det = det - 2.0 * mat * C
            new_abs = np.abs(new_det)

            # identify the best improvement
            improvement = new_abs - det_abs
            max_imp = np.max(improvement)
            if max_imp > IMPROVEMENT_EPS:
                i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
                # apply the flip
                mat[i, j] = -mat[i, j]
                det = new_det[i, j]
                det_abs = new_abs[i, j]
                continue
            else:
                break

        return mat, det_abs

    # ------------------------------------------------------------------
    # Main search: random restarts + small perturbations of the best so far
    # ------------------------------------------------------------------
    best_mat = None
    best_abs_det = -1.0

    while time.time() - start_time < max_time:
        # ---- initial matrix -------------------------------------------------
        if best_mat is None:
            current = quadratic_residue_start(n)          # first attempt: structured start
        else:
            if random.random() < 0.2:
                current = quadratic_residue_start(n)      # occasional fresh structured start
            else:
                # perturb the current best solution slightly (1‑5 random flips)
                current = best_mat.copy()
                flips = random.randint(1, 5)
                for _ in range(flips):
                    i = random.randrange(n)
                    j = random.randrange(n)
                    current[i, j] = -current[i, j]

        # ---- greedy improvement ---------------------------------------------
        current, cur_abs_det = hill_climb(current)

        # ---- update the global best -----------------------------------------
        if cur_abs_det > best_abs_det:
            best_abs_det = cur_abs_det
            best_mat = current.copy()
            if best_abs_det > 0.99 * bound:   # close enough to the theoretical bound
                break

        # ---- occasional pure random start ------------------------------------
        if random.random() < 0.1:
            rnd = np.random.choice([-1, 1], size=(n, n)).astype(int)
            rnd, rnd_abs_det = hill_climb(rnd)
            if rnd_abs_det > best_abs_det:
                best_abs_det = rnd_abs_det
                best_mat = rnd.copy()
                if best_abs_det > 0.99 * bound:
                    break

    # fallback – should never be needed, but guarantees a return value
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
