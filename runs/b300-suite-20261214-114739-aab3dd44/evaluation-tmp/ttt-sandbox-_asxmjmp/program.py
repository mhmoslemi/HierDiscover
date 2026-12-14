# EVOLVE-BLOCK-START
"""Enhanced simulated‑annealing search for a large‑determinant ±1 matrix (n=29)."""

import numpy as np
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries ±1 whose absolute determinant is
    (heuristically) large.  The search restricts to circulant matrices,
    because the determinant of a circulant matrix can be evaluated cheaply
    via the FFT.  A simulated‑annealing hill‑climber explores the space of
    first‑row vectors.
    """
    # For sizes other than 29 fall back to a random matrix.
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(int)

    rng = np.random.default_rng()      # nondeterministic RNG for broader search
    size = n

    # ------------------------------------------------------------------
    # Helper: log‑absolute determinant of a circulant matrix.
    # ------------------------------------------------------------------
    def log_abs_det(row):
        """
        Given the first row of a circulant ±1 matrix, return log(|det|).
        The eigenvalues are the FFT of the row; the determinant equals the
        product of those eigenvalues.  We sum the logs of their absolute
        values.
        """
        vals = np.fft.fft(row.astype(float))
        mags = np.abs(vals)
        # Guard against zero eigenvalues (log(0) undefined).
        mags = np.where(mags == 0, np.finfo(float).tiny, mags)
        return np.log(mags).sum()

    # ------------------------------------------------------------------
    # Initialise the first row using the Legendre‑symbol (quadratic residues).
    # ------------------------------------------------------------------
    residues = { (i * i) % size for i in range(1, size) }
    cur_row = np.empty(size, dtype=int)
    cur_row[0] = 1
    for i in range(1, size):
        cur_row[i] = 1 if i in residues else -1

    best_row = cur_row.copy()
    best_logdet = log_abs_det(cur_row)
    cur_logdet = best_logdet

    # ------------------------------------------------------------------
    # Simulated‑annealing parameters.
    # ------------------------------------------------------------------
    MAX_ITERS = 5_000_000                # total flip attempts
    RESTART_INTERVAL = 250_000           # frequency of random perturbations
    TIME_LIMIT = 470.0                    # seconds (leaving margin for wrapper)
    start_time = time.time()

    T_INITIAL = 2.0                      # start temperature
    T_FINAL = 0.001                      # final temperature

    sqrt_n = max(1, int(math.sqrt(size)))   # size of perturbations on restart

    # ------------------------------------------------------------------
    # Main optimisation loop.
    # ------------------------------------------------------------------
    for it in range(1, MAX_ITERS + 1):
        # --------------------------------------------------------------
        # Time guard.
        # --------------------------------------------------------------
        if time.time() - start_time > TIME_LIMIT:
            break

        # --------------------------------------------------------------
        # Periodic perturbation (restart).
        # --------------------------------------------------------------
        if it % RESTART_INTERVAL == 0:
            cur_row = best_row.copy()
            for _ in range(sqrt_n):
                idx = rng.integers(0, size)
                cur_row[idx] = -cur_row[idx]
            cur_logdet = log_abs_det(cur_row)
            if cur_logdet > best_logdet:
                best_logdet = cur_logdet
                best_row = cur_row.copy()
            continue

        # --------------------------------------------------------------
        # Propose a move: single‑bit flip (≈88 %) or batch flip (≈12 %).
        # --------------------------------------------------------------
        if rng.random() < 0.12:
            # Batch flip: choose 2–5 distinct indices.
            k = rng.integers(2, 6)
            indices = rng.choice(size, size=k, replace=False)
            cur_row[indices] = -cur_row[indices]
        else:
            # Single flip.
            idx = rng.integers(0, size)
            cur_row[idx] = -cur_row[idx]
            indices = None   # sentinel indicating a single flip

        # --------------------------------------------------------------
        # Evaluate the candidate.
        # --------------------------------------------------------------
        new_logdet = log_abs_det(cur_row)

        # --------------------------------------------------------------
        # Acceptance rule – simulated annealing.
        # --------------------------------------------------------------
        accept = False
        if new_logdet >= cur_logdet:
            accept = True
        else:
            # Linear temperature schedule from T_INITIAL down to T_FINAL.
            T = T_INITIAL + (T_FINAL - T_INITIAL) * (it / MAX_ITERS)
            if T > 0.0:
                prob = math.exp((new_logdet - cur_logdet) / T)
                if rng.random() < prob:
                    accept = True

        if accept:
            # Keep the new state.
            cur_logdet = new_logdet
            if new_logdet > best_logdet:
                best_logdet = new_logdet
                best_row = cur_row.copy()
        else:
            # Revert the move.
            if indices is None:
                cur_row[idx] = -cur_row[idx]
            else:
                cur_row[indices] = -cur_row[indices]

    # ------------------------------------------------------------------
    # Final deterministic greedy refinement on the best row.
    # ------------------------------------------------------------------
    improved = True
    while improved:
        improved = False
        for i in range(size):
            best_row[i] = -best_row[i]                # tentative flip
            candidate_logdet = log_abs_det(best_row)
            if candidate_logdet > best_logdet:
                best_logdet = candidate_logdet
                improved = True
            else:
                best_row[i] = -best_row[i]            # revert

    # ------------------------------------------------------------------
    # Build the circulant matrix from the best row found.
    # ------------------------------------------------------------------
    H = np.empty((size, size), dtype=int)
    for i in range(size):
        H[i] = np.roll(best_row, i)

    return H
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
