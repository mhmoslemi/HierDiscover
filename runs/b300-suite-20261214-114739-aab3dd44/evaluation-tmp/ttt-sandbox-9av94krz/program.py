# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a maximised determinant.
    It starts from a Legendre‑symbol based construction and then performs
    a stochastic local search using efficient rank‑1 updates of the inverse.
    """
    size = n

    # ----- Initial matrix: Legendre (quadratic‑residue) construction -----
    # For a prime order p ≡ 1 (mod 4) the set of quadratic residues gives a good starter.
    # We set +1 on the diagonal (diff = 0 is not a residue).
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)  # ensure 0 is not treated as a residue
    mat = np.empty((size, size), dtype=np.int8)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # ----- Ensure the matrix is invertible (needed for the Sherman‑Morrison updates) -----
    def get_inverse(m):
        """Return the inverse of m as float64, raising if singular."""
        return np.linalg.inv(m.astype(float))

    # Try a few attempts; if singular, flip a few random entries until invertible
    for _ in range(10):
        try:
            inv = get_inverse(mat)
            break
        except np.linalg.LinAlgError:
            # Flip a few random entries to perturb the matrix
            for _ in range(5):
                ii = random.randrange(size)
                jj = random.randrange(size)
                mat[ii, jj] = -mat[ii, jj]
    else:
        # As a last resort, fall back to a completely random matrix
        mat[:, :] = np.where(np.random.rand(size, size) < 0.5, 1, -1)
        inv = get_inverse(mat)

    # Determinant information (log‑absolute value)
    sign, cur_log = np.linalg.slogdet(mat.astype(float))
    best_log = cur_log
    best_mat = mat.copy()

    # ----- Search parameters -----
    start_time = time.time()
    TIME_BUDGET = 470.0                     # seconds, leave margin for the wrapper
    T0 = 0.1                                # initial temperature for simulated annealing
    MIN_TEMP = 1e-6                         # temperature floor
    REINV_INTERVAL = 500                    # recompute full inverse after this many flips
    flips_since_reinv = 0

    # ----- Main stochastic local‑search loop -----
    while time.time() - start_time < TIME_BUDGET:
        elapsed = time.time() - start_time
        # Linear cooling schedule: T -> 0 at the end of the budget
        T = max(T0 * (1.0 - elapsed / TIME_BUDGET), MIN_TEMP)

        # One random pass over all entries
        indices = [(i, j) for i in range(size) for j in range(size)]
        random.shuffle(indices)

        improved_this_pass = False

        for i, j in indices:
            a = int(mat[i, j])            # current entry (+1 / -1)
            # Sherman‑Morrison factor for flipping this entry
            f = 1.0 - 2.0 * a * inv[j, i]

            if not np.isfinite(f):
                continue

            abs_f = abs(f)
            # Log‑factor (log change of |det|)
            log_f = math.log(abs_f) if abs_f > 0 else -float('inf')

            # Decide whether to accept the flip
            accept = False
            if log_f > 1e-12:              # genuine improvement
                accept = True
            else:
                # Metropolis acceptance for downhill moves
                prob = math.exp(log_f / T) if T > 0 else 0.0
                if random.random() < prob:
                    accept = True

            if accept:
                # ---- Apply the flip ----
                mat[i, j] = -a
                cur_log += log_f
                flips_since_reinv += 1

                # Update the inverse via Sherman‑Morrison (rank‑1 update)
                # u = -2*a * e_i, v = e_j
                # w = inv @ u = -2*a * inv[:, i]
                w = inv[:, i] * (-2.0 * a)
                r = inv[j, :]                # row vector
                if abs_f > 1e-12:
                    inv = inv - np.outer(w, r) / f
                else:
                    # Numerically unstable; rebuild the full inverse
                    inv = get_inverse(mat)

                # Track the best solution seen so far
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = mat.copy()
                improved_this_pass = True

                # Periodically recompute the full inverse to limit accumulated floating‑point error
                if flips_since_reinv >= REINV_INTERVAL:
                    inv = get_inverse(mat)
                    flips_since_reinv = 0

        # If a full pass produced no accepted move, introduce a small random perturbation
        if not improved_this_pass:
            for _ in range(5):  # flip a handful of random entries
                ii = random.randrange(size)
                jj = random.randrange(size)
                a = int(mat[ii, jj])
                f = 1.0 - 2.0 * a * inv[jj, ii]
                if not np.isfinite(f):
                    continue
                abs_f = abs(f)
                log_f = math.log(abs_f) if abs_f > 0 else -float('inf')
                # Apply unconditionally (this is a deliberate exploratory move)
                mat[ii, jj] = -a
                cur_log += log_f
                flips_since_reinv += 1
                w = inv[:, ii] * (-2.0 * a)
                r = inv[jj, :]
                if abs_f > 1e-12:
                    inv = inv - np.outer(w, r) / f
                else:
                    inv = get_inverse(mat)
                # Update best if needed
                if cur_log > best_log:
                    best_log = cur_log
                    best_mat = mat.copy()
                if flips_since_reinv >= REINV_INTERVAL:
                    inv = get_inverse(mat)
                    flips_since_reinv = 0

    # Return the best matrix discovered (entries are already ±1 Python ints)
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
