# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1}.
    For n=29 (prime ≡ 1 (mod 4)) we start from the quadratic‑residue construction
    and then improve the determinant using a greedy hill‑climbing search with
    fast Sherman‑Morrison rank‑1 updates of the matrix inverse. The search is
    repeated with random perturbations until the allotted time expires.
    """
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # --------------------------------------------------------------
    # 1.  Quadratic‑residue start (Paley type I) for n = 29.
    # --------------------------------------------------------------
    qr = {(i * i) % n for i in range(1, n)}   # non‑zero squares mod n
    M0 = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            M0[i, j] = 1 if ((i - j) % n) in qr else -1

    # --------------------------------------------------------------
    # 2.  Initialise best solution.
    # --------------------------------------------------------------
    best_M = M0.copy()
    A = best_M.astype(float)
    try:
        inv = np.linalg.inv(A)
        _, best_logabsdet = np.linalg.slogdet(A)
    except np.linalg.LinAlgError:
        # Extremely unlikely; fall back to a random invertible matrix.
        rng = np.random.default_rng()
        while True:
            best_M = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
            A = best_M.astype(float)
            try:
                inv = np.linalg.inv(A)
                _, best_logabsdet = np.linalg.slogdet(A)
                break
            except np.linalg.LinAlgError:
                continue

    rng = np.random.default_rng()
    start_time = time.time()
    max_time = 460.0                     # leave margin for the wrapper
    resync_interval = 2000               # full recompute every N flips

    # --------------------------------------------------------------
    # 3.  Main time‑bounded search loop.
    # --------------------------------------------------------------
    while time.time() - start_time < max_time:
        # --- start from the best matrix and perturb a little ----------
        M = best_M.copy()
        num_rand_flips = rng.integers(1, 8)      # flip 1‑7 random entries
        for _ in range(num_rand_flips):
            i = rng.integers(n)
            j = rng.integers(n)
            M[i, j] = -M[i, j]

        # --- recompute inverse and log‑det for the perturbed matrix ---
        A = M.astype(float)
        try:
            inv = np.linalg.inv(A)
            _, logabsdet = np.linalg.slogdet(A)
        except np.linalg.LinAlgError:
            continue   # discard singular start

        flips_since_resync = 0

        # ------------------- greedy hill climbing --------------------
        while True:
            # factor_ij = 1 - 2 * a_ij * inv_{j,i}
            factor = 1 - 2 * M * inv.T                     # shape (n, n)

            # compute log‑gain for each possible flip
            mask = factor != 0
            if not np.any(mask):
                break
            loggain = np.full_like(factor, -np.inf, dtype=float)
            loggain[mask] = np.log(np.abs(factor[mask]))

            # best improvement
            max_idx = np.argmax(loggain)
            max_gain = loggain.flat[max_idx]
            if max_gain <= 1e-12:        # no improving flip
                break

            i, j = divmod(max_idx, n)
            aij = M[i, j]
            factor_val = factor[i, j]    # denominator for Sherman‑Morrison

            # apply the flip
            M[i, j] = -aij
            logabsdet += max_gain

            # Sherman‑Morrison rank‑1 update of the inverse
            col = -2.0 * aij * inv[:, i]      # (n,)
            row = inv[j, :]                   # (n,)
            inv = inv - np.outer(col, row) / factor_val

            flips_since_resync += 1
            # occasional full recompute to keep numerical errors in check
            if flips_since_resync % resync_interval == 0:
                A = M.astype(float)
                try:
                    inv = np.linalg.inv(A)
                    _, logabsdet = np.linalg.slogdet(A)
                except np.linalg.LinAlgError:
                    break

        # -----------------------------------------------------------
        # Record best matrix found so far
        # -----------------------------------------------------------
        if logabsdet > best_logabsdet:
            best_logabsdet = logabsdet
            best_M = M.copy()

    return best_M.astype(np.int8)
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
