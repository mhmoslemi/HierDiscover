# EVOLVE-BLOCK-START
import numpy as np
import time

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    For n=29 (prime ≡ 1 (mod 4)) we start with the Paley construction (quadratic
    residues) and then improve the matrix by simulated‑annealing using fast
    Sherman‑Morrison rank‑1 updates of the matrix inverse.
    """
    # Only a tailored construction for n=29 is provided; other sizes fall back
    # to a simple random matrix.
    if n != 29:
        rng = np.random.default_rng()
        return rng.choice([-1, 1], size=(n, n)).astype(np.int8)

    # ---------- 1. Paley seed (quadratic‑residue) matrix ----------
    # Quadratic residues modulo n (excluding 0)
    qr = {(i * i) % n for i in range(1, n)}
    M = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            M[i, j] = 1 if diff in qr else -1

    # ---------- 2. Helper: recompute inverse and log‑det ----------
    def recompute(A_int):
        A = A_int.astype(float)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        sign, logabs = np.linalg.slogdet(A)
        return sign, logabs, inv

    # Initialise bookkeeping.
    sign, logabsdet, inv = recompute(M)
    best_M = M.copy()
    best_logabsdet = logabsdet

    # Random source (deterministic seed for reproducibility)
    rng = np.random.default_rng(0)

    start_time = time.time()
    max_time = 460.0            # stay safely below the 500 s limit

    # Temperature schedule (exponential cooling)
    T_initial = 1.0
    T_final   = 1e-5

    # Full recompute interval to limit numerical drift.
    resync_interval = 2000

    it = 0                       # total iterations
    while time.time() - start_time < max_time:
        # ---- propose a random flip of a single entry ----
        i = rng.integers(n)
        j = rng.integers(n)
        aij = M[i, j]                # current ±1 entry
        inv_ji = inv[j, i]           # (j,i) element of the inverse

        factor = 1.0 - 2.0 * aij * inv_ji   # det(new) / det(old)
        if abs(factor) < 1e-16:            # would make determinant zero
            continue

        new_logabsdet = logabsdet + np.log(abs(factor))

        # ---- temperature for simulated annealing ----
        elapsed = time.time() - start_time
        progress = elapsed / max_time
        # exponential cooling
        T = T_initial * (T_final / T_initial) ** progress

        # ---- acceptance test ----
        accept = False
        if new_logabsdet > logabsdet:
            accept = True
        else:
            delta = (new_logabsdet - logabsdet) / T
            if delta > -700:                # avoid overflow in exp()
                if rng.random() < np.exp(delta):
                    accept = True

        if accept:
            # Apply the flip.
            M[i, j] = -aij
            logabsdet = new_logabsdet

            # Sherman‑Morrison rank‑1 update of the inverse.
            denom = factor
            col = -2.0 * aij * inv[:, i]   # A^{-1} * u   (u = -2 aij e_i)
            row = inv[j, :]                # v^{T} * A^{-1} (v = e_j)
            inv = inv - np.outer(col, row) / denom

            # Record best matrix.
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

        it += 1

        # Periodic full recompute to keep the inverse accurate.
        if it % resync_interval == 0:
            sign, logabsdet, inv = recompute(M)
            if logabsdet > best_logabsdet:
                best_logabsdet = logabsdet
                best_M = M.copy()

    # Return the best matrix discovered.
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
