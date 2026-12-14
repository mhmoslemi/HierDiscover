# EVOLVE-BLOCK-START
import numpy as np
import time
import math

def construct_hadamard_matrix(n=29):
    """
    Construct an n×n matrix with entries in {+1, -1} aiming for a large determinant.
    Uses random restarts combined with greedy hill‑climbing based on Sher­man‑Morrison
    rank‑1 updates to keep the matrix inverse cheap to maintain.
    """
    rng = np.random.default_rng()
    start_time = time.time()
    # Reserve a margin so we stay safely under the 500 s evaluator limit.
    time_limit = 480.0  # seconds

    best_M = None
    best_logabsdet = -np.inf

    # Pre‑compute quadratic residues (Paley start) – a good deterministic seed for n≡1 (mod 4).
    if n > 0:
        qr = {(i * i) % n for i in range(1, n)}
    else:
        qr = set()

    # ----------------------------------------------------------------------
    # Main search loop – random restarts until time expires.
    # ----------------------------------------------------------------------
    while time.time() - start_time < time_limit:
        # ---- Initialise a candidate matrix ---------------------------------
        if rng.random() < 0.5:
            # Paley‑type start matrix.
            M = np.empty((n, n), dtype=np.int8)
            for i in range(n):
                for j in range(n):
                    diff = (i - j) % n
                    M[i, j] = 1 if diff in qr else -1
        else:
            # Pure random start.
            M = rng.choice([-1, 1], size=(n, n)).astype(np.int8)

        # Compute its inverse and log‑absolute determinant.
        try:
            A = M.astype(float)
            sign, logabsdet = np.linalg.slogdet(A)
            if sign == 0:
                continue
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            continue

        # ---- Greedy hill‑climbing -----------------------------------------
        flips = 0
        while True:
            # For each entry the determinant changes by factor = 1 - 2*a_ij * (A^{-1})_{j,i}
            factor_raw = 1.0 - 2.0 * M * inv.T
            abs_factor = np.abs(factor_raw)

            # Identify the best improving flip, if any.
            flat_idx = np.argmax(abs_factor)
            best_gain = abs_factor.flat[flat_idx]

            if best_gain > 1.0 + 1e-12:  # an improvement exists
                i, j = divmod(flat_idx, n)
                aij = M[i, j]
                raw_factor = factor_raw[i, j]        # signed change factor

                # Apply the flip.
                M[i, j] = -aij
                logabsdet += math.log(abs(raw_factor))

                # Sherman‑Morrison update of the inverse.
                col = -2.0 * aij * inv[:, i]        # (A^{-1} u) column
                row = inv[j, :]                     # (v^{T} A^{-1}) row
                denom = raw_factor                  # 1 - 2*aij*inv[j,i]
                inv = inv - np.outer(col, row) / denom

                flips += 1

                # Periodic full recompute to curb numerical drift.
                if flips % 100 == 0:
                    A = M.astype(float)
                    sign, logabsdet = np.linalg.slogdet(A)
                    inv = np.linalg.inv(A)

                # Track the best matrix discovered so far.
                if logabsdet > best_logabsdet:
                    best_logabsdet = logabsdet
                    best_M = M.copy()

                # Abort inner loop if we have exhausted the overall budget.
                if time.time() - start_time >= time_limit:
                    break
            else:
                # No single‑entry flip can increase |det| – local optimum reached.
                break

        # Optional early stop if we are already within 99 % of the Ehlich bound.
        if best_logabsdet > -np.inf:
            bound_log = ((n - 1) / 2) * math.log(n - 1) + 0.5 * math.log(2 * n - 1)
            if best_logabsdet > 0.99 * bound_log:
                break

    # Fallback: should never be needed, but guarantees a return value.
    if best_M is None:
        best_M = rng.choice([-1, 1], size=(n, n)).astype(np.int8)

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
