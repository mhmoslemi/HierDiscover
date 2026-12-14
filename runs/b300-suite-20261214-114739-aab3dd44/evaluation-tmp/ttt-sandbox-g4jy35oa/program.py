# EVOLVE-BLOCK-START
"""
Enhanced heuristic for constructing a 29×29 ±1 matrix with a large determinant.

Improvements over the reference implementation:
- Additional seeds: sub‑matrix from a 256×256 Sylvester Hadamard matrix and a
  random orthogonal sign matrix.
- Longer time allocation for the main stochastic search (380 s) and for final
  polishing (120 s) to allow deeper optimisation.
- Final simulated‑annealing polishing after the high‑budget greedy pass.
- Slightly increased attempts for neutral‑move escapes.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Exact integer determinant via Bareiss (fraction‑free Gaussian elimination)
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Pivot non‑zero
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev_piv = M[k - 1][k - 1] if k > 0 else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev_piv
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

# ----------------------------------------------------------------------
# Seed generators
# ----------------------------------------------------------------------
def quadratic_residue_start(size):
    """Quadratic‑residue seed: 1 if (i‑j) is a quadratic residue mod size, else -1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def generate_hadamard_sylvester(power):
    """Sylvester construction of a 2**power × 2**power Hadamard matrix."""
    H = np.array([[1]], dtype=int)
    for _ in range(power):
        H = np.block([[H, H], [H, -H]])
    return H

def submatrix_from_hadamard(H, target_n, rng):
    """Extract a random target_n×target_n sub‑matrix from a larger Hadamard matrix."""
    size = H.shape[0]
    del_cnt = size - target_n
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)

def random_balanced_seed(size, rng):
    """Generate a ±1 matrix whose rows have sums as close to ±1 as possible."""
    mat = np.random.choice([-1, 1], size=(size, size))
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        if diff % 2 != 0:
            j = rng.randrange(size)
            mat[i, j] *= -1
            row_sum = int(mat[i].sum())
            diff = row_sum - target
        flips_needed = diff // 2
        while flips_needed != 0:
            j = rng.randrange(size)
            if flips_needed > 0 and mat[i, j] == 1:
                mat[i, j] = -1
                flips_needed -= 1
            elif flips_needed < 0 and mat[i, j] == -1:
                mat[i, j] = 1
                flips_needed += 1
    return mat.astype(int)

def circulant_legendre_seed(p):
    """Circulant matrix generated from the Legendre (quadratic‑residue) sequence."""
    residues = { (i * i) % p for i in range(1, p) }
    base = np.empty(p, dtype=int)
    for i in range(p):
        if i == 0:
            base[i] = 1
        else:
            base[i] = 1 if i in residues else -1
    circ = np.empty((p, p), dtype=int)
    for i in range(p):
        circ[i] = np.roll(base, -i)
    return circ

def random_orthogonal_sign_matrix(size, rng):
    """
    Produce a ±1 matrix by taking the sign of a random orthogonal matrix.
    The rng argument is present for API consistency (not used here).
    """
    X = np.random.randn(size, size)
    Q, R = np.linalg.qr(X)
    # Adjust signs to make distribution uniform
    D = np.diag(np.sign(np.diag(R)))
    Q = Q @ D
    S = np.where(Q >= 0, 1, -1)
    return S.astype(int)

# ----------------------------------------------------------------------
# Greedy optimiser (hill climbing with exact cofactor updates)
# ----------------------------------------------------------------------
def greedy_optimize(mat, rng, max_steps=30000, tol=1e-13):
    """Greedy hill‑climb: flip the entry giving the largest increase in |det|."""
    n = mat.shape[0]
    for _ in range(max_steps):
        A = mat.astype(float)
        det = np.linalg.det(A)
        if abs(det) < 1e-12:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        try:
            invA = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            continue
        cofactor = (invA * det).T
        delta = -2.0 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)
        best_idx = np.argmax(new_det_abs)
        best_improve = new_det_abs.flat[best_idx] - cur_abs
        if best_improve <= max(tol, cur_abs * 1e-12):
            break
        i, j = divmod(best_idx, n)
        mat[i, j] *= -1
    return mat

# ----------------------------------------------------------------------
# Escape moves
# ----------------------------------------------------------------------
def pair_flip_escape(mat, rng, attempts=300):
    """Random double‑flip escape: keep the first random pair that improves |det|."""
    n = mat.shape[0]
    cur_abs = abs(np.linalg.det(mat.astype(float)))
    for _ in range(attempts):
        i1, j1 = rng.randrange(n), rng.randrange(n)
        i2, j2 = rng.randrange(n), rng.randrange(n)
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
        new_abs = abs(np.linalg.det(mat.astype(float)))
        if new_abs > cur_abs * (1.0 + 1e-12):
            return mat
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
    return mat

def rowcol_sign_flip_escape(mat, rng, attempts=120):
    """Neutral move: flip whole rows/columns (no immediate |det| change) and try short greedy."""
    n = mat.shape[0]
    for _ in range(attempts):
        rows_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        cols_to_flip = rng.sample(range(n), rng.randint(1, n // 2))
        before = mat.copy()
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
        mat = greedy_optimize(mat, rng, max_steps=3000, tol=1e-12)
        if not np.array_equal(mat, before):
            return mat
        # revert if no improvement
        mat[rows_to_flip, :] *= -1
        mat[:, cols_to_flip] *= -1
    return mat

def similarity_swap_escape(mat, rng, attempts=60):
    """Neutral similarity transform: swap a randomly chosen pair of rows & the same columns."""
    n = mat.shape[0]
    for _ in range(attempts):
        i1, i2 = rng.sample(range(n), 2)
        new_mat = mat.copy()
        new_mat[[i1, i2], :] = new_mat[[i2, i1], :]
        new_mat[:, [i1, i2]] = new_mat[:, [i2, i1]]
        candidate = greedy_optimize(new_mat, rng, max_steps=3000, tol=1e-12)
        if not np.array_equal(candidate, new_mat):
            return candidate
    return mat

# ----------------------------------------------------------------------
# Local optimiser that combines greedy descent with the escapes above
# ----------------------------------------------------------------------
def local_optimize(mat, rng):
    """Combine greedy optimisation with repeated neutral‑move escapes."""
    mat = greedy_optimize(mat, rng, max_steps=20000, tol=1e-13)
    for _ in range(8):
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=120)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=200)
        if np.array_equal(mat, before):
            mat = similarity_swap_escape(mat, rng, attempts=60)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=20000, tol=1e-13)
        else:
            break
    return mat

# ----------------------------------------------------------------------
# Simulated annealing for final polishing
# ----------------------------------------------------------------------
def simulated_annealing(mat, rng, time_limit=20.0):
    """Simple annealing that flips single entries, accepting uphill moves or
    downhill moves with a temperature‑dependent probability."""
    n = mat.shape[0]
    start = time.time()
    sign, cur_logdet = np.linalg.slogdet(mat.astype(float))
    if sign == 0:
        cur_logdet = -1e100
    T = 2.0  # initial temperature
    while time.time() - start < time_limit:
        i = rng.randrange(n)
        j = rng.randrange(n)
        mat[i, j] *= -1
        sign, new_logdet = np.linalg.slogdet(mat.astype(float))
        if sign == 0:
            new_logdet = -1e100
        dlog = new_logdet - cur_logdet
        if dlog > 0 or rng.random() < np.exp(dlog / T):
            cur_logdet = new_logdet
        else:
            # revert flip
            mat[i, j] *= -1
        # exponential cooling
        T = max(1e-8, T * 0.9997)
    return mat

# ----------------------------------------------------------------------
# Main constructor – orchestrates seed generation, stochastic search and polishing
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # --------------------------
    # 1️⃣  Seed generation pool
    # --------------------------
    seeds = []

    # (a) Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed
    seeds.append(random_balanced_seed(n, rng))

    # (d) Sub‑matrix of Sylvester Hadamard matrices (32, 64, 128, 256)
    H32  = generate_hadamard_sylvester(5)   # 2**5 = 32
    H64  = generate_hadamard_sylvester(6)   # 2**6 = 64
    H128 = generate_hadamard_sylvester(7)   # 2**7 = 128
    H256 = generate_hadamard_sylvester(8)   # 2**8 = 256

    seeds.append(submatrix_from_hadamard(H32,  n, rng))
    seeds.append(submatrix_from_hadamard(H64,  n, rng))
    seeds.append(submatrix_from_hadamard(H128, n, rng))
    seeds.append(submatrix_from_hadamard(H256, n, rng))

    # (e) Sign‑flipped Sylvester sub‑matrices (32, 64, 128)
    for H_src in (H32, H64, H128):
        for _ in range(2):
            H_mod = H_src.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (f) Circulant Legendre matrix
    seeds.append(circulant_legendre_seed(n))

    # (g) Random orthogonal sign matrix
    seeds.append(random_orthogonal_sign_matrix(n, rng))

    # (h) Additional balanced random seeds for diversity
    for _ in range(2):
        seeds.append(random_balanced_seed(n, rng))

    # ---------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ---------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=15000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ---------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ---------------------------------------------------
    start_time = time.time()
    main_time_limit = 380.0          # seconds allocated to the main search loop
    polishing_buffer = 120.0         # seconds reserved for the final polishing pass
    deadline = start_time + main_time_limit

    while time.time() < deadline - polishing_buffer:
        # Base matrix: usually the current best, occasionally a fresh random starter.
        if rng.random() < 0.12:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            # Occasionally switch to a sub‑matrix of the 32×32 Sylvester matrix.
            if rng.random() < 0.22:
                candidate = submatrix_from_hadamard(H32, n, rng)

        # Apply a modest random perturbation (4–12 sign flips).
        for _ in range(rng.randint(4, 12)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + the enhanced escape cycles).
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant evaluation (Bareiss) for robust selection.
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ----------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix found so far.
    # ----------------------------------------------------------------
    # 4.1 Greedy polishing with a very high step budget
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=80000, tol=1e-15)

    # 4.2 Simulated‑annealing refinement (≈80 s)
    best_mat = simulated_annealing(best_mat, rng, time_limit=80.0)

    # 4.3 Final greedy sweep to lock‑in any late improvements
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=40000, tol=1e-15)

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
