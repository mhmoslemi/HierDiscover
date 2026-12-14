# EVOLVE-BLOCK-START
"""
Improved heuristic for constructing a 29×29 ±1 matrix with a high determinant.

Key enhancements over the reference implementation:
- Additional “optimized sub‑matrix” seeds obtained by hill‑climbing the choice of rows
  and columns extracted from large Sylvester Hadamard matrices (32, 64, 128).
- Longer deterministic pre‑optimisation of seed matrices.
- More aggressive time budgeting: 460 s for the main stochastic phase and a
  30 s polishing phase that repeatedly perturbs the current best and re‑optimises.
- Higher‑budget final greedy refinement (150 k steps) to squeeze out any remaining gain.
- Slightly larger random perturbations and tighter tolerances during greedy search.
"""

import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Exact integer determinant (Bareiss algorithm)
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure non‑zero pivot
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

def generate_hadamard_32():
    return generate_hadamard_sylvester(5)   # 2**5 = 32

def generate_hadamard_64():
    return generate_hadamard_sylvester(6)   # 2**6 = 64

def generate_hadamard_128():
    return generate_hadamard_sylvester(7)   # 2**7 = 128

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

def random_orthogonal_seed(size, rng):
    """Generate a ±1 matrix from the sign pattern of a random orthogonal matrix."""
    seed = rng.getrandbits(32)
    rs = np.random.RandomState(seed)
    A = rs.randn(size, size)
    Q, _ = np.linalg.qr(A)
    M = np.sign(Q)
    M[M == 0] = 1
    return M.astype(int)

def optimize_submatrix_selection(H, target_n, rng, iterations=2000):
    """
    Hill‑climb the selection of rows/columns of a larger Hadamard matrix to
    maximise |det| of the extracted sub‑matrix.
    """
    size = H.shape[0]
    # Initialise with a random choice
    rows_keep = rng.sample(range(size), target_n)
    cols_keep = rng.sample(range(size), target_n)
    best_sub = H[np.ix_(rows_keep, cols_keep)].astype(float)
    best_det = abs(np.linalg.det(best_sub))
    best_rows = rows_keep[:]
    best_cols = cols_keep[:]

    # Helper to compute determinant of candidate sub‑matrix (float)
    def sub_det(rset, cset):
        sub = H[np.ix_(rset, cset)].astype(float)
        return abs(np.linalg.det(sub))

    for _ in range(iterations):
        # ---- row swap ----
        row_out = rng.choice(best_rows)
        row_out_idx = best_rows.index(row_out)
        candidates_out = [i for i in range(size) if i not in best_rows]
        row_in = rng.choice(candidates_out)
        new_rows = best_rows[:]
        new_rows[row_out_idx] = row_in
        det_val = sub_det(new_rows, best_cols)
        if det_val > best_det:
            best_det = det_val
            best_rows = new_rows
            continue  # accept immediately, skip column try this round

        # ---- column swap ----
        col_out = rng.choice(best_cols)
        col_out_idx = best_cols.index(col_out)
        candidates_out = [j for j in range(size) if j not in best_cols]
        col_in = rng.choice(candidates_out)
        new_cols = best_cols[:]
        new_cols[col_out_idx] = col_in
        det_val = sub_det(best_rows, new_cols)
        if det_val > best_det:
            best_det = det_val
            best_cols = new_cols

    return H[np.ix_(best_rows, best_cols)].astype(int)

# ----------------------------------------------------------------------
# Optimisation primitives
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
        # cofactor matrix = det * invA^T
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

def pair_flip_escape(mat, rng, attempts=400):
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
        # revert
        mat[i1, j1] *= -1
        mat[i2, j2] *= -1
    return mat

def rowcol_sign_flip_escape(mat, rng, attempts=150):
    """Neutral move: flip whole rows/columns and try short greedy."""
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

def local_optimize(mat, rng):
    """Combine greedy optimisation with repeated escape attempts."""
    # Initial greedy pass
    mat = greedy_optimize(mat, rng, max_steps=30000, tol=1e-13)
    # Series of escape‑and‑re‑greedy cycles
    for _ in range(14):
        before = mat.copy()
        mat = rowcol_sign_flip_escape(mat, rng, attempts=150)
        if np.array_equal(mat, before):
            mat = pair_flip_escape(mat, rng, attempts=400)
        if not np.array_equal(mat, before):
            mat = greedy_optimize(mat, rng, max_steps=30000, tol=1e-13)
        else:
            break
    return mat

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()

    # ------------------------------------------------------------
    # 1️⃣ Seed generation – create a diverse pool of starting matrices.
    # ------------------------------------------------------------
    seeds = []

    # (a) Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed
    seeds.append(random_balanced_seed(n, rng))

    # (d) Orthogonal‑derived seed
    seeds.append(random_orthogonal_seed(n, rng))

    # (e‑g) Sub‑matrices from Sylvester Hadamard matrices of order 32, 64, 128
    H32 = generate_hadamard_32()
    H64 = generate_hadamard_64()
    H128 = generate_hadamard_128()
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H64, n, rng))
    seeds.append(submatrix_from_hadamard(H128, n, rng))

    # (h‑j) Optimised sub‑matrix selection from the same large Hadamards
    seeds.append(optimize_submatrix_selection(H32, n, rng, iterations=2500))
    seeds.append(optimize_submatrix_selection(H64, n, rng, iterations=2500))
    seeds.append(optimize_submatrix_selection(H128, n, rng, iterations=2500))

    # (k) Sign‑flipped Sylvester sub‑matrices (32)
    for _ in range(2):
        H_mod = H32.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (l) Sign‑flipped Sylvester sub‑matrices (64)
    for _ in range(2):
        H_mod = H64.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (m) Sign‑flipped Sylvester sub‑matrices (128)
    for _ in range(2):
        H_mod = H128.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (n) Row/col‑flipped quadratic‑residue matrices
    for _ in range(2):
        Q = quadratic_residue_start(n).copy()
        row_signs = np.random.choice([-1, 1], size=n)
        col_signs = np.random.choice([-1, 1], size=n)
        Q = (row_signs[:, None] * Q) * col_signs
        seeds.append(Q)

    # ------------------------------------------------------------
    # 2️⃣ Deterministic pre‑optimisation of every seed.
    # ------------------------------------------------------------
    best_mat = None
    best_det = -1
    for seed in seeds:
        polished = greedy_optimize(seed.copy(), rng, max_steps=15000, tol=1e-13)
        det_val = abs(det_bareiss(polished.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = polished.copy()

    # ------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ------------------------------------------------------------
    main_time_limit = 460.0          # seconds allocated to the main loop
    polishing_buffer = 30.0          # seconds reserved for final polishing
    start_time = time.time()
    deadline = start_time + main_time_limit

    while time.time() < deadline - polishing_buffer:
        # Base matrix: usually the current best, occasionally a fresh random starter.
        if rng.random() < 0.08:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            candidate = best_mat.copy()
            # Occasionally switch to a sub‑matrix from a larger Hadamard matrix.
            p = rng.random()
            if p < 0.22:
                candidate = submatrix_from_hadamard(H32, n, rng)
            elif p < 0.44:
                candidate = submatrix_from_hadamard(H64, n, rng)
            elif p < 0.66:
                candidate = submatrix_from_hadamard(H128, n, rng)

        # Apply a modest random perturbation (7–18 sign flips).
        for _ in range(rng.randint(7, 18)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # Local optimisation (greedy + escape cycles).
        candidate = local_optimize(candidate, rng)

        # Exact integer determinant evaluation (Bareiss).
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = candidate.copy()

    # ------------------------------------------------------------
    # 4️⃣ Final polishing phase.
    # ------------------------------------------------------------
    polish_deadline = start_time + main_time_limit + polishing_buffer
    while time.time() < polish_deadline:
        # Small perturbation + re‑optimisation
        cand = best_mat.copy()
        for _ in range(rng.randint(3, 9)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            cand[i, j] *= -1
        cand = greedy_optimize(cand, rng, max_steps=20000, tol=1e-14)
        det_val = abs(det_bareiss(cand.tolist()))
        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # Final high‑budget greedy refinement.
    best_mat = greedy_optimize(best_mat.copy(), rng, max_steps=150000, tol=1e-15)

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
