# EVOLVE-BLOCK-START
"""
Advanced greedy optimizer for a 29×29 ±1 matrix with a maximal determinant.

Improvements over the reference implementation:
- O(n²) fast greedy hill‑climb using Sherman‑Morrison updates of the inverse,
  allowing many more flip attempts within the time budget.
- Longer, higher‑budget greedy polishing phases.
- Simple but effective random perturbations and sub‑matrix seeding.
- Periodic full recomputation of the inverse to keep numerical stability.
"""

import numpy as np
import random
import time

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

def quadratic_residue_start(size):
    """Quadratic‑residue seed: 1 if (i‑j) is a quadratic residue mod size, else -1."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def random_balanced_seed(size, rng):
    """Generate a ±1 matrix whose rows have sums as close to ±1 as possible."""
    mat = np.random.choice([-1, 1], size=(size, size))
    for i in range(size):
        row_sum = int(mat[i].sum())
        target = 1 if row_sum >= 0 else -1
        diff = row_sum - target
        # Make the parity correct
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

def greedy_optimize_fast(mat, rng, max_steps=100000, tol=1e-12, deadline=None):
    """
    Fast greedy hill‑climb using exact delta computation and Sherman‑Morrison updates.
    Arguments:
        mat      – (n,n) int array of ±1 entries (will be modified in‑place)
        rng      – random.Random instance
        max_steps – hard cap on the number of flips performed
        tol      – absolute tolerance for improvement stopping
        deadline – Unix timestamp; stop early if time exceeds it
    Returns:
        The optimized matrix (the same object as `mat`).
    """
    n = mat.shape[0]
    # Ensure we have an invertible start matrix
    A = mat.astype(float)
    try:
        invA = np.linalg.inv(A)
        det = np.linalg.det(A)
    except np.linalg.LinAlgError:
        # Perturb until invertible
        while True:
            i = rng.randrange(n)
            j = rng.randrange(n)
            mat[i, j] *= -1
            A = mat.astype(float)
            try:
                invA = np.linalg.inv(A)
                det = np.linalg.det(A)
                break
            except np.linalg.LinAlgError:
                continue

    # Cofactor matrix: C = det * inv(A).T
    cofactor = (invA * det).T
    steps = 0
    flips_since_recalc = 0
    recalc_interval = 2000  # recompute full inverse periodically

    while steps < max_steps:
        if deadline is not None and time.time() >= deadline:
            break

        cur_abs = abs(det)
        # Compute potential new determinants for all single flips
        delta = -2.0 * mat * cofactor                     # Δ = -2 * a_ij * C_ij
        new_det = det + delta
        improvement = np.abs(new_det) - cur_abs
        best_idx = np.argmax(improvement)
        best_imp = improvement.flat[best_idx]

        if best_imp <= max(tol, cur_abs * 1e-12):
            break

        i, j = divmod(best_idx, n)
        old_sign = mat[i, j]
        delta_val = -2.0 * old_sign                       # the Δ used for this flip

        # Apply the flip
        mat[i, j] = -old_sign
        det = det + delta_val * cofactor[i, j]            # exact update of determinant

        # Update inverse via Sherman‑Morrison
        col_i = invA[:, i]                               # column i of current inverse
        row_j = invA[j, :]                               # row j of current inverse
        denom = 1.0 + delta_val * invA[j, i]
        if abs(denom) < 1e-15:
            # Too ill‑conditioned – recompute from scratch
            A = mat.astype(float)
            invA = np.linalg.inv(A)
            det = np.linalg.det(A)
        else:
            invA = invA - (delta_val * np.outer(col_i, row_j)) / denom

        # Re‑compute cofactor matrix for the next iteration
        cofactor = (invA * det).T

        steps += 1
        flips_since_recalc += 1
        if flips_since_recalc >= recalc_interval:
            A = mat.astype(float)
            invA = np.linalg.inv(A)
            det = np.linalg.det(A)
            cofactor = (invA * det).T
            flips_since_recalc = 0

    return mat

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    start_time = time.time()
    total_budget = 485.0                      # total seconds we allow ourselves
    final_polish_budget = 15.0                # seconds reserved for the final polish
    main_deadline = start_time + total_budget - final_polish_budget

    # ------------------------------------------------------------
    # 1️⃣ Seed generation – diverse pool of starting matrices.
    # ------------------------------------------------------------
    seeds = []

    # (a) Quadratic‑residue seed
    seeds.append(quadratic_residue_start(n))

    # (b) Pure random seed
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))

    # (c) Balanced random seed
    seeds.append(random_balanced_seed(n, rng))

    # (d) Orthogonal‑derived seed (several for diversity)
    for _ in range(2):
        seeds.append(random_orthogonal_seed(n, rng))

    # Sylvester Hadamard matrices of orders 32, 64, 128
    H32 = generate_hadamard_sylvester(5)   # 2**5 = 32
    H64 = generate_hadamard_sylvester(6)   # 2**6 = 64
    H128 = generate_hadamard_sylvester(7)  # 2**7 = 128

    # (e‑g) Sub‑matrices from larger Hadamard matrices
    for H in (H32, H64, H128):
        seeds.append(submatrix_from_hadamard(H, n, rng))

    # (h‑j) Sign‑flipped sub‑matrices of the Sylvester matrices
    for H in (H32, H64, H128):
        for _ in range(2):
            H_mod = H.copy()
            row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
            col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
            H_mod = (row_signs[:, None] * H_mod) * col_signs
            seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # (k) Row/col‑flipped quadratic‑residue matrices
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
    best_det_int = -1

    for seed in seeds:
        if time.time() >= main_deadline:
            break
        mat = seed.copy()
        mat = greedy_optimize_fast(mat, rng, max_steps=8000, tol=1e-12, deadline=main_deadline)
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det_int:
            best_det_int = det_val
            best_mat = mat.copy()

    # ------------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited, multi‑restart).
    # ------------------------------------------------------------
    while time.time() < main_deadline:
        # 3.1 Base matrix choice
        if rng.random() < 0.12:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            # Use the current best most of the time
            candidate = best_mat.copy()
            # Occasionally switch to a fresh sub‑matrix seed
            p = rng.random()
            if p < 0.20:
                candidate = submatrix_from_hadamard(H32, n, rng)
            elif p < 0.40:
                candidate = submatrix_from_hadamard(H64, n, rng)
            elif p < 0.60:
                candidate = submatrix_from_hadamard(H128, n, rng)

        # 3.2 Random perturbation (5‑15 flips)
        for _ in range(rng.randint(5, 15)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # 3.3 Local optimisation
        candidate = greedy_optimize_fast(candidate, rng,
                                         max_steps=40000,
                                         tol=1e-13,
                                         deadline=main_deadline)

        # 3.4 Exact evaluation
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det_int:
            best_det_int = det_val
            best_mat = candidate.copy()

    # ------------------------------------------------------------
    # 4️⃣ Final high‑budget polishing of the best matrix.
    # ------------------------------------------------------------
    if best_mat is None:
        best_mat = np.random.choice([-1, 1], size=(n, n)).astype(int)

    final_deadline = start_time + total_budget
    best_mat = greedy_optimize_fast(best_mat, rng,
                                    max_steps=200000,
                                    tol=1e-15,
                                    deadline=final_deadline)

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
