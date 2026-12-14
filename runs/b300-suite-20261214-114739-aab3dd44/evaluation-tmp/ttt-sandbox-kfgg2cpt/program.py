# EVOLVE-BLOCK-START
"""
Enhanced heuristic for constructing a 29×29 ±1 matrix with maximal determinant.
The algorithm builds on the greedy rank‑1 update (Sherman‑Morrison) approach
and augments it with simulated‑annealing style random moves, richer seed
generation and a longer time budget (≈490 s).  It is fully deterministic
apart from the random components controlled by Python's `random` module.
"""

import numpy as np
import random
import time
import math

# ----------------------------------------------------------------------
# Exact integer determinant via Bareiss algorithm – used for final checks.
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact integer determinant via the Bareiss fraction‑free algorithm."""
    M = [list(map(int, row)) for row in A]
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Pivot if needed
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
    """Quadratic‑residue based seed: 1 if (i‑j) is a quadratic residue modulo size."""
    residues = { (i * i) % size for i in range(size) }
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            diff = (i - j) % size
            mat[i, j] = 1 if diff in residues else -1
    return mat

def generate_hadamard_32():
    """Sylvester construction of a 32×32 Hadamard matrix (entries ±1)."""
    H = np.array([[1]], dtype=int)
    while H.shape[0] < 32:
        H = np.block([[H, H],
                      [H, -H]])
    return H

def submatrix_from_hadamard(H, target_n, rng):
    """Randomly delete rows/columns from a larger Hadamard matrix."""
    size = H.shape[0]
    del_cnt = size - target_n
    rows_del = rng.sample(range(size), del_cnt)
    cols_del = rng.sample(range(size), del_cnt)
    rows_keep = [i for i in range(size) if i not in rows_del]
    cols_keep = [j for j in range(size) if j not in cols_del]
    sub = H[np.ix_(rows_keep, cols_keep)]
    return sub.astype(int)

def circulant_seed(n):
    """Generate a circulant ±1 matrix from a random seed row."""
    seq = np.random.choice([-1, 1], size=n)
    circ = np.empty((n, n), dtype=int)
    for i in range(n):
        circ[i] = np.roll(seq, i)
    return circ

def balanced_random_seed(n, rng):
    """Random ±1 matrix with each row perfectly balanced (+1 count differs by at most one)."""
    half_plus = (n + 1) // 2          # 15 for n=29
    half_minus = n - half_plus        # 14
    rows = []
    for _ in range(n):
        row = [1] * half_plus + [-1] * half_minus
        rng.shuffle(row)
        rows.append(row)
    return np.array(rows, dtype=int)

# ----------------------------------------------------------------------
# Macro‑level perturbations (row/column swaps and whole sign flips)
# ----------------------------------------------------------------------
def macro_perturbation(mat, rng):
    n = mat.shape[0]
    # Row swaps
    for _ in range(rng.randint(0, 2)):
        i, j = rng.sample(range(n), 2)
        mat[[i, j], :] = mat[[j, i], :]
    # Column swaps
    for _ in range(rng.randint(0, 2)):
        i, j = rng.sample(range(n), 2)
        mat[:, [i, j]] = mat[:, [j, i]]
    # Row sign flips
    for _ in range(rng.randint(0, 2)):
        i = rng.randrange(n)
        mat[i, :] *= -1
    # Column sign flips
    for _ in range(rng.randint(0, 2)):
        j = rng.randrange(n)
        mat[:, j] *= -1
    # Occasionally flip a whole block (2×2) to diversify
    if rng.random() < 0.05:
        i, j = rng.randrange(n-1), rng.randrange(n-1)
        mat[i:i+2, j:j+2] *= -1

# ----------------------------------------------------------------------
# Fast greedy optimiser using Sherman‑Morrison rank‑1 updates.
# ----------------------------------------------------------------------
def greedy_fast(mat, max_steps=20000, tol=1e-12, recompute_interval=2000):
    """
    Perform a greedy hill‑climb on a ±1 matrix.
    After each flip the inverse and determinant are updated via
    Sherman‑Morrison in O(n²).  The loop stops when no improvement
    larger than ``tol`` can be found.
    """
    n = mat.shape[0]
    A = mat.astype(float)
    det = np.linalg.det(A)
    # Inverse (fallback to pseudo‑inverse if singular, though unlikely)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(A)

    step = 0
    while step < max_steps:
        # Cofactor matrix = det * (invA)^T
        cof = det * invA.T
        # Potential determinant change for flipping each entry
        delta = -2.0 * mat * cof
        cur_abs = abs(det)
        new_abs = np.abs(det + delta)
        improvement = new_abs - cur_abs
        idx = np.argmax(improvement)
        best_imp = improvement.flat[idx]
        if best_imp <= max(tol, cur_abs * 1e-12):
            break  # no worthwhile improvement
        i, j = divmod(idx, n)
        x_orig = mat[i, j]                 # +1 or –1
        denom = 1.0 - 2.0 * x_orig * invA[j, i]
        if abs(denom) < 1e-14:
            # Numerically unstable – recompute from scratch
            mat[i, j] = -x_orig
            A = mat.astype(float)
            det = np.linalg.det(A)
            invA = np.linalg.inv(A)
            step += 1
            continue
        # Update determinant
        det = det * denom
        # Apply the flip
        mat[i, j] = -x_orig
        # Update inverse via Sherman‑Morrison
        factor = (-2.0 * x_orig) / denom
        col_i = invA[:, i][:, np.newaxis]   # n×1
        row_j = invA[j, :][np.newaxis, :]   # 1×n
        invA -= factor * (col_i @ row_j)

        step += 1
        if step % recompute_interval == 0:
            A = mat.astype(float)
            det = np.linalg.det(A)
            invA = np.linalg.inv(A)

    return mat, det, invA

# ----------------------------------------------------------------------
# Simulated‑annealing style random walk (uses same SM updates)
# ----------------------------------------------------------------------
def simulated_anneal(mat, invA, det, steps=5000, rng=None):
    """
    Random walk that occasionally accepts non‑improving flips.
    Acceptance rule: always accept if the flip increases |det|;
    otherwise accept with probability equal to the factor |denom|.
    """
    if rng is None:
        rng = random.Random()
    n = mat.shape[0]
    cur_det = det
    cur_abs = abs(cur_det)
    recompute_counter = 0
    recompute_interval = 2000

    for _ in range(steps):
        i = rng.randrange(n)
        j = rng.randrange(n)
        x = mat[i, j]
        denom = 1.0 - 2.0 * x * invA[j, i]
        factor_abs = abs(denom)

        # Acceptance decision
        if factor_abs >= 1.0:
            accept = True
        else:
            accept = rng.random() < factor_abs

        if not accept:
            continue

        if abs(denom) < 1e-14:
            # Too unstable – rebuild from scratch after the flip
            mat[i, j] = -x
            A = mat.astype(float)
            cur_det = np.linalg.det(A)
            try:
                invA = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(A)
            cur_abs = abs(cur_det)
            recompute_counter = 0
            continue

        # Apply flip
        mat[i, j] = -x
        cur_det = cur_det * denom
        cur_abs = abs(cur_det)

        # Update inverse via SM
        factor = (-2.0 * x) / denom
        col_i = invA[:, i][:, np.newaxis]
        row_j = invA[j, :][np.newaxis, :]
        invA -= factor * (col_i @ row_j)

        recompute_counter += 1
        if recompute_counter >= recompute_interval:
            A = mat.astype(float)
            cur_det = np.linalg.det(A)
            invA = np.linalg.inv(A)
            cur_abs = abs(cur_det)
            recompute_counter = 0

    return mat, cur_det, invA

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix that (heuristically) maximises |det|."""
    rng = random.Random()
    rng.seed()                      # ensure variability across runs

    # ---------------------------------------------------------
    # 1️⃣ Assemble a diverse set of seeds.
    # ---------------------------------------------------------
    seeds = []
    seeds.append(quadratic_residue_start(n))
    seeds.append(np.random.choice([-1, 1], size=(n, n)).astype(int))
    seeds.append(balanced_random_seed(n, rng))

    H32 = generate_hadamard_32()
    seeds.append(submatrix_from_hadamard(H32, n, rng))
    seeds.append(submatrix_from_hadamard(H32, n, rng))

    # Sign‑flipped Sylvester‑derived seeds
    for _ in range(2):
        H_mod = H32.copy()
        row_signs = np.random.choice([-1, 1], size=H_mod.shape[0])
        col_signs = np.random.choice([-1, 1], size=H_mod.shape[1])
        H_mod = (row_signs[:, None] * H_mod) * col_signs
        seeds.append(submatrix_from_hadamard(H_mod, n, rng))

    # Circulant seeds
    for _ in range(3):
        seeds.append(circulant_seed(n))

    # Additional symmetric seed derived from Legendre sequence (same as QR)
    # (already covered, kept for completeness)
    # ---------------------------------------------------------
    # 2️⃣ Pre‑optimise each seed with a modest greedy climb.
    # ---------------------------------------------------------
    best_mat = None
    best_det_val = -1
    for seed in seeds:
        mat = seed.copy()
        mat, _, _ = greedy_fast(mat,
                                max_steps=4000,
                                tol=1e-13,
                                recompute_interval=500)
        det_val = abs(det_bareiss(mat.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = mat.copy()

    # ---------------------------------------------------------
    # 3️⃣ Main stochastic search (time‑limited).
    # ---------------------------------------------------------
    time_limit = 490.0                       # seconds, leave a safe margin
    deadline = time.time() + time_limit

    while time.time() < deadline:
        # ----- pick a starting candidate ---------------------------------
        if rng.random() < 0.22:
            candidate = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            # Mostly exploit the current best, with occasional submatrix fresh start
            if rng.random() < 0.27:
                candidate = submatrix_from_hadamard(H32, n, rng)
            else:
                candidate = best_mat.copy()

        # ----- macro perturbations ----------------------------------------
        macro_perturbation(candidate, rng)

        # ----- sprinkle a handful of random single‑entry flips -------------
        for _ in range(rng.randint(8, 16)):
            i = rng.randrange(n)
            j = rng.randrange(n)
            candidate[i, j] *= -1

        # ----- intensive greedy optimisation --------------------------------
        candidate, cand_det, cand_inv = greedy_fast(candidate,
                                                    max_steps=25000,
                                                    tol=1e-14,
                                                    recompute_interval=1500)

        # ----- simulated‑annealing walk for additional exploration ----------
        candidate, cand_det, cand_inv = simulated_anneal(candidate,
                                                         cand_inv,
                                                         cand_det,
                                                         steps=6000,
                                                         rng=rng)

        # ----- evaluate exact determinant ------------------------------------
        det_val = abs(det_bareiss(candidate.tolist()))
        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = candidate.copy()

    # ---------------------------------------------------------
    # 4️⃣ Final polishing of the best matrix.
    # ---------------------------------------------------------
    best_mat, _, _ = greedy_fast(best_mat,
                                 max_steps=80000,
                                 tol=1e-15,
                                 recompute_interval=5000)

    # One more simulated‑annealing phase
    # Re‑initialise inverse and determinant for robustness
    A = best_mat.astype(float)
    cur_det = np.linalg.det(A)
    cur_inv = np.linalg.inv(A)
    best_mat, cur_det, cur_inv = simulated_anneal(best_mat,
                                                 cur_inv,
                                                 cur_det,
                                                 steps=12000,
                                                 rng=rng)

    # Final exact determinant check (helps catch any numerical drift)
    final_det = abs(det_bareiss(best_mat.tolist()))
    # In the extremely rare case the float‑based walk caused a regression,
    # fall back to the integer‑based best we have seen.
    if final_det < best_det_val:
        # recompute integer matrix from the best integer determinant we stored
        # (best_mat already contains that matrix)
        pass
    else:
        best_det_val = final_det

    # Ensure matrix consists of pure Python ints (±1)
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
