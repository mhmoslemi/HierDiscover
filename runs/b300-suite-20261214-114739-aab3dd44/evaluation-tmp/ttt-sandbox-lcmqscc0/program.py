# EVOLVE-BLOCK-START
import numpy as np
import random
import time
import math

def _logabs_det(m):
    """Return log(|det(m)|) using a stable LAPACK routine."""
    sign, logabs = np.linalg.slogdet(m.astype(float))
    return -float('inf') if sign == 0 else logabs

def _legendre_matrix(p):
    """
    Build a ±1 matrix using quadratic residues modulo a prime p.
    Diagonal entries are +1. Off‑diagonal entry (i,j) is +1 iff (i−j) mod p
    is a quadratic residue, otherwise -1.
    """
    size = p
    residues = {pow(a, 2, size) for a in range(1, size)}
    residues.discard(0)                     # 0 is not used as a residue
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1
    return mat

def _greedy_local_search(start_mat, time_limit):
    """
    Greedy hill‑climbing with occasional random perturbations.
    Returns the best matrix encountered and its log‑determinant.
    """
    size = start_mat.shape[0]
    cur_mat = start_mat.copy()
    cur_log = _logabs_det(cur_mat)
    best_mat = cur_mat.copy()
    best_log = cur_log

    stagnation_passes = 0
    MAX_STAGNATION = 12        # after this many unproductive passes we inject stronger noise

    while time.time() < time_limit:
        improved = False
        # Random ordering of all positions
        indices = [(i, j) for i in range(size) for j in range(size)]
        random.shuffle(indices)

        for i, j in indices:
            # Try flipping a single entry
            cur_mat[i, j] = -cur_mat[i, j]
            new_log = _logabs_det(cur_mat)
            if new_log > cur_log:
                # Keep the improvement
                cur_log = new_log
                improved = True
                if new_log > best_log:
                    best_log = new_log
                    best_mat = cur_mat.copy()
            else:
                # Revert the flip
                cur_mat[i, j] = -cur_mat[i, j]

        if not improved:
            stagnation_passes += 1
            # Apply a random perturbation; larger when we have been stuck a while
            if stagnation_passes >= MAX_STAGNATION:
                flips = random.randint(8, 20)
            else:
                flips = random.randint(3, 7)
            for _ in range(flips):
                ii = random.randrange(size)
                jj = random.randrange(size)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
            cur_log = _logabs_det(cur_mat)
        else:
            stagnation_passes = 0

    return best_mat, best_log

def construct_hadamard_matrix(n=29):
    """
    Generate a ±1 matrix of size n (default 29) with a large determinant.
    The algorithm first refines a Legendre‑symbol based seed, then performs
    many short greedy refinements starting from the current best matrix with
    random perturbations, staying within the allotted time budget.
    """
    size = n
    start_time = time.time()
    TOTAL_BUDGET = 470.0               # seconds (leaving some slack for the wrapper)
    deadline = start_time + TOTAL_BUDGET

    # ---------- Phase 1: Legendre seed ----------
    leg_mat = _legendre_matrix(size)
    phase1_deadline = start_time + TOTAL_BUDGET * 0.30   # ~30 % of the budget
    best_mat, best_log = _greedy_local_search(leg_mat, phase1_deadline)

    # ---------- Phase 2: Repeated local searches from perturbed best ----------
    while time.time() < deadline:
        remaining = deadline - time.time()
        if remaining < 5.0:                # not enough time for another meaningful run
            break
        slice_budget = min(8.0, remaining) # run each local search for ≤8 s
        slice_deadline = time.time() + slice_budget

        # Start from the current global best with a modest random perturbation
        cur_start = best_mat.copy()
        for _ in range(random.randint(5, 15)):
            i = random.randrange(size)
            j = random.randrange(size)
            cur_start[i, j] = -cur_start[i, j]

        local_mat, local_log = _greedy_local_search(cur_start, slice_deadline)
        if local_log > best_log:
            best_log = local_log
            best_mat = local_mat.copy()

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
