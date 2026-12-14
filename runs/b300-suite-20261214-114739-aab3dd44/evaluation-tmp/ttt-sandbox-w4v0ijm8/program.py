# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def legendre_matrix(p, diag=-1):
    """Generate a Paley/Legendre matrix of order p with diagonal entries `diag`."""
    qr = {(i * i) % p for i in range(1, p)}   # quadratic residues modulo p (excluding 0)
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            if i == j:
                M[i, j] = diag
            else:
                diff = (i - j) % p
                M[i, j] = 1 if diff in qr else -1
    return M

def circulant_matrix(v):
    """Build an n×n circulant ±1 matrix from a vector v of length n."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def sub_hadamard(m):
    """Return a random m×m sub‑matrix taken from a Sylvester Hadamard of size 64."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < 64:
        H = np.block([[H, H], [H, -H]])
        size <<= 1
    rows = random.sample(range(64), m)
    cols = random.sample(range(64), m)
    return H[np.ix_(rows, cols)]

def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """
    Greedy hill‑climbing: repeatedly flip the entry that gives the largest
    increase in absolute determinant, using Sherman‑Morrison updates.
    """
    n = mat.shape[0]
    mat = mat.astype(np.int8).copy()
    A = mat.astype(float)
    try:
        invA = np.linalg.inv(A)
        cur_det = float(np.linalg.det(A))
    except np.linalg.LinAlgError:
        cur_det = float(np.linalg.det(A))
        invA = None

    if max_iters is None:
        max_iters = n * n * 200   # generous upper bound

    for _ in range(max_iters):
        if invA is None:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break

        # multiplicative factor for flipping each entry
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]
        mat[i, j] = -aij
        cur_det *= f

        # Sherman‑Morrison rank‑1 update of the inverse
        delta = -2.0 * aij
        denom = 1.0 + delta * invA[j, i]   # this equals factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # Re‑compute absolute determinant for safety
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def exhaustive_pair_flip(mat, tol=1e-12):
    """
    Examine every unordered pair of entries; if flipping both increases |det|,
    apply the best such pair. Returns the (possibly) modified matrix and a flag.
    """
    n = mat.shape[0]
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        return mat, False

    best_imp = 0.0
    best_pair = None

    for i1 in range(n):
        for j1 in range(n):
            a1 = mat[i1, j1]
            inv_a1 = invA[j1, i1]
            k11 = 1.0 - 2.0 * a1 * inv_a1
            for i2 in range(n):
                for j2 in range(n):
                    if i1 == i2 and j1 == j2:
                        continue
                    a2 = mat[i2, j2]
                    inv_a2 = invA[j2, i2]
                    k22 = 1.0 - 2.0 * a2 * inv_a2
                    k12 = -2.0 * a2 * invA[j1, i2]
                    k21 = -2.0 * a1 * invA[j2, i1]
                    detK = k11 * k22 - k12 * k21
                    imp = abs(detK) - 1.0
                    if imp > best_imp:
                        best_imp = imp
                        best_pair = (i1, j1, i2, j2)

    if best_pair and best_imp > tol:
        i1, j1, i2, j2 = best_pair
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        return mat, True
    else:
        return mat, False

def improve_until_no_pair(mat):
    """Repeatedly apply the best improving pair‑flip until none remain."""
    changed = True
    while changed:
        mat, changed = exhaustive_pair_flip(mat)
    return mat

def construct_hadamard_matrix(n=29):
    """
    Search for a ±1 matrix of order n (default 29) with a large absolute determinant.
    The algorithm blends deterministic seeds, aggressive single‑flip hill‑climbing,
    exhaustive two‑flip improvement, and a short deterministic multi‑restart search.
    """
    # ---------- Deterministic seeds ----------
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        circulant_matrix(np.random.RandomState(0).choice([-1, 1], size=n).astype(np.int8)),
    ]

    # Deterministic Sylvester sub‑matrix (top‑left n×n block of order 64)
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < 64:
        H = np.block([[H, H], [H, -H]])
        size <<= 1
    sub_mat = H[np.ix_(range(n), range(n))]
    seeds.append(sub_mat)

    best_mat = None
    best_val = -1.0

    for seed in seeds:
        mat, _ = steepest_ascent(seed)
        mat = improve_until_no_pair(mat)
        try:
            cur_det = abs(float(np.linalg.det(mat.astype(float))))
        except Exception:
            cur_det = 0.0
        if cur_det > best_val:
            best_val = cur_det
            best_mat = mat.copy()

    # ---------- Deterministic multi‑restart ----------
    rng = np.random.RandomState(1)
    for _ in range(20):
        cand = rng.choice([-1, 1], size=(n, n)).astype(np.int8)
        mat, _ = steepest_ascent(cand)
        mat = improve_until_no_pair(mat)
        try:
            cur_det = abs(float(np.linalg.det(mat.astype(float))))
        except Exception:
            cur_det = 0.0
        if cur_det > best_val:
            best_val = cur_det
            best_mat = mat.copy()

    return best_mat.astype(np.int8)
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
