# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def legendre_matrix(p, diag=-1):
    """Construct a Legendre (Paley) matrix of order p with diagonal entries set to `diag`."""
    qr = {(i * i) % p for i in range(1, p)}  # quadratic residues modulo p (excluding 0)
    M = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            if i == j:
                M[i, j] = diag
            else:
                diff = (i - j) % p
                M[i, j] = 1 if diff in qr else -1
    return M

def sylvester_hadamard(limit):
    """Generate a Sylvester Hadamard matrix of size at least `limit` (next power of two)."""
    size = 1
    H = np.array([[1]], dtype=np.int8)
    while size < limit:
        H = np.block([[H, H],
                      [H, -H]])
        size <<= 1
    return H

# Pre‑computed Sylvester matrix large enough for sub‑matrix extraction.
_FULL_HADAMARD_64 = sylvester_hadamard(64)

def sub_hadamard(m):
    """Return a random m×m sub‑matrix extracted from a Sylvester Hadamard matrix."""
    src = _FULL_HADAMARD_64
    rows = random.sample(range(src.shape[0]), m)
    cols = random.sample(range(src.shape[0]), m)
    return src[np.ix_(rows, cols)].astype(np.int8)

def circulant_matrix(v):
    """Build a circulant ±1 matrix from a vector v."""
    n = len(v)
    idx = (np.arange(n)[:, None] - np.arange(n)[None, :]) % n
    return v[idx]

def orthogonal_sign_seed(n=29):
    """Generate a ±1 matrix by taking the sign of a random orthogonal matrix."""
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    S = np.sign(Q).astype(np.int8)
    S[S == 0] = 1               # replace the extremely rare zeros with +1
    return S

def steepest_ascent(mat, max_iters=None, tol=1e-12):
    """Greedy hill‑climbing that flips the single entry giving the biggest absolute determinant increase."""
    n = mat.shape[0]
    mat = mat.copy()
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

        # Determinant change factor when flipping each entry.
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        aij = mat[i, j]
        f = factor[i, j]

        # Apply the flip.
        mat[i, j] = -aij
        cur_det *= f

        # Sherman‑Morrison rank‑1 update of the inverse.
        delta = -2.0 * aij
        denom = 1.0 + delta * invA[j, i]   # = factor[i, j]
        if abs(denom) < 1e-14:
            invA = np.linalg.inv(mat.astype(float))
        else:
            invA = invA - (delta / denom) * np.outer(invA[:, i], invA[j, :])

    # Re‑compute absolute determinant for safety.
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det

def pair_flip_optimize(mat, attempts=800):
    """Search for a beneficial simultaneous flip of two entries using random sampling."""
    n = mat.shape[0]
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        return mat, False

    best_imp = 0.0
    best_pair = None
    for _ in range(attempts):
        i1 = random.randrange(n)
        j1 = random.randrange(n)
        i2 = random.randrange(n)
        j2 = random.randrange(n)
        if i1 == i2 and j1 == j2:
            continue
        a1 = mat[i1, j1]
        a2 = mat[i2, j2]

        k11 = 1.0 - 2.0 * a1 * invA[j1, i1]
        k22 = 1.0 - 2.0 * a2 * invA[j2, i2]
        k12 = -2.0 * a2 * invA[j1, i2]
        k21 = -2.0 * a1 * invA[j2, i1]
        detK = k11 * k22 - k12 * k21
        imp = abs(detK) - 1.0
        if imp > best_imp:
            best_imp = imp
            best_pair = (i1, j1, i2, j2)

    if best_pair and best_imp > 1e-12:
        i1, j1, i2, j2 = best_pair
        mat[i1, j1] = -mat[i1, j1]
        mat[i2, j2] = -mat[i2, j2]
        return mat, True
    return mat, False

def escape_and_optimize(mat, attempts=5, flips_per_attempt=5):
    """Perform a few random perturbations followed by a steepest‑ascent optimisation."""
    best = mat.copy()
    best_val = abs(float(np.linalg.det(best.astype(float))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = steepest_ascent(pert)
        if val > best_val:
            best_val = val
            best = pert.copy()
    return best, best_val

def post_optimize(mat):
    """Apply a few rounds of pair‑flip improvements followed by steepest ascent."""
    for _ in range(3):
        mat, improved = pair_flip_optimize(mat, attempts=800)
        if improved:
            mat, _ = steepest_ascent(mat)
        else:
            break
    return mat

def construct_hadamard_matrix(n=29):
    """Search for a ±1 matrix of order n with a large absolute determinant."""
    start_time = time.time()
    time_budget = 470.0   # stay comfortably below the 500 s per‑run limit

    # ---- Deterministic + high‑quality seeds ----
    seeds = [
        legendre_matrix(n, diag=-1),
        legendre_matrix(n, diag=1),
        sub_hadamard(n),
        circulant_matrix(np.random.choice([-1, 1], size=n).astype(np.int8)),
    ]
    # a few orthogonal‑sign seeds
    for _ in range(3):
        seeds.append(orthogonal_sign_seed(n))

    best_mat = None
    best_val = -1.0
    for seed in seeds:
        mat, _ = steepest_ascent(seed)
        mat = post_optimize(mat)
        val = abs(float(np.linalg.det(mat.astype(float))))
        if val > best_val:
            best_val = val
            best_mat = mat.copy()

    # ---- Probabilistic multi‑restart search ----
    # Relative probabilities for the different candidate‑generation strategies.
    probs = {
        'random':   0.18,
        'sub':      0.12,
        'leg_neg':  0.12,
        'leg_pos':  0.08,
        'circ':     0.08,
        'orth':     0.12,
        'perturb':  0.18,
        'reuse':    0.12,
    }
    keys = list(probs.keys())
    cum = []
    s = 0.0
    for k in keys:
        s += probs[k]
        cum.append(s)

    bound = n ** (n / 2)   # Hadamard bound

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < cum[0]:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < cum[1]:
            cand = sub_hadamard(n)
        elif r < cum[2]:
            cand = legendre_matrix(n, diag=-1)
        elif r < cum[3]:
            cand = legendre_matrix(n, diag=1)
        elif r < cum[4]:
            v = np.random.choice([-1, 1], size=n).astype(np.int8)
            cand = circulant_matrix(v)
        elif r < cum[5]:
            cand = orthogonal_sign_seed(n)
        elif r < cum[6]:
            # Small perturbation of the current best.
            cand = best_mat.copy()
            flip_frac = random.uniform(0.03, 0.07)
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i, j = divmod(idx, n)
                cand[i, j] = -cand[i, j]
        else:
            cand = best_mat.copy()

        # Local optimisation.
        cand, _ = steepest_ascent(cand)
        cand = post_optimize(cand)
        cand_val = abs(float(np.linalg.det(cand.astype(float))))

        # Occasional pair‑flip escape.
        if random.random() < 0.28:
            cand, improved = pair_flip_optimize(cand, attempts=800)
            if improved:
                cand, _ = steepest_ascent(cand)
                cand = post_optimize(cand)
                cand_val = abs(float(np.linalg.det(cand.astype(float))))

        # Occasional random‑perturbation escape.
        if random.random() < 0.18:
            cand, cand_val = escape_and_optimize(cand, attempts=3, flips_per_attempt=5)

        if cand_val > best_val:
            best_val = cand_val
            best_mat = cand.copy()
            if best_val > 0.995 * bound:
                break

    # Final polishing.
    best_mat = post_optimize(best_mat)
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
