# EVOLVE-BLOCK-START
import numpy as np

def construct_hadamard_matrix(n=29):
    """
    Construct a {±1} matrix of order 29 with (near‑)maximal determinant.
    The implementation uses the Williamson construction for orders 4k+1.
    """
    # Only the target order is supported; otherwise fall back to a random matrix.
    if n != 29:
        return np.random.choice([-1, 1], size=(n, n))

    # 29 = 4*k + 1  →  k = 7
    k = (n - 1) // 4
    assert 4 * k + 1 == n

    # ------------------------------------------------------------
    # Step 1 – generate all symmetric circulant ±1 matrices of size k.
    # ------------------------------------------------------------
    half = (k + 1) // 2                     # independent signs (including the centre)
    candidates = []                         # list of (matrix, matrix_squared)

    for bits in range(1 << half):
        # Build the palindrome sequence of length k from the lower half bits.
        seq_half = [1 if (bits >> i) & 1 else -1 for i in range(half)]
        full_seq = seq_half + [seq_half[k - i] for i in range(half, k)]

        # Circulant matrix: row i is the sequence rotated by i.
        rows = [np.roll(full_seq, i) for i in range(k)]
        mat = np.stack(rows).astype(int)

        # Pre‑compute mat·mat (used in the Williamson condition).
        mat_sq = mat @ mat
        candidates.append((mat, mat_sq))

    # ------------------------------------------------------------
    # Step 2 – brute‑force search for a Williamson quadruple.
    # ------------------------------------------------------------
    target = 4 * k
    targetI = np.eye(k, dtype=int) * target
    N = len(candidates)

    for i in range(N):
        A, A2 = candidates[i]
        for j in range(N):
            B, B2 = candidates[j]
            for l in range(N):
                C, C2 = candidates[l]
                partial = A2 + B2 + C2
                needed_D2 = targetI - partial
                # Look for a D whose square matches the required matrix.
                for m in range(N):
                    D, D2 = candidates[m]
                    if np.array_equal(D2, needed_D2):
                        # ------------------------------------------------
                        # Step 3 – assemble the 29×29 matrix.
                        # ------------------------------------------------
                        core = np.block([
                            [ A,  B,  C,  D],
                            [-B,  A, -D,  C],
                            [-C,  D,  A, -B],
                            [-D, -C,  B,  A]
                        ])
                        H = np.ones((n, n), dtype=int)
                        H[1:, 1:] = core
                        return H

    # (The search should always succeed for k = 7; the fallback is a random matrix.)
    return np.random.choice([-1, 1], size=(n, n))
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
