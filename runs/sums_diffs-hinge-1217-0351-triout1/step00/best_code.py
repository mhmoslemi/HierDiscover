import math
initial_set = [0, 1, 2, 4, 5, 9, 12, 13, 14, 16, 17, 21, 24, 25, 26, 28, 29]

# EVOLVE-BLOCK-START
import random, time, math

def _c(arr):
    """Compute C(A) = log(|A+A|/|A|) / log(|A-A|/|A|) for a list of distinct ints."""
    n = len(arr)
    s = set()
    d = set()
    # sumset (i <= j) and full diffset (ordered)
    for i in range(n):
        ai = arr[i]
        for j in range(i, n):
            s.add(ai + arr[j])
        for bj in arr:
            d.add(ai - bj)
    # ratios (always > 1 for n>1)
    r_sum = len(s) / n
    r_diff = len(d) / n
    return math.log(r_sum) / math.log(r_diff)

def construct_set():
    # start from the supplied parent set if it exists
    try:
        base = list(initial_set)
    except NameError:
        # fallback: a tiny known MSTD set
        base = [0, 2, 3, 4, 7, 10, 12, 14]

    if len(base) < 2:
        base = [0, 1]

    # ----- search parameters -----
    MIN_SIZE = 2
    MAX_SIZE = 40                     # keep sets moderate for speed
    VAL_BOUND = 1_000_000
    TIME_LIMIT = 280.0                # seconds (leaving margin)
    T0 = 0.05                         # initial temperature for simulated annealing

    start = time.time()
    best = base[:]
    best_score = _c(best)
    current = best[:]
    cur_score = best_score
    last_improve_iter = 0
    iter_count = 0

    # ----- main search loop -----
    while True:
        now = time.time()
        elapsed = now - start
        if elapsed >= TIME_LIMIT:
            break
        iter_count += 1
        # linear cooling schedule
        T = max(1e-6, T0 * (1.0 - elapsed / TIME_LIMIT))

        op = random.random()
        cand = current[:]
        cand_set = set(cand)
        n = len(cand)

        # ----- generate a neighbour candidate -----
        if op < 0.55:                       # replace one element
            idx = random.randrange(n)
            cur_min = min(cand)
            cur_max = max(cand)
            window = max(10, (cur_max - cur_min) // 2 + 1)
            # try a few local offsets before falling back to global random
            for _ in range(20):
                x = cand[idx] + random.randint(-window, window)
                if -VAL_BOUND <= x <= VAL_BOUND and x not in cand_set:
                    break
            else:
                while True:
                    x = random.randint(-VAL_BOUND, VAL_BOUND)
                    if x not in cand_set:
                        break
            cand[idx] = x
        elif op < 0.85:                     # add a new element (if size permits)
            if n < MAX_SIZE:
                cur_min = min(cand)
                cur_max = max(cand)
                window = max(10, (cur_max - cur_min) // 2 + 5)
                for _ in range(20):
                    x = random.randint(cur_min - window, cur_max + window)
                    if -VAL_BOUND <= x <= VAL_BOUND and x not in cand_set:
                        break
                else:
                    while True:
                        x = random.randint(-VAL_BOUND, VAL_BOUND)
                        if x not in cand_set:
                            break
                cand.append(x)
            else:
                # fall back to a replacement when we cannot grow
                idx = random.randrange(n)
                while True:
                    x = random.randint(-VAL_BOUND, VAL_BOUND)
                    if x not in cand_set:
                        break
                cand[idx] = x
        else:                               # delete an element (if size permits)
            if n > MIN_SIZE:
                idx = random.randrange(n)
                cand.pop(idx)
            else:
                # cannot delete, do a replacement instead
                idx = random.randrange(n)
                while True:
                    x = random.randint(-VAL_BOUND, VAL_BOUND)
                    if x not in cand_set:
                        break
                cand[idx] = x

        # ----- evaluate candidate -----
        try:
            cand_score = _c(cand)
        except Exception:
            continue

        # ----- acceptance rule (simulated annealing) -----
        accept = False
        if cand_score > cur_score:
            accept = True
        else:
            if random.random() < math.exp((cand_score - cur_score) / T):
                accept = True

        if accept:
            current = cand
            cur_score = cand_score
            if cand_score > best_score:
                best = cand[:]
                best_score = cand_score
                last_improve_iter = iter_count

        # ----- occasional restart if no improvement for a while -----
        if iter_count - last_improve_iter > 20000:
            # restart from the best known solution with a small perturbation
            current = best[:]
            cur_score = best_score
            for _ in range(3):
                if len(current) == 0:
                    break
                idx = random.randrange(len(current))
                while True:
                    x = random.randint(-VAL_BOUND, VAL_BOUND)
                    if x not in current:
                        break
                current[idx] = x
            cur_score = _c(current)
            last_improve_iter = iter_count

    # ----- final clean‑up -----
    final_set = sorted(set(best))
    if len(final_set) > 512:
        final_set = final_set[:512]
    return final_set
# EVOLVE-BLOCK-END

MIN_SET_SIZE = 2
MAX_SET_SIZE = 512
MIN_INT = -1_000_000
MAX_INT = 1_000_000


def _sanitize_output(values):
    """Convert arbitrary iterable output into a valid sorted integer list."""
    try:
        raw = list(values)
    except TypeError as e:
        raise ValueError(f"Output is not iterable: {e}")

    ints = []
    for x in raw:
        try:
            xf = float(x)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(xf):
            continue
        xi = int(round(xf))
        xi = max(MIN_INT, min(MAX_INT, xi))
        ints.append(xi)

    unique_vals = sorted(set(ints))
    if len(unique_vals) > MAX_SET_SIZE:
        unique_vals = unique_vals[:MAX_SET_SIZE]

    if len(unique_vals) < MIN_SET_SIZE:
        unique_vals = [0, 1]

    return unique_vals


def _compute_c(values):
    n = len(values)
    sumset = {a + b for a in values for b in values}
    diffset = {a - b for a in values for b in values}

    sum_ratio = len(sumset) / n
    diff_ratio = len(diffset) / n

    if sum_ratio <= 1.0 or diff_ratio <= 1.0:
        return 0.0

    return float(math.log(sum_ratio) / math.log(diff_ratio))


def run_code():
    """Return (A_values, claimed_c)."""
    values = construct_set()
    values = _sanitize_output(values)
    c_value = _compute_c(values)
    return values, c_value


if __name__ == "__main__":
    candidate_values, candidate_c = run_code()
    print(f"|A|={len(candidate_values)}, C(A)={candidate_c:.10f}")
