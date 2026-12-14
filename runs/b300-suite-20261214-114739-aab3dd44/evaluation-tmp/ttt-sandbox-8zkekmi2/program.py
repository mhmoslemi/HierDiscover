import numpy as np

def evaluate_sequence(sequence: list) -> float:
    """
    Evaluates a sequence of coefficients with enhanced security checks.
    Returns np.inf if the input is invalid.
    """
    if not isinstance(sequence, list):
        return np.inf
    if not sequence:
        return np.inf
    for x in sequence:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return np.inf
        if np.isnan(x) or np.isinf(x):
            return np.inf
    sequence = [float(x) for x in sequence]
    sequence = [max(0, x) for x in sequence]
    sequence = [min(1000.0, x) for x in sequence]
    n = len(sequence)
    b_sequence = np.convolve(sequence, sequence)
    max_b = max(b_sequence)
    sum_a = np.sum(sequence)
    if sum_a < 0.01:
        return np.inf
    return float(2 * n * max_b / (sum_a**2))


height_sequence_1 = np.array([0.020384450771695532, 0.005780039613202972, 0.0028030647770066904, 0.003981598357357656, 0.00664108259202319, 0.01668349040622605, 0.003371713775097588, 0.006772346569192717, 0.00026567313478630914, 0.002841188639133655, 0.017910879560807755, 0.005207438018258343, 0.0, 0.004733749790801753, 0.010396803774094876, 0.013974519501873341, 0.004894690583390064, 0.004759788078231048, 0.0037137839274138107, 0.005282144270169669, 0.007278129432197467, 0.009955709812281437, 0.0018036486140950356, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0004236451691576205, 0.000141443946314372, 0.0002692998137598494, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.255046121683628e-05, 0.00408537484633221, 0.003969345327457082, 0.0015931223502457493, 0.000996836672163459, 7.717516016120146e-05, 0.0009069235137730517, 0.0012016788999712846, 0.0016263301372027158, 0.0, 0.0004938278722714987, 0.0023386613433698323, 0.0011156953657037723, 0.0007363884393515282, 0.00039426119411377814, 0.0, 0.0, 0.000695338661154403, 0.0008172551714534932, 1.7647923082820612e-05, 6.482812265097254e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0004441538032603059, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.383701021100173e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00031464971193400656, 0.0, 0.0, 0.0, 0.0, 0.0, 0.000372615081730048, 0.0016656040474690799, 0.00036191850324877954, 0.0, 0.0002810582708089531, 0.0, 0.0017678667649229014, 0.0008142250280526957, 0.0007303309219134229, 0.0004628367250100303, 0.004992384884269894, 0.0008764457106041592, 0.0010336154441337132, 0.0038456564586165916, 0.002949109722451639, 0.0010486363895892516, 0.0033300753300623855, 0.0040990779584448075, 0.00556260055168809, 0.00587321457346207, 0.0031305102783655103, 0.002572741276753631, 0.0022064996594674904, 0.005064504625049606, 0.0, 0.0, 0.00017070383743879975, 0.00020168078857122973, 0.0, 0.0012527514303974912, 0.0026048306331029826, 0.0017624181202705212, 0.005021880039626946, 0.005219048088287877, 0.0009988550741808454, 0.0034037097126285686, 0.0, 0.00017083673501753867, 0.0025821753134525785, 0.005747618649054737, 0.006912617307491653, 0.0, 0.0028216755353930876, 0.0058082740046532955, 0.005194169930644291, 0.003956448804014866, 0.0026744139849084543, 0.00753215093082762, 0.008404864627986378, 0.00698378199669598, 0.006057821888777822, 0.005063391728121146, 0.007048898106747129, 0.0075748168695320885, 0.0067856223639441516, 0.005219330147812768, 0.0015952817645622855, 0.0038606759326592507, 0.004880856960284657, 0.0027294454707507943, 0.006887094021817995, 0.007658928519947345, 0.0032945761948555796, 0.0006396031100159177, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0004998914861437181, 0.0012116658347292187, 0.0017514847912375778, 0.0016227832171713788, 0.0020825458481834205, 0.0013091873509428588, 0.001110274746900544, 0.0015021369457557873, 0.002094657038455165, 0.0014539886174414986, 0.00030539320186784795, 0.0010503744653173664, 0.0022236780922481854, 0.0028236019933147493, 0.0024422284776186103, 0.0014893785931244666, 0.0016992610613586084, 0.001276779844750724, 0.001798336341664727, 0.0023306776209838596, 0.0021991287103340254, 0.0028964868407619537, 0.0025463672836181688, 0.002779740466476371, 0.0030377710504167514, 0.0019056408007972288, 0.0024218208958993667, 0.0033450625222519134, 0.0024662933220302385, 0.0005917617389903432, 0.0026476636552986996, 0.0026484779494467385, 0.003248265415533467, 0.0011130140625360081, 0.0017825452073586968, 0.0011322034109479547, 0.001965966817040334, 0.0027740555275360327, 0.0007800619316570381, 0.0019614344673499476, 0.0014258537162915765, 0.001329744271925997, 0.00012759389602042204, 0.0003843920544925537, 0.0, 3.663803812072369e-06, 0.0, 0.0, 0.0004923012156827587, 1.0430016552934936e-05, 0.0, 0.0, 0.0, 0.0, 0.0007816414839766882, 0.0013481683181881603, 0.0004328950332746764, 0.0019354252568794257, 0.0013365958679107271, 0.0012406734306182688, 0.0, 0.0001446782099457693, 0.0, 0.0, 0.0, 0.0, 0.000962261150252435, 0.0015504768053864672, 0.0014946839288898154, 0.0006718237357487978, 0.0017077754312478928, 0.0004697199019748058, 0.003527035035218807, 0.006300530112399537, 0.0009573599357128111, 0.004519813962055592, 0.004697109095075965, 0.00457812475305896, 0.0053098531960946325, 0.003891464002549594, 0.007758049246793235, 0.005957967775568121, 0.003084823193833045, 0.0038620412072031284, 0.00023671617851279045, 0.003071540373445449, 0.00045299522685424983, 0.004316199257598455, 0.001920807051459046, 0.006136515515427895, 0.002848115963952786, 0.004469571995356058, 0.004641673188345324, 0.0052362112528651404, 0.0023713233936234856, 0.002326526424544765, 0.0030839753600762757, 0.0037110145455482653, 0.003101528513228214, 0.002754894049351292, 0.0020534871451816806, 1.5325172237716876e-05, 0.0025963764996750727, 0.0, 0.0006625779016096962, 0.0, 0.0037973408446189544, 0.0021362484190365853, 0.006327831415881533, 0.0060478914629151686, 0.0072606110474358965, 0.005298480677914354, 0.004697450096724327, 0.0029613458295498093, 0.006102506730269176, 0.0051291791943038146, 0.005032365049401045, 0.005814506517653232, 0.005871737101807324, 0.0041100152086606, 0.004442640861944877, 0.003689381483077998, 0.00405364001724868, 0.002836713780229834, 0.0035359481812642216, 0.0036894388026505014, 0.006076034444329358, 0.002725143090993725, 0.001609907032786655, 0.0021424641127194056, 0.0024958905784541485, 0.00227292204051714, 0.006267025795037749, 0.00793814009684034, 0.0077934817723080375, 0.005630552358943139, 0.0041891244116735804, 0.004248900990371461, 0.005076559804397155, 0.0033303456797626244, 0.005550056327805331, 0.006276591943725674, 0.005753902754483571, 0.004028997160304251, 0.00498649234217292, 0.0037848813649187544, 0.003529006472108239, 0.0007094980086950031, 0.0014145230052736981, 0.0027300859745236885, 0.0031483480142048756, 0.0018249361368711963, 0.0027480069531688922, 0.0013802987004370927, 0.0008192060672584739, 0.0011439127953376432, 0.003214669026178943, 0.0055278860422162766, 0.006223697335457477, 0.0037251594944251116, 0.004766726048712743, 0.0037131179966183457, 0.0025099455504636646, 0.0024136440599109056, 0.005299505074464439, 0.003684771361604787, 0.004910496036788892, 0.002968477363631556, 0.0037426137769246055, 0.0038715520744932626, 0.0035462706953100867, 0.0008049604577818344, 0.0029550726302078976, 0.0015015997557149504, 6.077736372003579e-05, 0.0006148688977549186, 0.0019105128230179666, 0.0009453330808568651, 0.0013095694585706869, 0.0005346110316638984, 0.003810026416596374, 0.0041586057679202214, 0.0037857780844792062, 0.0030696466380411036, 0.0046000986557229225, 0.0012140368442270899, 0.0010764248616727267, 0.0024960516768168955, 0.0057873370397645545, 0.006787847020712687, 0.00692948790260799, 0.004175851074804712, 0.005194354757974503, 0.0024018931427190237, 0.0015084532981289832, 0.0024559943573535044, 0.0051358887055225925, 0.001858808928270116, 0.001769494152589318, 0.0007096618063793968, 0.0012816372772058763, 0.0, 0.0, 0.0, 0.004171952261246633, 0.0026035317201020943, 0.0045431306049809545, 0.005673872819385687, 0.005950655468773808, 0.0008594639997669427, 0.0014101565575694193, 4.002745336207519e-05, 0.006243136369628491, 0.006715529064045882, 0.009317606367062184, 0.008620878280779681, 0.009821266099410142])

# ---- model code below ----
"""AC‑1 bound minimizer.

Smooth‑max surrogate with a continuation on β, followed by a quick
hill‑climbing perturbation.  Works on the injected `height_sequence_1`
(if present) and respects the global time budget.
"""

import time
import numpy as np
from scipy.optimize import minimize
from scipy.signal import fftconvolve

# ----------------------------------------------------------------------
# Global deadline and best‑record (used inside the L‑BFGS objective)
# ----------------------------------------------------------------------
_deadline = None            # will be set in propose_candidate
_best_record = None         # {"score":float,"seq":np.ndarray}


class DeadlineException(RuntimeError):
    """Raised when the allocated time budget expires."""
    pass


# ----------------------------------------------------------------------
# Smooth AC‑1 value, gradient and true (unsmoothed) score
# ----------------------------------------------------------------------
def ac_value_gradient(a, beta, task, lam=None):
    """Return (loss, gradient, true_score) for a height vector `a`.

    Parameters
    ----------
    a : array_like
        Non‑negative heights.
    beta : float
        Sharpness of the soft‑max approximation.
    task : {"ac1","ac2"}
        Currently only "ac1" is used.
    lam : optional float
        Not used here (for AC2 extensions).

    Returns
    -------
    loss : float
        Smoothed objective to be minimized.
    grad : ndarray
        Gradient of the loss w.r.t. `a`.
    true_score : float
        Unsmooth maximum value (the actual AC1 bound).
    """
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    S = float(a.sum())
    if n == 0 or S <= 0 or not np.isfinite(S):
        bad = np.inf if task == "ac1" else -np.inf
        return np.inf, np.zeros_like(a), bad

    scale = 2.0 * n / (S * S)
    q = scale * fftconvolve(a, a, mode="full")
    peak = float(q.max())
    # stable log‑sum‑exp
    weights = np.exp(beta * (q - peak))
    Z = float(weights.sum())
    p = weights / Z
    smooth_peak = peak + np.log(Z) / beta

    if task == "ac1":
        loss, w, true_score = smooth_peak, p, peak
    else:   # not used in this challenge
        T = float(q.sum())
        A = (2.0 * np.dot(q, q) + np.dot(q[:-1], q[1:])) / 3.0
        dA = 4.0 * q.copy()
        dA[:-1] += q[1:]
        dA[1:] += q[:-1]
        dA /= 3.0
        B = T * smooth_peak
        dB = smooth_peak + T * p
        true_score = float(A / (T * peak))
        if lam is None:
            loss = -A / B
            w = -dA / B + (A / (B * B)) * dB
        else:
            loss = -(A - lam * B)
            w = -dA + lam * dB

    grad = 2.0 * scale * fftconvolve(w, a[::-1], mode="valid")
    grad -= 2.0 * np.dot(w, q) / S
    return float(loss), grad, float(true_score)


# ----------------------------------------------------------------------
# Helper: normalise to unit sum (fallback to uniform)
# ----------------------------------------------------------------------
def _normalise(a):
    """Return a copy of `a` scaled to have sum = 1 (fallback to uniform)."""
    s = a.sum()
    if s <= 0:
        return np.full_like(a, 1.0 / a.size, dtype=np.float64)
    return a / s


# ----------------------------------------------------------------------
# Objective wrapper for L‑BFGS‑B (updates global best record)
# ----------------------------------------------------------------------
def _objective_ac1(x, beta):
    """Loss and gradient for L‑BFGS‑B; also tracks the best true AC1 score."""
    if time.monotonic() > _deadline:
        raise DeadlineException()
    loss, grad, true_score = ac_value_gradient(x, beta, "ac1")
    global _best_record
    # keep the best true score seen so far (lower is better)
    if true_score < _best_record["score"]:
        _best_record["score"] = true_score
        _best_record["seq"] = np.copy(x)
    return loss, grad


# ----------------------------------------------------------------------
# Fast true AC‑1 score (without safety checks)
# ----------------------------------------------------------------------
def _true_score(seq):
    """Return the AC‑1 bound for a sequence `seq` (sum is not assumed 1)."""
    n = seq.size
    conv = fftconvolve(seq, seq, mode="full")
    max_b = float(conv.max())
    s = float(seq.sum())
    # protective division – the caller ensures s>0
    return 2.0 * n * max_b / (s * s)


# ----------------------------------------------------------------------
# Simple hill‑climbing perturbation (mass transfer between two indices)
# ----------------------------------------------------------------------
def _hill_climb(seq, score, deadline):
    """Local search that moves a small mass between random positions."""
    rng = np.random.default_rng(0xC0FFEE)
    n = seq.size
    # start with a perturbation size that is a few percent of total mass
    sigma = 0.02
    # exponential decay of sigma with remaining time
    while time.monotonic() < deadline - 0.05:
        # decay factor
        remain = deadline - time.monotonic()
        sigma = max(1e-6, sigma * (remain / (deadline - start_time)))
        i = rng.integers(n)
        j = rng.integers(n - 1)
        if j >= i:
            j += 1

        # transferable mass cannot exceed what is present at i
        max_delta = seq[i]
        if max_delta <= 0.0:
            continue
        delta = sigma * rng.random()
        delta = min(delta, max_delta)

        new_seq = seq.copy()
        new_seq[i] -= delta
        new_seq[j] += delta

        new_score = _true_score(new_seq)
        if new_score < score - 1e-12:
            seq = new_seq
            score = new_score
    return seq, score


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def propose_candidate(seed=42, budget_s=1000, **kwargs):
    """Return an improved list of non‑negative heights within the time budget.

    The function respects a global deadline, starts from the injected
    `height_sequence_1` (if any) and runs a continuation of L‑BFGS‑B
    optimisations over increasing smoothing parameters β, followed by a
    cheap hill‑climbing refinement.
    """
    global _deadline, _best_record, start_time
    start_time = time.monotonic()
    # Reserve a small safety margin for final checks/printing.
    _deadline = start_time + budget_s - 1.5

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------------
    # Acquire a feasible parent construction
    # --------------------------------------------------------------
    parent_raw = globals().get("height_sequence_1")
    if isinstance(parent_raw, (list, tuple)):
        parent_arr = np.asarray(parent_raw, dtype=np.float64)
        parent_arr = np.maximum(parent_arr, 0.0)
        if parent_arr.size == 0 or parent_arr.sum() == 0.0:
            parent_arr = None
    else:
        parent_arr = None

    if parent_arr is None:
        # Random start if no parent is supplied.
        length = rng.integers(300, 1800)
        parent_arr = rng.random(length) + 1e-6
        parent_arr = _normalise(parent_arr)
    else:
        parent_arr = _normalise(parent_arr)

    n = parent_arr.size
    if n > 500_000:
        parent_arr = parent_arr[:500_000]
        n = parent_arr.size

    # --------------------------------------------------------------
    # Compute the (authoritative) score of the parent
    # --------------------------------------------------------------
    try:
        parent_score = evaluate_sequence(parent_arr.tolist())
    except Exception:          # safety‑net – should not happen
        parent_score = float("inf")

    # Initialise the global best record used by the L‑BFGS wrapper.
    _best_record = {"score": parent_score, "seq": parent_arr.copy()}

    # --------------------------------------------------------------
    # Continuation schedule for β (start a little sharper because we already have a refined parent)
    # --------------------------------------------------------------
    # log(2n‑1) ≈ 6.8 for n≈433, so β≈200 yields bias ≈0.03.
    # We finish with β≈8000 for sub‑percent bias.
    betas = [200.0, 600.0, 1800.0, 5400.0, 8000.0]

    best_seq = parent_arr.copy()
    best_score = parent_score

    # --------------------------------------------------------------
    # Main optimisation loop over β
    # --------------------------------------------------------------
    for beta in betas:
        if time.monotonic() > _deadline:
            break

        bounds = [(0.0, None) for _ in range(n)]
        x0 = _normalise(best_seq)   # keep sum = 1

        try:
            minimize(
                fun=_objective_ac1,
                x0=x0,
                args=(beta,),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-12, "disp": False},
            )
        except DeadlineException:
            break
        except Exception:
            # Optimiser failure – move on to next β.
            continue

        cand_seq = _best_record["seq"]
        cand_score = _best_record["score"]

        if cand_score < best_score - 1e-12:
            best_seq = cand_seq.copy()
            best_score = cand_score
            # reset global record to the new incumbent
            _best_record = {"score": best_score, "seq": best_seq.copy()}
        else:
            # Stalled – try a cheap jittered restart.
            jitter = rng.normal(scale=0.03, size=n)
            pert = np.maximum(best_seq + jitter, 0.0)
            pert = _normalise(pert)

            # Reset record so that the optimizer can improve it.
            _best_record = {"score": best_score, "seq": best_seq.copy()}
            try:
                minimize(
                    fun=_objective_ac1,
                    x0=pert,
                    args=(beta,),
                    method="L-BFGS-B",
                    jac=True,
                    bounds=bounds,
                    options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-12, "disp": False},
                )
            except DeadlineException:
                break
            except Exception:
                pass

            cand_seq = _best_record["seq"]
            cand_score = _best_record["score"]
            if cand_score < best_score - 1e-12:
                best_seq = cand_seq.copy()
                best_score = cand_score
                _best_record = {"score": best_score, "seq": best_seq.copy()}

    # --------------------------------------------------------------
    # Local hill‑climbing refinement (mass‑transfer moves)
    # --------------------------------------------------------------
    if time.monotonic() < _deadline - 0.3:
        best_seq, best_score = _hill_climb(best_seq, best_score, _deadline)

    # --------------------------------------------------------------
    # Final verification with the authoritative evaluator.
    # --------------------------------------------------------------
    final_seq = _normalise(best_seq).tolist()
    # Clamp per‑height limits required by the evaluator.
    final_seq = [float(max(0.0, min(1000.0, h))) for h in final_seq]

    try:
        final_score = evaluate_sequence(final_seq)
    except Exception:
        final_score = float("inf")

    if final_score < parent_score - 1e-12:
        result_seq = final_seq
        best_score = final_score
        improvement = parent_score - best_score
        change_descr = "beta+perturb+local"
    else:
        result_seq = parent_arr.tolist()
        best_score = parent_score
        improvement = 0.0
        change_descr = "no improvement"

    elapsed = time.monotonic() - start_time
    # --------------------------------------------------------------
    # Compact progress summary (≤ 500 characters)
    # --------------------------------------------------------------
    print(
        f"parentScore={parent_score:.12f} bestScore={best_score:.12f} "
        f"gain={improvement:.12f} len={len(result_seq)} time={elapsed:.2f}s "
        f"change={change_descr}"
    )
    return result_seq