#!/usr/bin/env python3
"""Standalone, read-only run analysis. Requires numpy, pandas, matplotlib.

python3.11 icml_group_size_analysis/analyze_group_size.py
python3.11 icml_group_size_analysis/analyze_group_size.py --reuse-snapshot

All outputs, including a compact immutable input snapshot, stay in --output.
No training, candidate execution, checkpoint loading, or remote access occurs.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHODS = {"entropic": "RS-GRPO", "hinge": "PRPO"}
K_SUB = (4, 6, 8, 12, 16)
KAPPA = 0.7
EPS = 1e-12
COLORS = {"RS-GRPO": "#0072B2", "PRPO": "#D55E00"}
META_KEYS = ("group", "rollout", "node_id", "parent_id", "parent_group",
             "reward", "valid", "raw_score", "advantage", "ttt_advantage",
             "advantage_mode", "n_response_tokens", "failure_kind")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def numeric(value):
    return value is not None and np.isfinite(value)


def adaptive_advantages(rewards):
    """Vectorized literal adaptive-beta LOO rule in training/advantage.py.

    Leading dimensions are independent groups. Preserves the original beta
    ceiling's doubling overshoot, 60 bisections, and denominator epsilon.
    """
    r = np.asarray(rewards, dtype=np.float64)
    shape = r.shape
    k = shape[-1]
    r = r.reshape(-1, k)
    shifted = r - r.max(axis=1, keepdims=True)
    constant = np.ptp(r, axis=1) < EPS
    if k < 2:
        return np.zeros(shape)

    def kl(beta):
        logits = beta[:, None] * shifted
        log_z = np.log(np.exp(logits).sum(axis=1, keepdims=True))
        log_q = logits - log_z
        return (np.exp(log_q) * (log_q + math.log(k))).sum(axis=1)

    hi = np.ones(len(r))
    budget = math.log(2)
    for _ in range(21):
        grow = (~constant) & (hi < 1e6) & (kl(hi) < budget)
        if not grow.any():
            break
        hi[grow] *= 2
    solve = (~constant) & (kl(hi) >= budget)
    lo = np.zeros(len(r))
    for _ in range(60):
        mid = (lo + hi) * .5
        below = kl(mid) < budget
        lo = np.where(solve & below, mid, lo)
        hi = np.where(solve & ~below, mid, hi)
    e = np.exp(hi[:, None] * shifted)
    result = e / ((e.sum(axis=1, keepdims=True) - e) / (k - 1) + EPS) - 1
    result[constant] = 0
    return result.reshape(shape)


def frontier_scale(rewards, valid, frontier):
    v = np.asarray(rewards)[valid]
    if not len(v):
        return 0.0
    med, q75, q95 = np.quantile(v, [.5, .75, .95])
    if q95 > q75:
        return float(q95 - q75)
    if q95 > med:
        return float(q95 - med)
    return float(max(v.max(), frontier) - min(v.min(), frontier))


def hinge(rewards, valid, sibling, frontier, scale=None):
    if frontier is None:
        return sibling.copy()
    if scale is None:
        scale = frontier_scale(rewards, valid, frontier)
    lever = np.full(np.shape(rewards), -1.0)
    lever[valid] = np.tanh((rewards[valid] - frontier) / scale) if scale else 0.0
    with np.errstate(divide="ignore"):
        return np.expm1(np.log1p(sibling) + KAPPA * lever)


def read_meta(path):
    # Numeric and identity fields precede the potentially huge construction.
    with path.open() as handle:
        prefix = handle.read(16384)
    result = {}
    decoder = json.JSONDecoder()
    for key in META_KEYS:
        match = re.search(r'"' + key + r'"\s*:\s*', prefix)
        if match:
            try:
                result[key] = decoder.raw_decode(prefix[match.end():])[0]
            except json.JSONDecodeError:
                pass
    if any(key not in result for key in ("group", "rollout", "n_response_tokens")):
        full = json.loads(path.read_text())
        result = {key: full.get(key) for key in META_KEYS}
    return result, sha(prefix.encode())


def collect(root, out):
    runs, steps, manifest, issues = [], [], [], []
    for cp in sorted(root.rglob("config.json")):
        if "_restarted_steps" in cp.parts:
            continue
        cfg_bytes = cp.read_bytes()
        cfg = json.loads(cfg_bytes)
        run = str(cp.parent.relative_to(root))
        cohort = "archived" if any(x.startswith("_") for x in Path(run).parts) else "primary"
        variant = cfg.get("problem", "unknown")
        if variant == "circle_packing":
            variant += f"_n{cfg.get('num_circles', 'unknown')}"
        info = dict(run=run, cohort=cohort, problem=cfg.get("problem"), variant=variant,
                    configured_method=cfg.get("advantage_mode"), configured_G=cfg.get("groups_per_step"),
                    configured_K=cfg.get("group_size"), requested_steps=cfg.get("num_steps"),
                    final_marker=(cp.parent / "final.summary.json").exists(), config=cfg,
                    completed_steps=0, duplicate_of=None)
        runs.append(info)
        manifest.append(dict(path=str(cp.relative_to(root)), sha256=sha(cfg_bytes)))
        history_best = None
        for sp in sorted(cp.parent.glob("step*/step*.summary.json")):
            raw = sp.read_bytes()
            summary = json.loads(raw)
            if summary.get("completed") is not True:
                continue
            rows = summary.get("advantage_plot_rollouts")
            files = sorted(sp.parent.glob("*group*_rollout*.meta.json"))
            metadata = {}
            meta_digest = hashlib.sha256()
            for mp in files:
                meta, digest = read_meta(mp)
                metadata[(meta["group"], meta["rollout"])] = meta
                meta_digest.update((mp.name + digest).encode())
            if rows is None:
                rows = list(metadata.values())
            else:
                rows = [{**metadata.get((m["group"], m["rollout"]), {}), **m} for m in rows]
            if not rows:
                issues.append(dict(run=run, step=summary["step"], issue="completed summary has no rollout rows"))
                continue
            rows = sorted(rows, key=lambda m: (m["group"], m["rollout"]))
            groups = collections.Counter(m["group"] for m in rows)
            counts = sorted(set(groups.values()))
            g, k = len(groups), counts[0] if len(counts) == 1 else None
            modes = sorted(set(m.get("advantage_mode", cfg.get("advantage_mode")) for m in rows))
            if len(modes) != 1:
                raise ValueError(f"mixed methods in {sp}")
            mode = modes[0]
            method = METHODS.get(mode, mode)
            planned = summary.get("planned_rollouts")
            if planned != len(rows) or (k is not None and g * k != len(rows)):
                issues.append(dict(run=run, step=summary["step"], issue=f"budget mismatch: planned={planned}, rows={len(rows)}, groups={groups}"))
            if (summary.get("groups_per_step"), summary.get("group_size")) != (g, k):
                issues.append(dict(run=run, step=summary["step"], issue="summary G,K differs from observed rollout grouping"))
            missing_tokens = sum(not numeric(m.get("n_response_tokens")) for m in rows)
            if missing_tokens:
                issues.append(dict(run=run, step=summary["step"], issue=f"{missing_tokens} missing token lengths; excluded from token diagnostics"))
            frontier = summary.get("hinge_frontier_before") if mode == "hinge" else history_best
            frontier_source = "saved_pre_step" if mode == "hinge" else "reconstructed_from_previous_completed_steps"
            vr = [m["reward"] for m in rows if m["valid"]]
            if vr:
                history_best = max(max(vr), history_best if history_best is not None else -math.inf)
            pp = sp.parent / f"step{summary['step']:02}.parents.json"
            parents = []
            if pp.exists():
                pb = pp.read_bytes()
                parents = json.loads(pb).get("parents", [])
                manifest.append(dict(path=str(pp.relative_to(root)), sha256=sha(pb)))
            fingerprint = sha(json.dumps([(m.get("node_id"), m["reward"], m["valid"], m.get("advantage")) for m in rows], sort_keys=True).encode())
            item = dict(run=run, cohort=cohort, problem=info["problem"], variant=variant,
                        method=method, mode=mode, step=int(summary["step"]), G=g, K=k,
                        K_values=counts, rollouts=len(rows), planned_rollouts=planned,
                        frontier=frontier, frontier_source=frontier_source, summary=summary,
                        rows=rows, parents=parents, fingerprint=fingerprint,
                        missing_tokens=missing_tokens, summary_path=str(sp.relative_to(root)))
            steps.append(item)
            manifest.append(dict(path=str(sp.relative_to(root)), sha256=sha(raw), metadata_prefix_digest=meta_digest.hexdigest()))
            info["completed_steps"] += 1
        print(f"Collected {run}: {info['completed_steps']} completed steps", flush=True)
    by_run = {r["run"]: {s["step"]: s["fingerprint"] for s in steps if s["run"] == r["run"]} for r in runs}
    overlaps = []
    for i, a in enumerate(runs):
        for b in runs[i+1:]:
            da, db = by_run[a["run"]], by_run[b["run"]]
            shared = [k for k in da.keys() & db.keys() if da[k] == db[k]]
            if shared:
                overlaps.append(dict(run_a=a["run"], run_b=b["run"], identical_steps=shared))
            if shared and len(shared) == min(len(da), len(db)):
                small, large = (a, b) if len(da) <= len(db) else (b, a)
                small["duplicate_of"] = large["run"]
    snapshot = dict(runs=runs, steps=steps, issues=issues, overlaps=overlaps,
                    manifest=manifest, captured_utc=datetime.now(timezone.utc).isoformat())
    with gzip.open(out / "input_snapshot.json.gz", "wt") as handle:
        json.dump(snapshot, handle, separators=(",", ":"), allow_nan=False)
    return snapshot


def weight_metrics(a, tokens, stale):
    a = np.asarray(a, float)
    token_ok = np.isfinite(tokens).all() and tokens.sum() > 0
    w = np.maximum(a, 0)
    tw = w * tokens if token_ok else np.full_like(w, np.nan)
    def ess(x):
        return float(x.sum() ** 2 / np.square(x).sum()) if np.square(x).sum() else 0.0
    n_top = max(1, math.ceil(.05 * len(a)))
    pos_mass = tw.sum()
    mean = float(np.average(a, weights=tokens)) if token_ok else np.nan
    return dict(mean_advantage=float(a.mean()), token_mean_advantage=mean,
                std_advantage=float(a.std()), token_std_advantage=float(np.sqrt(np.average((a-mean)**2, weights=tokens))) if token_ok else np.nan,
                p95_abs_advantage=float(np.quantile(abs(a), .95)), p99_abs_advantage=float(np.quantile(abs(a), .99)),
                max_positive_stale=float(max(0, a[stale].max())) if stale.any() else np.nan,
                positive_ess=ess(w), positive_token_ess=ess(tw) if token_ok else np.nan,
                positive_token_ess_fraction=ess(tw)/len(a) if token_ok else np.nan,
                top5_positive_token_mass=float(np.sort(tw)[-n_top:].sum()/pos_mass) if pos_mass > 0 else np.nan,
                stale_positive_token_mass=float(tw[stale].sum()/pos_mass) if pos_mass > 0 else np.nan,
                positive_fraction=float((a > 0).mean()), stale_spike_rate=float((a[stale] > 1).mean()) if stale.any() else np.nan)


def empirical(snapshot, out):
    inventory, diagnostics, group_rows, regimes, audit = [], [], [], [], []
    run_lookup = {r["run"]: r for r in snapshot["runs"]}
    for info in snapshot["runs"]:
        ss = sorted([s for s in snapshot["steps"] if s["run"] == info["run"]], key=lambda s: s["step"])
        schedule = list(dict.fromkeys((s["G"], s["K"], s["rollouts"]) for s in ss))
        status = "final_marker" if info["final_marker"] else "no_completed_steps" if not ss else "completed_prefix_only"
        cfg = info["config"]
        inventory.append({k: v for k, v in info.items() if k != "config"} | dict(
            status=status, observed_schedule=json.dumps(schedule), completed_rollouts=sum(s["rollouts"] for s in ss),
            seed=cfg.get("seed"), sandbox_timeout_s=cfg.get("sandbox_timeout_s"), learning_rate=cfg.get("learning_rate"),
            puct_c=cfg.get("puct_c"), coder_model=cfg.get("coder_model_name"), target=cfg.get("target")))
        for design in schedule:
            selected = [s for s in ss if (s["G"], s["K"], s["rollouts"]) == design]
            regimes.append(dict(run=info["run"], cohort=info["cohort"], variant=info["variant"],
                                method=selected[0]["method"], G=design[0], K=design[1], rollouts_per_step=design[2],
                                steps=json.dumps([s["step"] for s in selected]), n_steps=len(selected),
                                evaluated_rollouts=sum(s["rollouts"] for s in selected), run_status=status,
                                duplicate_of=info["duplicate_of"]))
        total = 0
        updates = 0
        previous_best = None
        parent_ids, ancestor_ids, roots = set(), set(), set()
        for s in ss:
            rows, summary = s["rows"], s["summary"]
            rewards = np.array([m["reward"] for m in rows], float)
            valid = np.array([m["valid"] for m in rows], bool)
            tokens = np.array([m.get("n_response_tokens", np.nan) for m in rows], float)
            b = s["frontier"]
            stale = valid & (rewards < b) if b is not None else np.zeros(len(rows), bool)
            groups = collections.defaultdict(list)
            for i, m in enumerate(rows):
                groups[m["group"]].append(i)
            degenerate = []
            for gid, indices in groups.items():
                ix = np.array(indices)
                vr = rewards[ix][valid[ix]]
                low_valid = len(vr) <= 1
                constant = len(vr) >= 2 and np.ptp(vr) == 0
                constant_eps = len(vr) >= 2 and np.ptp(vr) <= EPS
                all_stale = bool(np.all(rewards[ix] < b)) if b is not None else None
                valid_stale = bool(len(vr) and np.all(vr < b)) if b is not None else None
                degenerate.append(low_valid or constant or bool(all_stale))
                group_rows.append(dict(run=s["run"], variant=s["variant"], method=s["method"], step=s["step"], group=gid,
                                       G=s["G"], K=len(ix), valid_rollouts=len(vr), low_valid=low_valid,
                                       constant_valid=constant, constant_valid_1e12=constant_eps,
                                       delta_valid=float(np.ptp(vr)) if len(vr) else np.nan,
                                       all_rollouts_stale=all_stale, all_valid_stale=valid_stale,
                                       no_breakthrough=bool(not len(vr) or np.all(vr <= b)) if b is not None else None))
            total += s["rollouts"]
            did_update = not summary.get("training_disabled", False) and summary.get("training_seconds", 0) > 0
            if "spo_rs_policy_updated" in summary:
                did_update = bool(summary["spo_rs_policy_updated"])
            updates += int(did_update)
            selected_parents = {m.get("parent_id") for m in rows if m.get("parent_id")}
            old_count = len(parent_ids)
            parent_ids.update(selected_parents)
            depths = []
            for parent in s["parents"]:
                lineage = parent.get("ancestor_ids", [])
                ancestor_ids.update(lineage)
                roots.add(lineage[-1] if lineage else parent.get("parent_id"))
                depths.append(len(lineage))
            best = summary.get("best_seen_raw_score")
            maximize = bool(summary.get("result_maximize", False))
            gain = ((best-previous_best) * (1 if maximize else -1)) if numeric(best) and numeric(previous_best) else np.nan
            if numeric(best):
                previous_best = best
            base = {k: s[k] for k in ("run", "cohort", "variant", "problem", "method", "step", "G", "K", "rollouts")}
            base.update(cumulative_rollouts=total, cumulative_updates=updates, updates_per_1000=1000*updates/total,
                        frontier=b, valid_rate=float(valid.mean()), best_raw_score=best, maximize=maximize,
                        score_gain=gain, gain_per_100=100*gain/s["rollouts"], improved=bool(gain > 0) if numeric(gain) else None,
                        meaningful_improved=bool(gain > EPS) if numeric(gain) else None,
                        unique_parents=len(parent_ids), new_parents=len(parent_ids)-old_count,
                        unique_parents_per_1000=1000*len(parent_ids)/total,
                        unique_ancestors=len(ancestor_ids), unique_roots=len(roots),
                        mean_parent_depth=float(np.mean(depths)) if depths else np.nan,
                        degeneracy_rate=float(np.mean(degenerate)), duplicate_of=info["duplicate_of"],
                        inference="observed_saved_coefficients", tokens=float(tokens.sum()),
                        breakthrough_count=int((valid & (rewards > b)).sum()) if b is not None else None)
            s["empirical"] = base
            s["reference_ok"] = False
            if s["K"] is not None and s["mode"] in METHODS:
                group_ref = adaptive_advantages(rewards.reshape(s["G"], s["K"])).ravel()
                saved = np.array([m.get("ttt_advantage", np.nan) for m in rows], float)
                err = float(np.max(abs(saved-group_ref)))
                href = hinge(rewards, valid, group_ref, b)
                applied = np.array([m["advantage"] for m in rows], float)
                aerr = float(np.max(abs(applied - (href if s["mode"] == "hinge" else group_ref))))
                s["reference_ok"] = bool(np.allclose(saved, group_ref, rtol=1e-9, atol=1e-10) and np.allclose(applied, href if s["mode"] == "hinge" else group_ref, rtol=1e-9, atol=1e-10))
                audit.append(dict(run=s["run"], step=s["step"], sibling_max_abs_error=err,
                                  applied_max_abs_error=aerr, reference_ok=s["reference_ok"]))
            for name, key in [("sibling", "ttt_advantage"), ("applied", "advantage")]:
                a = np.array([m.get(key, np.nan) for m in rows], float)
                if np.isfinite(a).all():
                    diagnostics.append(base | dict(objective=name) | weight_metrics(a, tokens, stale))
    pd.DataFrame(inventory).to_csv(out / "run_inventory.csv", index=False)
    pd.DataFrame(regimes).to_csv(out / "run_regimes.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out / "group_diagnostics.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "step_diagnostics.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "reference_reconstruction.csv", index=False)
    designs = pd.DataFrame(regimes)
    grouped = designs.groupby(["cohort", "variant", "method", "G", "K", "rollouts_per_step"], dropna=False).agg(
        run_count=("run", "nunique"), completed_steps=("n_steps", "sum"), evaluated_rollouts=("evaluated_rollouts", "sum"),
        runs=("run", lambda x: ";".join(x))).reset_index()
    grouped.to_csv(out / "grouped_inventory.csv", index=False)
    return pd.DataFrame(diagnostics), grouped


def matched_comparisons(df, out):
    observed = df[df.objective.eq("applied") & df.duplicate_of.isna()]
    budgets, step_matches, rates = [], [], []
    for (cohort, variant), subset in observed.groupby(["cohort", "variant"]):
        by_run = {run: x.sort_values("step") for run, x in subset.groupby("run")}
        if len(by_run) < 2:
            continue
        common_budget = set.intersection(*(set(x.cumulative_rollouts) for x in by_run.values()))
        common_steps = set.intersection(*(set(x.step) for x in by_run.values()))
        for budget in sorted(common_budget):
            for run, x in by_run.items():
                row = x[x.cumulative_rollouts.eq(budget)].iloc[0].to_dict()
                row["matching"] = "exact_cumulative_rollouts"
                budgets.append(row)
        for step in sorted(common_steps):
            for run, x in by_run.items():
                row = x[x.step.eq(step)].iloc[0].to_dict()
                row["matching"] = "step_index_only_budgets_may_differ"
                step_matches.append(row)
    for run, x in observed.groupby("run"):
        x = x.sort_values("step")
        transitions = x[x.score_gain.notna()]
        if transitions.empty:
            continue
        n_eval = transitions.rollouts.sum()
        rates.append(dict(run=run, variant=x.variant.iloc[0], method=x.method.iloc[0], cohort=x.cohort.iloc[0],
                          transitions=len(transitions), evaluated_rollouts_after_first_step=n_eval,
                          improvement_events=int(transitions.improved.sum()),
                          events_per_100=100*transitions.improved.sum()/n_eval,
                          events_per_step=transitions.improved.mean(), score_gain_per_100=100*transitions.score_gain.sum()/n_eval,
                          score_gain_per_step=transitions.score_gain.mean(), final_best=x.best_raw_score.iloc[-1]))
    pd.DataFrame(budgets).to_csv(out / "matched_budget.csv", index=False)
    pd.DataFrame(step_matches).to_csv(out / "matched_step.csv", index=False)
    pd.DataFrame(rates).to_csv(out / "improvement_rates.csv", index=False)
    return pd.DataFrame(budgets), pd.DataFrame(step_matches)


def offline(snapshot, out, seed, draws):
    items, scale_rows, rank_rows, excluded = [], [], [], []
    run_info = {r["run"]: r for r in snapshot["runs"]}
    for s in snapshot["steps"]:
        if s["mode"] not in METHODS or run_info[s["run"]]["duplicate_of"]:
            continue
        if s["K"] is None or s["K"] < 12 or s["frontier"] is None or not s.get("reference_ok"):
            excluded.append(dict(run=s["run"], step=s["step"], reason="missing frontier, nonrectangular/small group, or reference reconstruction mismatch"))
            continue
        g, full_k = s["G"], s["K"]
        rows = s["rows"]
        r = np.array([m["reward"] for m in rows], float).reshape(g, full_k)
        v = np.array([m["valid"] for m in rows], bool).reshape(g, full_k)
        b = s["frontier"]
        ref_rs = adaptive_advantages(r)
        full_scale = frontier_scale(r, v, b)
        ref_prpo = hinge(r, v, ref_rs, b, full_scale)
        base = dict(run=s["run"], cohort=s["cohort"], variant=s["variant"], source_method=s["method"], step=s["step"], G=g, K_full=full_k)
        for sub_k in K_SUB:
            if sub_k > full_k:
                continue
            entropy = int(sha(f"{seed}|{s['run']}|{s['step']}|{sub_k}".encode())[:16], 16)
            rng = np.random.default_rng(entropy)
            local_ix = np.argsort(rng.random((draws, g, full_k)), axis=-1)[..., :sub_k]
            indices = local_ix + np.arange(g)[None, :, None]*full_k
            sr = r.ravel()[indices]
            sv = v.ravel()[indices]
            ars = adaptive_advantages(sr)
            scales = np.array([frontier_scale(sr[d], sv[d], b) for d in range(draws)])
            aprpo = np.stack([hinge(sr[d], sv[d], ars[d], b, scales[d]) for d in range(draws)])
            scale_rows.append(base | dict(K_sub=sub_k, batch_rollouts=g*sub_k, draws=draws, full_scale=full_scale,
                                         mean_scale=float(scales.mean()), std_scale=float(scales.std(ddof=1)),
                                         cv_scale=float(scales.std(ddof=1)/scales.mean()) if scales.mean() > 0 else np.nan,
                                         zero_scale_fraction=float((scales == 0).mean()), tiny_scale_fraction=float(((scales > 0)&(scales < EPS)).mean()),
                                         p05_scale=float(np.quantile(scales,.05)), p95_scale=float(np.quantile(scales,.95))))
            flat_ix = indices.ravel()
            count = np.bincount(flat_ix, minlength=g*full_k)
            for method, vals, ref in [("RS-GRPO", ars, ref_rs), ("PRPO", aprpo, ref_prpo)]:
                flat = vals.ravel()
                reference = ref.ravel()[flat_ix]
                sum_a = np.bincount(flat_ix, weights=flat, minlength=g*full_k)
                sq_a = np.bincount(flat_ix, weights=flat**2, minlength=g*full_k)
                sq_err = np.bincount(flat_ix, weights=(flat-reference)**2, minlength=g*full_k)
                flips = np.bincount(flat_ix, weights=((flat>0)!=(reference>0)), minlength=g*full_k)
                spikes = np.bincount(flat_ix, weights=(flat>1), minlength=g*full_k)
                new_spikes = np.bincount(flat_ix, weights=((flat>1)&(reference<=1)), minlength=g*full_k)
                for i in range(g*full_k):
                    rv, valid = r.ravel()[i], v.ravel()[i]
                    stratum = "invalid" if not valid else "stale" if rv < b else "breakthrough" if rv > b else "tie"
                    variance = max(0., (sq_a[i]-sum_a[i]**2/count[i])/(count[i]-1)) if count[i]>=2 else np.nan
                    items.append(base | dict(K_sub=sub_k, objective=method, rollout_index=i, stratum=stratum,
                                             reference_advantage=float(ref.ravel()[i]), inclusion_count=int(count[i]),
                                             variance=variance, mean_sub_advantage=float(sum_a[i]/count[i]) if count[i] else np.nan,
                                             squared_error_sum=float(sq_err[i]), sign_flips=int(flips[i]), spike_count=int(spikes[i]),
                                             new_spike_count=int(new_spikes[i])))
                a = vals.reshape(draws, -1)
                ref_selected = ref.ravel()[indices].reshape(draws, -1)
                pi, pj = np.triu_indices(g*sub_k, 1)
                dr = ref_selected[:,pi]-ref_selected[:,pj]
                da = a[:,pi]-a[:,pj]
                comparable = (abs(dr)>EPS)&(abs(da)>EPS)
                errors = comparable & ((dr>0)!=(da>0))
                rank_rows.append(base | dict(K_sub=sub_k, objective=method, comparable_pairs=int(comparable.sum()),
                                            inverted_pairs=int(errors.sum()), rank_error=float(errors.sum()/comparable.sum()) if comparable.any() else np.nan))
        print(f"Offline {s['run']} step {s['step']}: G={g}, K={full_k}, {draws} draws", flush=True)
    pd.DataFrame(items).to_csv(out / "offline_per_rollout.csv.gz", index=False, compression="gzip")
    pd.DataFrame(scale_rows).to_csv(out / "offline_scale_stability.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(out / "offline_rank_errors.csv", index=False)
    pd.DataFrame(excluded).to_csv(out / "offline_exclusions.csv", index=False)
    detail = pd.DataFrame(items)
    summaries = []
    keys = ["run", "cohort", "variant", "source_method", "K_full", "G", "K_sub", "objective", "stratum"]
    for key, x in detail.groupby(keys):
        n = x.inclusion_count.sum()
        sums = dict(zip(keys, key))
        eligible = x.inclusion_count.ge(2)
        relative = x.loc[eligible, "variance"]/(1+x.loc[eligible, "reference_advantage"])**2
        relative = relative.replace([np.inf, -np.inf], np.nan)
        summaries.append(sums | dict(reference_rollouts=len(x), observed_rollouts=int(x.inclusion_count.gt(0).sum()),
                                     variance_eligible_rollouts=int(eligible.sum()), inclusion_observations=int(n),
                                     mean_inclusions=float(x.inclusion_count.mean()), mean_variance=float(x.variance.mean()),
                                     normalized_variance=float(relative.mean()), mse=float(x.squared_error_sum.sum()/n) if n else np.nan,
                                     sign_flip_rate=float(x.sign_flips.sum()/n) if n else np.nan,
                                     spike_rate=float(x.spike_count.sum()/n) if n else np.nan,
                                     new_spike_rate=float(x.new_spike_count.sum()/n) if n else np.nan,
                                     reference_spike_rate=float(x.reference_advantage.gt(1).mean())))
    result = pd.DataFrame(summaries)
    result.to_csv(out / "offline_summary.csv", index=False)
    return result


def plot_style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "axes.titlesize":9,
                         "axes.labelsize":8, "legend.fontsize":7, "pdf.fonttype":42,
                         "ps.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.grid":True, "grid.alpha":.18, "savefig.dpi":300})


def save_fig(fig, out, name):
    fig.savefig(out/f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out/f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def figures(df, boot, out):
    plot_style()
    observed = df[df.objective.eq("applied") & df.duplicate_of.isna()]
    variants = sorted(observed.variant.unique())
    fig, axes = plt.subplots(math.ceil(len(variants)/2), 2, figsize=(10, 3.05*math.ceil(len(variants)/2)), squeeze=False)
    for ax, variant in zip(axes.ravel(), variants):
        data = observed[observed.variant.eq(variant)]
        designs = sorted(set((r.method, int(r.G), int(r.K), r.cohort) for r in data.itertuples() if numeric(r.K)))
        palette = plt.get_cmap("tab10")
        color = {d:palette(i%10) for i,d in enumerate(designs)}
        labeled = set()
        for run, x in data.groupby("run"):
            x=x.sort_values("step")
            # Separate consecutive regimes; connect at the last observed point.
            cuts=np.r_[0,np.flatnonzero((x[["G","K","method"]].shift()!=x[["G","K","method"]]).any(axis=1).to_numpy())[1:],len(x)]
            for start,end in zip(cuts[:-1],cuts[1:]):
                part=x.iloc[max(0,start-1):end]
                first=x.iloc[start]
                d=(first.method,int(first.G),int(first.K),first.cohort)
                label=f"{d[0]}, G={d[1]}, K={d[2]}"+(" (archived)" if d[3]=="archived" else "")
                ax.step(part.cumulative_rollouts,part.best_raw_score,where="post",color=color[d],
                        alpha=.45 if d[3]=="archived" else .8,linestyle=":" if d[3]=="archived" else "-",
                        linewidth=1.35,label=label if d not in labeled else None)
                labeled.add(d)
        direction="higher is better" if data.maximize.iloc[0] else "lower is better"
        ax.set_title(f"{variant.replace('_',' ')} — {direction}")
        ax.set_xlabel("Cumulative evaluated rollouts (completed steps)")
        ax.set_ylabel("Best observed valid score")
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        ax.legend(loc="best")
    for ax in axes.ravel()[len(variants):]: ax.set_visible(False)
    fig.suptitle("Empirical run trajectories — equal steps are not equal evaluation budgets",fontsize=11,y=1.005)
    fig.tight_layout()
    save_fig(fig,out,"fig_matched_budget_by_K")
    core=boot[boot.cohort.eq("primary") & boot.variant.isin(["ac1","ac2","erdos"])]
    fig,axes=plt.subplots(3,3,figsize=(10.2,8.4))
    metrics=[("mean_variance","Conditional advantage variance"),("spike_rate","Stale positive spikes: P(A > 1)"),("mse","MSE against full-group reference")]
    for i,variant in enumerate(["ac1","ac2","erdos"]):
        for j,(metric,title) in enumerate(metrics):
            ax=axes[i,j]
            for method in ["RS-GRPO","PRPO"]:
                for stratum in (["stale"] if j==1 else ["stale","breakthrough"]):
                    x=core[core.variant.eq(variant)&core.objective.eq(method)&core.stratum.eq(stratum)]
                    # Average regimes within each run first, then equally across runs.
                    per_run=x.groupby(["run","K_sub"])[metric].mean().reset_index()
                    y=per_run.groupby("K_sub")[metric].mean()
                    ax.plot(y.index,y.values,color=COLORS[method],linestyle="-" if stratum=="stale" else "--",marker="o" if stratum=="stale" else "s",markersize=3,linewidth=1.5)
            ax.set_title(f"{variant.upper()}: {title}")
            ax.set_xticks(K_SUB)
            ax.set_xlabel("Subsampled children per parent K")
            if j!=1: ax.set_yscale("symlog",linthresh=1e-5)
            else: ax.set_ylim(bottom=0)
    handles=[Line2D([0],[0],color=COLORS[m],ls=ls,label=f"{m}, {s}") for m in COLORS for ls,s in [("-","stale"),("--","breakthrough")]]
    fig.legend(handles=handles,loc="lower center",ncol=4,bbox_to_anchor=(.5,-.015))
    fig.suptitle("Controlled offline subsampling — 50 draws; fixed historical frontier, re-estimated batch scale",fontsize=10)
    fig.tight_layout(rect=(0,.025,1,.965))
    save_fig(fig,out,"fig_subsampling_variance")
    scale=pd.read_csv(out/"offline_scale_stability.csv")
    scale=scale[scale.cohort.eq("primary")]
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for variant,x in scale.groupby("variant"):
        pooled=x.groupby("batch_rollouts").cv_scale.agg(["median",lambda v:v.quantile(.9)])
        axes[0].plot(pooled.index,pooled["median"],marker="o",ms=3,label=variant)
        axes[1].plot(pooled.index,pooled.iloc[:,1],marker="o",ms=3,label=variant)
    for ax,title in zip(axes,["Median step-level scale CV","90th percentile step-level scale CV"]):
        ax.set_title(title);ax.set_xlabel("Subsampled batch size G × K");ax.set_ylabel("std(s) / mean(s)");ax.set_ylim(bottom=0)
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    save_fig(fig,out,"fig_scale_stability")


def md_table(frame, columns=None, floatfmt=".5g"):
    if columns is not None: frame=frame[columns]
    def fmt(v):
        if pd.isna(v): return "—"
        if isinstance(v,(float,np.floating)): return format(v,floatfmt)
        return str(v).replace("|","/")
    return "| "+" | ".join(frame.columns)+" |\n|"+"|".join(["---"]*len(frame.columns))+"|\n"+"\n".join("| "+" | ".join(fmt(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None))


def report(snapshot, df, grouped, boot, budgets, out, args):
    inv=pd.read_csv(out/"run_inventory.csv")
    applied=df[df.objective.eq("applied") & df.duplicate_of.isna()]
    primary=applied[applied.cohort.eq("primary")]
    core=boot[boot.cohort.eq("primary")]
    audit=pd.read_csv(out/"reference_reconstruction.csv")
    scales=pd.read_csv(out/"offline_scale_stability.csv")
    groups=pd.read_csv(out/"group_diagnostics.csv")
    texts=["# Group size, evaluation budget, and credit quality\n",
           f"Snapshot: {snapshot['captured_utc']}. {len(inv)} run directories; {sum(inv.completed_steps>0)} with completed steps; {len(snapshot['steps'])} completed steps. Only {int(inv.final_marker.sum())} have an explicit final marker. A `-done` directory name is not a completion certificate. Completed prefixes are retained and labeled, not presented as fully finished trials.\n",
           "## Scientific interpretation\n",
           "**Empirical trajectories and offline subsampling are separate experiments.** RS-GRPO denotes saved `entropic` runs; PRPO denotes saved `hinge` runs. Other methods retain their own names. Circle packing with 26 and 32 circles is never pooled for discovery comparisons. Archives and copied branches are listed separately. This is a descriptive audit of available runs, not a randomized causal study of K or G.\n",
           "The empirical x-axis is the actual number of evaluated rollout records in completed steps, checked against observed G × K and planned counts. It excludes seed evaluation, discarded/restarted work, and in-flight steps: this measures committed discovery budget, not total compute spent. Each run's changing G/K schedule is preserved.\n",
           "The full group is an empirical finite-sample reference, not ground truth or a proven low-noise estimator. The offline experiment holds the historical pre-step frontier b_t fixed and recomputes the percentile scale s_t from each subsampled G × K batch. Recomputing b_t from current samples would leak current outcomes and change the algorithm.\n",
           "## 1. Inventory and empirical discovery\n",
           md_table(grouped.drop(columns="runs")),"\n",
           "Full paths, exact regime step indices, config values, completion status and shared-trajectory flags are in `run_inventory.csv` and `run_regimes.csv`. Config values are not assumed to describe every historical step.\n"]
    available=grouped[grouped.cohort.eq("primary")].groupby(["variant","G","K","rollouts_per_step"]).method.agg(lambda x:", ".join(sorted(set(x)))).reset_index()
    texts += ["### Same-design method availability (not proof of randomized pairing)\n",md_table(available),"\n",
              "At K=20, AC1 and Erdős have both RS-GRPO and PRPO observations; the primary K=50 runs are PRPO-only. Circle-packing methods coexist at G=4,K=12 within each circle-count task. AC2 has one PRPO trajectory with a K change. There is no primary fixed-budget experiment trading larger G for smaller K. Matching a trial-name suffix or config seed does not establish an independent matched random-seed experiment.\n"]
    if len(budgets):
        main=budgets[budgets.cohort.eq("primary")]
        selected=main[main.cumulative_rollouts.eq(main.groupby("variant").cumulative_rollouts.transform("max"))]
        table=selected.groupby(["variant","method","G","K","cumulative_rollouts"]).agg(runs=("run","nunique"),mean_best=("best_raw_score","mean"),min_best=("best_raw_score","min"),max_best=("best_raw_score","max"),mean_updates=("cumulative_updates","mean"),mean_unique_parents=("unique_parents","mean"),mean_roots=("unique_roots","mean")).reset_index()
        texts += ["### Exact matched cumulative rollout budgets\n",
                  "This table uses the largest completed-step endpoint shared by every included primary run for that task. No interpolation, partial-batch scoring, or extrapolation is used. Smaller shared endpoints are also saved. Runs with changing K carry their entire preceding schedule; the displayed K is only the current endpoint's K.\n",md_table(table),"\n"]
    stepmatch=pd.read_csv(out/"matched_step.csv")
    if len(stepmatch):
        main=stepmatch[stepmatch.cohort.eq("primary")]
        selected=main[main.step.eq(main.groupby("variant").step.transform("max"))]
        t=selected.groupby(["variant","method","G","K","step"]).agg(runs=("run","nunique"),mean_budget=("cumulative_rollouts","mean"),mean_best=("best_raw_score","mean")).reset_index()
        texts += ["### Matched step index — different budgets\n",md_table(t),"\n",
                  "These are a different comparison from the budget-matched table. A better score at the same step can simply reflect more evaluated children. Per-run transition counts, improvement-event rates per 100 evaluations/per update step, and score gains in raw problem units are in `improvement_rates.csv`. The first observed step has no known pre-step score baseline and is excluded from improvement-rate denominators. Tiny improvements are additionally flagged using an absolute 1e-12 diagnostic tolerance, not a validated domain significance threshold.\n"]
    texts += ["## 2. Empirical advantage and credit diagnostics\n",
              "Group degeneracy is the union of ≤1 valid child, exactly constant rewards among ≥2 valid children, or every rollout's reward below b_t (including invalid outcomes). Separate columns retain each criterion, all-valid-stale, no-breakthrough including ties, and a 1e-12 constant-reward sensitivity. Overlapping criteria are not added as disjoint rates.\n",
              "`step_diagnostics.csv` contains saved sibling and saved applied advantages separately: mean, token-weighted mean, standard deviation, token-weighted standard deviation, |A| p95/p99, maximum positive stale advantage, and positive-mass diagnostics. For RS-GRPO the applied advantage is the sibling advantage; no hypothetical hinge is mixed into the empirical table. Hybrid sibling components are not assumed to be Adaptive RS-GRPO.\n",
              "For token-weighted positive mass, w_i = response_tokens_i × max(A_i,0). N_eff=(Σw_i)^2/Σw_i², with zero when there is no positive mass. Also saved is unweighted positive ESS. The top-5% numerator uses ceil(0.05N) rollouts. These are **gradient coefficient proxies**, not measured gradient norms, variance, or directions: token score gradients, importance ratios, KL correction and optimizer state are unavailable. Positive mean LOO advantage is called positive centering, not proof of bias against an unknown statistical target.\n"]
    dg=primary.groupby(["variant","method","G","K"]).agg(steps=("step","size"),valid_rate=("valid_rate","mean"),degeneracy=("degeneracy_rate","mean"),token_mean_A=("token_mean_advantage","mean"),std_A=("std_advantage","mean"),p99_abs_A=("p99_abs_advantage","mean"),positive_ESS_fraction=("positive_token_ess_fraction","mean"),top5_mass=("top5_positive_token_mass","mean"),stale_positive_mass=("stale_positive_token_mass","mean")).reset_index()
    texts += ["Descriptive means over completed steps (unequal run lengths; not causal estimates):\n",md_table(dg),"\n",
              "Parent exploration is measured using durable selected-parent IDs, distinct ancestor IDs, root IDs and lineage depth. These do not prove behavioral diversity. At a matched rollout budget, smaller K with unchanged G mechanically permits more updates and more parent selections; the matched-budget table reports both rather than attributing the outcome to credit quality alone. Absolute UUID counts across tasks/runs are not compared as shared identities.\n",
              "## 3. Controlled offline subsampling\n",
              f"For each eligible rectangular completed step with K_full≥12 and a known frontier, {args.draws} independent draws per group are taken **without replacement within each draw** at K_sub∈{list(K_SUB)}, restricted to K_sub≤K_full. This is repeated subsampling, not the classical with-replacement bootstrap. K_full≥20 supplies the main AC1/AC2/Erdős experiment; circle packing at K_full=12 is supplemental, including its full-size identity control. Both objectives use exactly the same selected children. Invalid children remain in the sibling baseline; only valid rewards define the hinge percentile scale. RNG seed: {args.seed}.\n",
              "Each rollout's variance is computed conditionally on inclusion across draws (unbiased sample variance, ddof=1), requiring ≥2 inclusions. MSE, sign flips and stale A>1 events use every inclusion. At K_sub=4,K_full=50, expected inclusion count is only four; missing/low-count coverage is reported rather than treating absence as zero advantage. No rollout is imputed into an unselected draw. Results save per-rollout inclusion counts.\n",
              "Stale A>1 is a credit-risk diagnostic, not automatically an estimation error: a stale rollout can already have A_ref>1. We separately report new spikes where A_ref≤1 and A_sub>1, sign disagreements with each method's own reference, and cross-parent pairwise rank inversions relative to that reference (pairs tied within 1e-12 excluded). Conditional variance is averaged equally over eligible reference rollouts; MSE/spike/sign rates use inclusion observations.\n"]
    core=core[core.variant.isin(["ac1","ac2","erdos"])]
    # Equal run weighting; merge mixed-K regimes inside a run before averaging runs.
    metrics=["mean_variance","mse","spike_rate","new_spike_rate","sign_flip_rate"]
    run_means=core.groupby(["run","variant","K_sub","objective","stratum"])[metrics].mean().reset_index()
    agg=run_means.groupby(["variant","K_sub","objective","stratum"])[metrics].mean().reset_index()
    agg.to_csv(out/"offline_equal_run_summary.csv",index=False)
    for stratum in ["stale","breakthrough"]:
        table=agg[agg.stratum.eq(stratum)&agg.K_sub.isin([4,16])].drop(columns="stratum")
        texts += [f"### {stratum.capitalize()} rollouts: equal-run means at K_sub=4 and 16\n",md_table(table),"\n"]
    coverage=core.groupby(["K_sub","objective"]).agg(reference_rollouts=("reference_rollouts","sum"),eligible=("variance_eligible_rollouts","sum"),observed=("observed_rollouts","sum")).reset_index()
    coverage["variance_coverage"]=coverage.eligible/coverage.reference_rollouts
    texts += ["### Inclusion coverage\n",md_table(coverage),"\n"]
    sc=scales[scales.cohort.eq("primary")].groupby(["variant","G","K_sub","batch_rollouts"]).agg(steps=("step","size"),median_CV=("cv_scale","median"),p90_CV=("cv_scale",lambda x:x.quantile(.9)),maximum_CV=("cv_scale","max"),zero_fraction=("zero_scale_fraction","mean"),tiny_fraction=("tiny_scale_fraction","mean")).reset_index()
    sc.to_csv(out/"scale_stability_summary.csv",index=False)
    texts += ["### Batch-pooled scale stability\n",md_table(sc[sc.K_sub.isin([4,16])]),"\n",
              "CV is undefined when every scale is zero; such batches have a separate zero fraction. The scale estimator has no positive floor. Near-tied rewards can make s_t tiny, and subsampling can switch between percentile-spread and range fallbacks. Pooling across G parents does not by itself establish stability. `offline_scale_stability.csv` retains each step's mean, standard deviation, CV, quantiles and zero/tiny fractions; `fig_scale_stability` plots CV against G×K_sub.\n",
              "## 4. Verdict and limits for the paper\n"]
    pivot=agg[agg.K_sub.eq(4)].pivot(index=["variant","stratum"],columns="objective",values=["mean_variance","mse","spike_rate"])
    for (variant,stratum), row in pivot.iterrows():
        rs=row[("mean_variance","RS-GRPO")]; pr=row[("mean_variance","PRPO")]
        rms=row[("mse","RS-GRPO")]; pms=row[("mse","PRPO")]
        texts.append(f"- {variant}, {stratum}, K_sub=4: PRPO/RS-GRPO variance ratio **{pr/rs:.4g}**, MSE ratio **{pms/rms:.4g}**.\n" if rs>0 and rms>0 else f"- {variant}, {stratum}: reference variance/MSE denominator is zero or missing.\n")
    texts += ["\nA reduction of stale coefficient variance can partly be mechanical shrinkage: PRPO multiplies 1+A by a factor below one. It is not automatically a more accurate unbiased estimate of a common target. Each method's MSE here uses its own full-group target, and normalized variance is additionally saved. Breakthroughs may have amplified variance, so an unconditional claim that PRPO reduces advantage variance is not justified by stale-only results. Full-group reconstruction agreement is numerical consistency, not evidence that the training algorithm is optimal.\n",
              "**Larger G, smaller K is not established as a discovery advantage of PRPO by these runs.** Available primary cross-K comparisons change evaluation budget per step and update frequency; they do not hold G×K fixed while varying G and K. Offline K subsampling holds G fixed, changes batch size, and keeps policy trajectories frozen: it cannot simulate additional parents, policy updates or subsequent discovery. A paper may describe measured stale-credit suppression/variance results with these qualifications; a performance claim about reallocating a fixed budget toward more parents needs a prospective matched-budget G/K experiment.\n",
              "Missing controls include hardware, sandbox limits/memory failures, changing prompts/configs, archive eligibility, parent-selection settings, stopping times and shared seeds. Three strict stalled steps in some runs do not establish safety for 5–10 stalled steps. No policy-entropy measurements or per-token gradient vectors are available. The term 'false positive' above is operational relative to a reward frontier, not an externally labeled correctness judgment.\n",
              f"Reconstruction audit: {len(audit)} steps checked; {int(audit.reference_ok.sum())} pass; maximum sibling discrepancy {audit.sibling_max_abs_error.max():.4g}, maximum applied discrepancy {audit.applied_max_abs_error.max():.4g}. Failed reconstruction steps are excluded from offline experiments rather than silently assigned current-code semantics.\n",
              f"Shared-trajectory overlap records: {len(snapshot['overlaps'])}. Input issues: {len(snapshot['issues'])}; see `input_audit.json`.\n",
              "## Reproduction and artifacts\n",
              "```sh\npython3.11 icml_group_size_analysis/analyze_group_size.py --reuse-snapshot\n```\n",
              "Requires numpy, pandas, matplotlib. The frozen `input_snapshot.json.gz` contains compact rollout fields, actual per-step configs, parents and summaries; no model or server is needed. Omit `--reuse-snapshot` to capture current files as a new snapshot (this replaces analysis outputs). `--skip-offline` regenerates tables/report/plots from existing offline summaries.\n",
              "Required figures are `fig_matched_budget_by_K.{pdf,png}` and `fig_subsampling_variance.{pdf,png}`. Additional scale plots and all CSVs are in this directory. Figures show individual empirical run trajectories and equal-run offline means, not confidence intervals over supposedly independent rollout samples. `offline_per_rollout.csv.gz` retains every conditional variance/MSE numerator and inclusion count; draw-level scales and aggregate rank errors are separate files.\n"]
    (out/"group_size_report.md").write_text("\n".join(texts))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path(__file__).resolve().parent.parent/"runs")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--seed",type=int,default=20261205)
    parser.add_argument("--draws",type=int,default=50)
    parser.add_argument("--reuse-snapshot",action="store_true")
    parser.add_argument("--skip-offline",action="store_true")
    args=parser.parse_args()
    if args.draws<2: parser.error("--draws must be at least two")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.reuse_snapshot:
        with gzip.open(out/"input_snapshot.json.gz","rt") as handle: snapshot=json.load(handle)
    else:
        snapshot=collect(args.runs.resolve(),out)
    (out/"input_audit.json").write_text(json.dumps({k:snapshot[k] for k in ["captured_utc","manifest","issues","overlaps"]},indent=2))
    df,grouped=empirical(snapshot,out)
    budgets,_=matched_comparisons(df,out)
    if args.skip_offline: boot=pd.read_csv(out/"offline_summary.csv")
    else: boot=offline(snapshot,out,args.seed,args.draws)
    figures(df,boot,out)
    report(snapshot,df,grouped,boot,budgets,out,args)
    (out/"environment.json").write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),seed=args.seed,draws=args.draws,script_sha256=sha(Path(__file__).read_bytes()),snapshot_sha256=sha((out/"input_snapshot.json.gz").read_bytes())),indent=2))
    print(f"Completed. Report: {out/'group_size_report.md'}",flush=True)


if __name__=="__main__":
    main()
