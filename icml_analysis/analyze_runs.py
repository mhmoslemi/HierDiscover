#!/usr/bin/env python3
"""Read saved runs only; reproduce tables, counterfactual signals and figures.

Usage: python3.11 icml_analysis/analyze_runs.py
Dependencies: requirements.txt. No torch, model loading, candidate execution or SSH.
"""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODES = {'entropic': 'RS-GRPO', 'hinge': 'PRPO'}
PALETTES = {'entropic': '#0072B2', 'hinge': '#D55E00'}
WARNINGS = []
SCHEMA = defaultdict(set)


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def safe_ratio(n, d):
    return float(n / d) if d else None


def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


def metadata_prefix(path):
    # Construction arrays and sandbox stdout can be enormous. All consumed
    # scalar fields precede these payloads in the observed schemas.
    with path.open() as f:
        chunk = f.read(32768)
    decoder = json.JSONDecoder()
    pos = chunk.index('{') + 1
    result = {}
    while True:
        pos += len(chunk[pos:]) - len(chunk[pos:].lstrip(' \r\n\t,'))
        if pos >= len(chunk) or chunk[pos] == '}':
            return result
        try:
            key, end = decoder.raw_decode(chunk, pos)
            if key in {'sandbox_stdout', 'construction', 'parent_construction'}:
                return result
            pos = chunk.index(':', end) + 1
            pos += len(chunk[pos:]) - len(chunk[pos:].lstrip())
            value, pos = decoder.raw_decode(chunk, pos)
            result[key] = value
        except (ValueError, json.JSONDecodeError):
            full = read_json(path)
            return {k: v for k, v in full.items() if k not in {'sandbox_stdout', 'construction', 'parent_construction'}}


def extract_code(text):
    # Same final-scope / last-Python-fence rule as evaluation/reward.py.
    markers = ['<|channel|>final<|message|>', '</think>', '</analysis>', '</reasoning>']
    ends = [text.lower().rfind(m) + len(m) for m in markers if m in text.lower()]
    if ends:
        text = text[max(ends):]
    elif re.search(r'<think\b', text, re.I):
        return None
    openers = list(re.finditer(r'```python\s*\n?', text, re.I))
    if openers:
        start = openers[-1].end()
        stop = text.find('```', start)
        return text[start:stop if stop >= 0 else len(text)].strip() or None
    matches = re.findall(r'```\s*\n?(.*?)```', text, re.S)
    if matches:
        return matches[-1].strip() or None
    text = text.strip()
    return text if text.startswith(('import ', 'from ', 'def ', 'class ', '#')) else None


def normalized_code(code):
    try:
        return ast.dump(ast.parse(code), annotate_fields=True, include_attributes=False), True
    except (SyntaxError, ValueError, RecursionError):
        return ' '.join(code.split()), False


def failure_category(meta):
    if meta['valid']:
        return 'valid'
    kind = meta.get('failure_kind')
    msg = str(meta.get('msg', ''))
    if re.search(r'bad_alloc|unable to allocate|cannot allocate memory|MemoryError|out of memory', msg, re.I):
        return 'memory'
    if kind == 'timeout':
        return 'timeout'
    if kind == 'code':
        if 'Process exited with code' in msg:
            return 'process_exit_unknown'
        return 'code'
    return 'constraint' if kind == 'constraint' else 'other'


def runtime_scale(rewards, frontier):
    if not len(rewards):
        return 0.0
    med, q75, q95 = np.quantile(rewards, [.5, .75, .95])
    if q95 > q75:
        return float(q95 - q75)
    if q95 > med:
        return float(q95 - med)
    return float(max(rewards.max(), frontier) - min(rewards.min(), frontier))


def adjusted_advantages(r, valid, sibling, b, scale):
    lever = np.full(len(r), -1.0)
    lever[valid] = np.tanh((r[valid] - b) / scale) if scale > 0 else 0.0
    return (1 + sibling) * np.exp(.7 * lever) - 1, lever


def benchmark(cfg):
    problem = cfg.get('problem', 'unknown')
    return 'C' + str(cfg.get('num_circles', '?')) if problem == 'circle_packing' else problem.upper()


def classify(rel, cfg):
    mode = cfg.get('advantage_mode')
    if mode not in MODES:
        return 'other_mode_inventory_only'
    if any(p.startswith('_') for p in rel.parts):
        return 'archival_hinge' if mode == 'hinge' else 'archival_RS-GRPO'
    if rel.parent.name == 'entropic-hinge-ablation':
        return 'benchmark_candidate'
    if benchmark(cfg) == 'C26':
        return 'C26_unpaired_cohort'
    return 'hinge_only_scale' if mode == 'hinge' else 'unpaired_RS-GRPO'


def summarize_step(run, step, rows, summary, b, rinit, diversity_pairs):
    r = np.array([x['reward'] for x in rows], dtype=float)
    a = np.array([x['advantage'] for x in rows], dtype=float)
    a0 = np.array([x.get('ttt_advantage', x['advantage']) for x in rows], dtype=float)
    valid = np.array([bool(x['valid']) for x in rows])
    tokens = np.array([x['n_response_tokens'] for x in rows], dtype=float)
    groups = np.array([x['group'] for x in rows])
    positive = np.maximum(a, 0)
    cats = Counter(x['failure_category'] for x in rows)
    d = dict(run=run['run'], benchmark=run['benchmark'], mode=run['mode'], cohort=run['cohort'], step=step,
             n=len(rows), valid=int(valid.sum()), groups=len(set(groups)), frontier=b,
             best_raw=summary.get('best_seen_raw_score'), step_best_raw=summary.get('step_best_raw_score'),
             mean_advantage=float(a.mean()), token_mean_advantage=float(np.dot(a, tokens)/tokens.sum()),
             positive_rollouts=int((a > 0).sum()), negative_rollouts=int((a < 0).sum()),
             positive_mass=float(positive.sum()), positive_token_mass=float(np.dot(positive, tokens)),
             response_tokens=int(tokens.sum()), response_length_mean=float(tokens.mean()),
             positive_length_mean=mean(tokens[a > 0]), negative_length_mean=mean(tokens[a < 0]),
             zero_length_rollouts=int((tokens == 0).sum()),
             policy_drift_proxy=summary.get('reference_kl_mean'), policy_entropy=None,
             training_grad_norm=summary.get('training_grad_norm'))
    d['length_gap_positive_minus_negative'] = (d['positive_length_mean'] - d['negative_length_mean']
                                              if d['positive_length_mean'] is not None and d['negative_length_mean'] is not None else None)
    for category in ['valid', 'timeout', 'code', 'memory', 'process_exit_unknown', 'constraint', 'other']:
        d[category + '_count'] = cats[category]
        d[category + '_rate'] = cats[category] / len(rows)
    d['original_code_failure_count'] = sum(x.get('failure_kind') == 'code' and not x['valid'] for x in rows)
    code_rows = [x for x in rows if x['valid'] and x['code_hash']]
    d['valid_code_coverage'] = safe_ratio(len(code_rows), valid.sum())
    d['unique_valid_exact_code'] = len({x['code_hash'] for x in code_rows})
    d['unique_valid_normalized_code'] = len({x['normalized_code_hash'] for x in code_rows})
    d['unique_valid_normalized_fraction'] = safe_ratio(d['unique_valid_normalized_code'], len(code_rows))
    d['normalized_ast_fraction'] = safe_ratio(sum(x['ast_parsed'] for x in code_rows), len(code_rows))
    distances = []
    for group in sorted(set(groups)):
        siblings = [x for x in rows if x['group'] == group and x['_lexical_tokens']]
        pairs = list(itertools.combinations(range(len(siblings)), 2))
        if len(pairs) > diversity_pairs:
            pairs = random.Random(f'{run["run"]}:{step}:{group}').sample(pairs, diversity_pairs)
        for i, j in pairs:
            left, right = siblings[i]['_lexical_tokens'], siblings[j]['_lexical_tokens']
            distances.append(1 - len(left & right) / len(left | right))
    d['sibling_jaccard_distance'] = mean(distances)
    d['jaccard_pairs'] = len(distances)
    if valid.any():
        top = valid & (r >= np.quantile(r[valid], .9))
        d['top_decile_group_breadth'] = len(set(groups[top]))
        d['top_decile_parent_id_breadth'] = len({rows[i].get('parent_id') for i in np.where(top)[0]})
    if b is None:
        return d, []
    stale, breakthrough, tied = valid & (r < b), valid & (r > b), valid & (r == b)
    d.update(breakthrough_count=int(breakthrough.sum()), stale_count=int(stale.sum()), tied_count=int(tied.sum()),
             breakthrough_group_breadth=len(set(groups[breakthrough])),
             breakthrough_parent_id_breadth=len({rows[i].get('parent_id') for i in np.where(breakthrough)[0]}),
             zero_breakthrough=not breakthrough.any(),
             effective_plateau=not valid.any() or float(r[valid].max() - b) < 1e-9,
             max_reward_gap=float(r[valid].max()-b) if valid.any() else None,
             stale_positive_fraction=safe_ratio(int((stale & (a > 0)).sum()), stale.sum()),
             negative_group_count=sum(float(a[groups == g].sum()) < 0 for g in set(groups)))
    for label, mask in [('stale', stale), ('breakthrough', breakthrough), ('tied', tied), ('invalid', ~valid)]:
        d[label + '_positive_share'] = safe_ratio(positive[mask].sum(), positive.sum())
        d[label + '_positive_token_share'] = safe_ratio(np.dot(positive[mask], tokens[mask]), np.dot(positive, tokens))
    inversion_rows = []
    for group in sorted(set(groups)):
        own = np.where(valid & (groups == group))[0]
        if not len(own):
            continue
        # Among reward-tied top children, choose largest advantage, then index.
        leader = max(own, key=lambda i: (r[i], a[i], -i))
        if r[leader] >= b:
            continue
        other = valid & (groups != group)
        comparison = other & (r > r[leader])
        inversion_rows.append(dict(run=run['run'], benchmark=run['benchmark'], mode=run['mode'], step=step,
                                   group=int(group), leader_reward=float(r[leader]), leader_advantage=float(a[leader]),
                                   higher_reward_comparator=bool(comparison.any()),
                                   inversion_higher=bool((comparison & (a < a[leader])).any()),
                                   breakthrough_comparator=bool((other & breakthrough).any()),
                                   inversion_breakthrough=bool((other & breakthrough & (a < a[leader])).any())))
    for suffix in ['higher', 'breakthrough']:
        eligible = [x for x in inversion_rows if x['higher_reward_comparator' if suffix == 'higher' else 'breakthrough_comparator']]
        d['inversion_' + suffix + '_eligible_groups'] = len(eligible)
        d['inversion_' + suffix + '_groups'] = sum(x['inversion_' + suffix] for x in eligible)
        d['inversion_' + suffix + '_group_rate'] = safe_ratio(d['inversion_' + suffix + '_groups'], len(eligible))
        d['inversion_' + suffix + '_step'] = bool(d['inversion_' + suffix + '_groups']) if eligible else None
    if run['mode'] == 'hinge':
        scale = runtime_scale(r[valid], b)
        reconstructed, lever = adjusted_advantages(r, valid, a0, b, scale)
        d['hinge_reconstruction_max_error'] = float(np.max(np.abs(reconstructed-a)))
        d['scale_runtime'] = scale
        d['scale_q95_q75'] = float(np.quantile(r[valid], .95) - np.quantile(r[valid], .75)) if valid.any() else 0.
        d['scale_fallback_used'] = scale != d['scale_q95_q75']
        d['saturation_abs_fraction_valid'] = safe_ratio(int((valid & (abs(lever) > .95)).sum()), valid.sum())
        d['saturation_down_fraction_valid'] = safe_ratio(int((valid & (lever < -.95)).sum()), valid.sum())
        delta = a-a0
        suppression = float(np.dot(np.maximum(-delta, 0), tokens))
        boost = float(np.dot(np.maximum(delta, 0), tokens))
        d['suppression_token_mass'], d['boost_token_mass'] = suppression, boost
        d['suppression_share'] = safe_ratio(suppression, suppression+boost)
        d['boost_share'] = safe_ratio(boost, suppression+boost)
        d['counterfactual_suppression_only_token_mean'] = float(np.dot(a0+np.minimum(delta,0), tokens)/tokens.sum())
        d['counterfactual_boost_only_token_mean'] = float(np.dot(a0+np.maximum(delta,0), tokens)/tokens.sum())
        d['r_init'] = rinit
        for eps in [1e-4, 1e-3]:
            label = 'fixed_' + str(eps)
            q75, q95 = np.quantile(r[valid], [.75, .95]) if valid.any() else (b, b)
            fixed = max(max(q95, b)-q75, eps * (b-rinit))
            if fixed < 0:
                raise ValueError('Negative fixed scale')
            anew, lnew = adjusted_advantages(r, valid, a0, b, fixed)
            jitter = breakthrough & ((r-b) < 1e-12)
            near = stale & (r >= np.quantile(r[stale], .75)) if stale.any() else stale
            far = stale & (r <= np.quantile(r[stale], .25)) if stale.any() else stale
            for key, value in dict(scale=float(fixed), down_saturation_valid=safe_ratio(int((valid & (lnew < -.95)).sum()), valid.sum()),
                                   abs_saturation_valid=safe_ratio(int((valid & (abs(lnew) > .95)).sum()), valid.sum()),
                                   token_mean=float(np.dot(anew,tokens)/tokens.sum()),
                                   unchanged_fraction=float(np.isclose(anew,a,atol=1e-10,rtol=1e-8).mean()),
                                   unchanged_count=int(np.isclose(anew,a,atol=1e-10,rtol=1e-8).sum()),
                                   scale_relative_change=(float(fixed/scale-1) if scale else None),
                                   jitter_max_multiplier=float(np.exp(.7*lnew[jitter]).max()) if jitter.any() else None,
                                   jitter_original_max_multiplier=float(np.exp(.7*lever[jitter]).max()) if jitter.any() else None,
                                   jitter_count=int(jitter.sum()),
                                   breakthrough_mean_multiplier=mean(np.exp(.7*lnew[breakthrough])),
                                   breakthrough_original_mean_multiplier=mean(np.exp(.7*lever[breakthrough])),
                                   near_stale_lever_mean=mean(lnew[near]),far_stale_lever_mean=mean(lnew[far]),
                                   original_near_stale_lever_mean=mean(lever[near]),original_far_stale_lever_mean=mean(lever[far])).items():
                d[label + '_' + key] = value
    return d, inversion_rows


def collect(root, out, diversity_pairs):
    inventory, steps, rollouts, inversions, manifest = [], [], [], [], []
    candidates = {p.parent for p in (root/'runs').rglob('config.json')}
    candidates |= {p.parent.parent for p in (root/'runs').rglob('step*.summary.json') if re.fullmatch(r'step\d+', p.parent.name)}
    for directory in sorted(candidates):
        rel = directory.relative_to(root/'runs')
        if '_restarted_steps' in rel.parts:
            continue
        cp = directory/'config.json'
        cfg = read_json(cp) if cp.exists() else {}
        completed = []
        for path in sorted(directory.glob('step*/step*.summary.json')):
            summary = read_json(path)
            if summary.get('completed'):
                completed.append((path, summary))
        info = dict(run=str(rel), benchmark=benchmark(cfg), mode=cfg.get('advantage_mode'), cohort=classify(rel,cfg),
                    final_marker=(directory/'final.summary.json').exists(), name_says_done=rel.name.endswith(('-done','-deon')),
                    completed_steps=len(completed), last_step=completed[-1][1]['step'] if completed else None,
                    requested_num_steps=cfg.get('num_steps'), seed=cfg.get('seed'), deterministic=cfg.get('deterministic'),
                    sandbox_timeout_s=cfg.get('sandbox_timeout_s'), learning_rate=cfg.get('learning_rate'),
                    model=cfg.get('coder_model_name'), hardware=cfg.get('hardware_profile'))
        if not completed:
            inventory.append(info)
            continue
        print(f'Reading {rel}: {len(completed)} completed steps',flush=True)
        summaries = [s for _,s in completed]
        info['rollouts_per_step'] = sorted({s.get('planned_rollouts',len(s.get('advantage_plot_rollouts',[]))) for s in summaries})
        maximize = summaries[-1].get('result_maximize',cfg.get('problem') not in {'ac1','erdos'})
        info.update(maximize=maximize,best_final=summaries[-1].get('best_seen_raw_score'),
                    step0_best=summaries[0].get('step_best_raw_score') if summaries[0]['step']==0 else None)
        if info['best_final'] is not None and info['step0_best'] is not None:
            info['delta_raw_final_minus_step0'] = info['best_final'] - info['step0_best']
            info['improvement_direction_adjusted'] = info['delta_raw_final_minus_step0'] * (1 if maximize else -1)
        info['recorded_steps_contiguous_from_zero'] = [s['step'] for s in summaries] == list(range(summaries[-1]['step']+1))
        hasher=hashlib.sha256(cp.read_bytes() if cp.exists() else b'')
        prior=None; rinit=None
        for path, summary in completed:
            hasher.update(path.read_bytes())
            SCHEMA['summary_'+str(info['mode'])].update(summary)
            if info['mode'] not in MODES:
                continue
            light=summary.get('advantage_plot_rollouts')
            if light is None:
                light=[metadata_prefix(p) for p in sorted(path.parent.glob('*.meta.json'))]
            if len(light)!=summary.get('planned_rollouts',len(light)):
                raise ValueError(f'Rollout count mismatch: {path}')
            if not light:
                continue
            # Summary mode reflects the actual update, even if a mutable config differs.
            modes={m.get('advantage_mode',info['mode']) for m in light}
            if modes!={info['mode']}:
                raise ValueError(f'Mode changed within run: {path}: {modes}')
            rows=[]; step=summary['step']
            for small in light:
                stem=path.parent/f'step{step:02}_group{small["group"]:02}_rollout{small["rollout"]:03}'
                meta=metadata_prefix(Path(str(stem)+'.meta.json'))
                SCHEMA['metadata_'+info['mode']].update(meta)
                for key in ['reward','advantage','valid']:
                    if meta.get(key)!=small.get(key):
                        raise ValueError(f'Summary/metadata mismatch {stem}: {key}')
                text_path=Path(str(stem)+'.txt')
                text=text_path.read_text() if text_path.exists() else ''
                if not text: WARNINGS.append(f'Missing/empty response: {text_path.relative_to(root)}')
                code=extract_code(text)
                normalized, parsed=normalized_code(code) if code else ('',False)
                row={k:meta.get(k) for k in ['reward','raw_score','advantage','ttt_advantage','valid','failure_kind','msg','group','rollout','parent_id','parent_is_seed','parent_raw_score','parent_value','n_response_tokens']}
                row.update(run=str(rel),step=step,mode=info['mode'],benchmark=info['benchmark'],
                           code_hash=fingerprint(code) if code else None,normalized_code_hash=fingerprint(normalized) if normalized else None,
                           ast_parsed=parsed,text_hash=fingerprint(text),failure_category=failure_category(meta))
                row['_lexical_tokens']=set(re.findall(r'[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s\w]',code)) if code else set()
                if row['n_response_tokens'] is None: raise ValueError(f'Missing response length: {stem}')
                hasher.update(json.dumps({k:v for k,v in row.items() if not k.startswith('_')},sort_keys=True).encode())
                rows.append(row)
            valid_rewards=[x['reward'] for x in rows if x['valid']]
            b=summary.get('hinge_frontier_before') if info['mode']=='hinge' else prior
            if info['mode']=='hinge' and 'hinge_frontier_before' not in summary:
                b=prior; WARNINGS.append(f'Reconstructed missing hinge frontier: {path.relative_to(root)}')
            if step==0:
                rinit=max(valid_rewards) if valid_rewards else None
                raw=[x['raw_score'] for x in rows if x['valid'] and x['raw_score'] is not None]
                for q in [0,.25,.5,.75,1]: info['step0_raw_q'+str(q)]=float(np.quantile(raw,q)) if raw else None
                info['step0_valid_rate']=len(raw)/len(rows)
                info['step0_reward_best']=rinit
                parents_path=path.parent/'step00.parents.json'
                parents=read_json(parents_path).get('parents',[]) if parents_path.exists() else []
                seeds=[p.get('parent_raw_score') for p in parents if p.get('parent_raw_score') is not None]
                info['seed_parent_raw_min']=min(seeds) if seeds else None
                info['seed_parent_raw_max']=max(seeds) if seeds else None
                info['seed_parent_score_fingerprint']=fingerprint(json.dumps(sorted(seeds)))
                info['step0_seed_parent_fraction']=safe_ratio(sum(bool(p.get('parent_is_seed')) for p in parents),len(parents))
                info['step0_response_fingerprint']=fingerprint(''.join(x['text_hash'] for x in rows))
                info['step0_hinge_equals_sibling']=max(abs(x['advantage']-x['ttt_advantage']) for x in rows) if info['mode']=='hinge' else None
            if rinit is None and valid_rewards: rinit=max(valid_rewards)
            if b is not None and rinit is None:
                WARNINGS.append(f'No r_init; excluded scale counterfactual: {path}'); b=None
            d,inv=summarize_step(info,step,rows,summary,b,rinit,diversity_pairs)
            steps.append(d); inversions.extend(inv)
            for row in rows:
                row.pop('_lexical_tokens');row.pop('msg',None)
                row['frontier']=b
                rollouts.append(row)
            if valid_rewards: prior=max(prior if prior is not None else -math.inf,max(valid_rewards))
        info['analysis_input_digest']=hasher.hexdigest()
        inventory.append(info)
        manifest.append(dict(run=str(rel),digest=hasher.hexdigest(),completed_steps=info['completed_steps'],last_step=info['last_step']))
    return inventory,steps,rollouts,inversions,manifest


def make_pairs(inventory, steps):
    pairs=[]; chosen=set()
    for bench in ['AC1','ERDOS']:
        candidates=[r for r in inventory if r['benchmark']==bench and r['cohort']=='benchmark_candidate']
        for trial in ['1','2','3']:
            group={mode:[r for r in candidates if r['mode']==mode and r['run'].endswith('triout'+trial)] for mode in MODES}
            if any(len(group[m])!=1 for m in MODES):continue
            left,right=group['entropic'][0],group['hinge'][0]
            horizon=min(left['last_step'],right['last_step'])
            row=dict(benchmark=bench,pair=trial,horizon=horizon,RS_GRPO=left['run'],PRPO=right['run'],pair_basis='matching trial label, not randomized/common-random-number pairing')
            for mode,inv in [('entropic',left),('hinge',right)]:
                end=next(d for d in steps if d['run']==inv['run'] and d['step']==horizon)
                row[mode+'_step0']=inv['step0_best'];row[mode+'_final']=end['best_raw']
                row[mode+'_delta_raw']=end['best_raw']-inv['step0_best']
                row[mode+'_improvement']=row[mode+'_delta_raw']*(1 if inv['maximize'] else -1)
                chosen.add(inv['run'])
            sign=1 if right['maximize'] else -1
            row['PRPO_minus_RS_initial_quality']=sign*(row['hinge_step0']-row['entropic_step0'])
            row['PRPO_minus_RS_final_quality']=sign*(row['hinge_final']-row['entropic_final'])
            row['PRPO_minus_RS_improvement']=row['hinge_improvement']-row['entropic_improvement']
            pairs.append(row)
    return pairs,chosen


def main_data(steps,pairs):
    limits={r:pair['horizon'] for pair in pairs for r in [pair['RS_GRPO'],pair['PRPO']]}
    c26=[d for d in steps if d['cohort']=='C26_unpaired_cohort']
    c26_horizon=min(max(x['step'] for x in c26 if x['run']==r) for r in {x['run'] for x in c26}) if c26 else -1
    return [d for d in steps if (d['run'] in limits and d['step']<=limits[d['run']]) or (d['cohort']=='C26_unpaired_cohort' and d['step']<=c26_horizon)], c26_horizon


def streaks(steps):
    result=[]
    for run in sorted({d['run'] for d in steps if d['mode']=='hinge'}):
        ds=sorted((d for d in steps if d['run']==run),key=lambda d:d['step'])
        for kind in ['zero_breakthrough','effective_plateau']:
            current=[]
            for d in ds+[{'step':-1}]:
                if current and (not d.get(kind) or d['step']!=current[-1]['step']+1):
                    result.append(dict(run=run,benchmark=current[0]['benchmark'],kind=kind,start=current[0]['step'],end=current[-1]['step'],length=len(current),valid_rate_start=current[0]['valid_rate'],valid_rate_end=current[-1]['valid_rate'],timeout_rate_start=current[0]['timeout_rate'],timeout_rate_end=current[-1]['timeout_rate'],code_rate_start=current[0]['code_rate'],code_rate_end=current[-1]['code_rate']))
                    current=[]
                if d.get(kind):current.append(d)
    return result


def tables(mainsteps,steps,pairs):
    mechanics=[]
    for bench in ['AC1','ERDOS','C26']:
        for mode in MODES:
            ds=[d for d in mainsteps if d['benchmark']==bench and d['mode']==mode and d.get('frontier') is not None]
            row=dict(benchmark=bench,mode=mode,runs=len({d['run'] for d in ds}),steps=len(ds))
            # Equal-run means: no long-run or large-batch dominance in benchmark tables.
            for key in ['stale_positive_share','stale_positive_token_share','breakthrough_positive_token_share','inversion_higher_group_rate','inversion_breakthrough_group_rate','inversion_higher_step','inversion_breakthrough_step','token_mean_advantage','sibling_jaccard_distance']:
                row[key]=mean([mean([d.get(key) for d in ds if d['run']==r]) for r in {d['run'] for d in ds}])
            mechanics.append(row)
    trends=[]
    for run in sorted({d['run'] for d in mainsteps}):
        ds=sorted([d for d in mainsteps if d['run']==run],key=lambda d:d['step'])
        n=max(1,len(ds)//3)
        row=dict(run=run,benchmark=ds[0]['benchmark'],mode=ds[0]['mode'],window_steps=n)
        for key in ['timeout_rate','valid_rate','code_rate','memory_rate','sibling_jaccard_distance']:
            row[key+'_early']=mean([d.get(key) for d in ds[:n]])
            row[key+'_late']=mean([d.get(key) for d in ds[-n:]])
            row[key+'_change']=row[key+'_late']-row[key+'_early'] if row[key+'_late'] is not None and row[key+'_early'] is not None else None
        trends.append(row)
    cf=[]
    for bench in sorted({d['benchmark'] for d in steps if d['mode']=='hinge'}):
        for eps in [1e-4,1e-3]:
            prefix='fixed_'+str(eps)+'_'
            for regime in ['advancing','strict_stall','effective_plateau']:
                ds=[d for d in steps if d['mode']=='hinge' and d['benchmark']==bench and prefix+'scale' in d and (d.get('breakthrough_count',0)>0 if regime=='advancing' else d.get('zero_breakthrough') if regime=='strict_stall' else d.get('effective_plateau'))]
                original=np.array([d['scale_runtime'] for d in ds]);fixed=np.array([d[prefix+'scale'] for d in ds])
                cf.append(dict(benchmark=bench,eps_rel=eps,regime=regime,steps=len(ds),rollouts=sum(d['n'] for d in ds),scale_pearson=float(np.corrcoef(original,fixed)[0,1]) if len(ds)>1 and original.std()>0 and fixed.std()>0 else None,unchanged_rollout_fraction=safe_ratio(sum(d[prefix+'unchanged_count'] for d in ds),sum(d['n'] for d in ds)),mean_down_saturation_original=mean([d['saturation_down_fraction_valid'] for d in ds]),mean_down_saturation_fixed=mean([d[prefix+'down_saturation_valid'] for d in ds])))
    return mechanics,trends,cf


def save_figure(fig,name,out):
    fig.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight',metadata={'CreationDate':None})
    fig.savefig(out/'figures'/f'{name}.png',bbox_inches='tight',dpi=220)
    plt.close(fig)


def trajectory(ax,ds,key,mode,label=None,linestyle='-'):
    xs=sorted({d['step'] for d in ds})
    ys=[mean([d.get(key) for d in ds if d['step']==s]) for s in xs]
    ax.plot(xs,[y if y is not None else np.nan for y in ys],color=PALETTES[mode],marker='o',ms=3,lw=1.4,ls=linestyle,label=label or MODES[mode])
    values=[[d[key] for d in ds if d['step']==s and d.get(key) is not None] for s in xs]
    ax.fill_between(xs,[min(v) if v else np.nan for v in values],
                    [max(v) if v else np.nan for v in values],color=PALETTES[mode],alpha=.08,lw=0)


def figures(out,mainsteps,steps,pairs,rollouts):
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'figure.constrained_layout.use':True})
    fig,axes=plt.subplots(3,3,figsize=(10.2,7.4),sharex='col')
    for j,bench in enumerate(['AC1','ERDOS','C26']):
        for mode in MODES:
            ds=[d for d in mainsteps if d['benchmark']==bench and d['mode']==mode and d.get('frontier') is not None]
            trajectory(axes[0,j],ds,'stale_positive_token_share',mode,MODES[mode]+' stale')
            trajectory(axes[0,j],ds,'breakthrough_positive_token_share',mode,MODES[mode]+' advancing','--')
            trajectory(axes[1,j],ds,'inversion_higher_group_rate',mode)
            trajectory(axes[2,j],ds,'token_mean_advantage',mode)
        axes[0,j].set_title(bench+(' (unpaired cohort)' if bench=='C26' else ' (trial-label pairs)'))
        axes[0,j].set_ylim(-.03,1.03);axes[1,j].set_ylim(-.03,1.03);axes[2,j].axhline(0,color='gray',lw=.7)
        axes[2,j].set_xlabel('Completed step');axes[0,j].legend()
    for ax,label in zip(axes[:,0],['Positive credit share\n(token weighted)','Credit inversion\n(eligible lagging groups)','Mean advantage\n(token weighted)']):ax.set_ylabel(label)
    save_figure(fig,'fig_A_paired_credit',out)
    fig,axes=plt.subplots(5,3,figsize=(10.2,10.5),sharex='col')
    for j,bench in enumerate(['AC1','ERDOS','C26']):
        for mode in MODES:
            ds=[d for d in mainsteps if d['benchmark']==bench and d['mode']==mode]
            for i,key in enumerate(['valid_rate','timeout_rate','code_rate','memory_rate','sibling_jaccard_distance']):trajectory(axes[i,j],ds,key,mode)
        axes[0,j].set_title(bench+(' (unpaired)' if bench=='C26' else ''))
        axes[0,j].legend();axes[-1,j].set_xlabel('Completed step')
        for ax in axes[:,j]:ax.set_ylim(-.03,1.03)
    for ax,label in zip(axes[:,0],['Valid fraction','Timeout fraction','Code-error fraction\n(excludes memory / exit unknown)','Explicit memory-failure fraction','Sibling code Jaccard distance']):ax.set_ylabel(label)
    save_figure(fig,'fig_B_paired_failures_diversity',out)
    fig,axes=plt.subplots(5,3,figsize=(10.2,10.5),sharex='col')
    proxy_keys=['unique_valid_normalized_fraction','response_length_mean','length_gap_positive_minus_negative','top_decile_group_breadth','policy_drift_proxy']
    for j,bench in enumerate(['AC1','ERDOS','C26']):
        for mode in MODES:
            ds=[d for d in mainsteps if d['benchmark']==bench and d['mode']==mode]
            for i,key in enumerate(proxy_keys):trajectory(axes[i,j],ds,key,mode)
        axes[0,j].set_title(bench+(' (unpaired)' if bench=='C26' else ''))
        axes[0,j].legend();axes[-1,j].set_xlabel('Completed step')
    for ax,label in zip(axes[:,0],['Unique normalized valid code','Mean response tokens','Length gap: positive − negative','Top-decile group breadth','Policy drift / KL proxy\n(NOT entropy)']):ax.set_ylabel(label)
    save_figure(fig,'appendix_paired_proxies',out)
    fig,axes=plt.subplots(2,2,figsize=(9,6.5))
    cp=[d for d in steps if d['run']=='circle_packing-hinge-1203-0858-triout32-done' and d.get('frontier') is not None]
    ac2=[d for d in steps if d['run']=='ac2-hinge-1203-1415-triout100' and d['step']>=14 and d.get('frontier') is not None]
    colors=['#333333','#009E73','#CC79A7']
    for idx,variant in enumerate(['runtime','0.0001','0.001']):
        lab='Original' if idx==0 else r'$\epsilon_{rel}='+variant+'$'
        for ax,ds,key in [(axes[0,0],cp,'jitter'),(axes[0,1],ac2,'saturation')]:
            col=('fixed_0.0001_jitter_original_max_multiplier' if key=='jitter' else 'saturation_down_fraction_valid') if idx==0 else 'fixed_'+variant+('_jitter_max_multiplier' if key=='jitter' else '_down_saturation_valid')
            ax.plot([d['step'] for d in ds],[d.get(col) if d.get(col) is not None else np.nan for d in ds],marker='o',ms=4,color=colors[idx],label=lab)
        for ax,ds in [(axes[1,0],cp),(axes[1,1],ac2)]:
            col='scale_runtime' if idx==0 else 'fixed_'+variant+'_scale'
            ax.semilogy([d['step'] for d in ds],[max(d[col],1e-18) for d in ds],marker='o',ms=3,color=colors[idx],label=lab)
    axes[0,0].set_title('C32 numerical-jitter boosts');axes[0,0].set_ylabel('Max multiplier on 1 + A\n(0 < improvement < 1e−12)');axes[0,0].axhline(1,color='gray',lw=.7)
    axes[0,1].set_title('AC2 stalled steps 15–17');axes[0,1].set_ylabel('Valid fraction with tanh < −0.95');axes[0,1].set_ylim(-.03,1.03)
    for ax in axes.flat:ax.legend();ax.set_xlabel('Completed step')
    axes[1,0].set_ylabel('Normalization scale');axes[1,1].set_ylabel('Normalization scale')
    save_figure(fig,'fig_C_counterfactual_scale',out)
    hinge_runs=sorted({d['run'] for d in steps if d['mode']=='hinge'})
    for start in range(0,len(hinge_runs),4):
        page=hinge_runs[start:start+4];fig,axes=plt.subplots(len(page),2,figsize=(10,2.1*len(page)),squeeze=False)
        for row,run in enumerate(page):
            ds=[d for d in steps if d['run']==run and d.get('frontier') is not None]
            x=[d['step'] for d in ds]
            axes[row,0].plot(x,[d['suppression_share'] if d['suppression_share'] is not None else np.nan for d in ds],label='Suppression',color='#D55E00')
            axes[row,0].plot(x,[d['boost_share'] if d['boost_share'] is not None else np.nan for d in ds],label='Boost',color='#0072B2')
            axes[row,1].plot(x,[d['token_mean_advantage'] for d in ds],label='Mean advantage',color='#333333');axes[row,1].axhline(0,lw=.7,color='gray')
            second=axes[row,1].twinx();second.bar(x,[d['breakthrough_count'] for d in ds],alpha=.2,color='#009E73');second.set_ylabel('Breakthroughs',fontsize=7);second.grid(False)
            for ax in axes[row]:ax.set_title(run.split('/')[-1],fontsize=7);ax.set_xlabel('Step');ax.legend(loc='best')
        save_figure(fig,f'appendix_regimes_{start//4+1}',out)
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    for ax,bench in zip(axes,['AC1','ERDOS','C26']):
        for mode in MODES:
            selected={d['run'] for d in mainsteps if d['benchmark']==bench and d['mode']==mode}
            for run in sorted(selected):
                values=sorted(r['raw_score'] for r in rollouts if r['run']==run and r['step']==0 and r['valid'] and r['raw_score'] is not None)
                if values:ax.plot(values,np.arange(1,len(values)+1)/len(values),color=PALETTES[mode],alpha=.65,label=MODES[mode] if run==sorted(selected)[0] else None)
        ax.set_title(bench);ax.set_xlabel('Step-0 valid raw score');ax.set_ylabel('Empirical CDF');ax.legend()
    save_figure(fig,'appendix_step0_distributions',out)


def fmt(value):
    if value is None:return '--'
    if isinstance(value,float):return f'{value:.6g}'
    return str(value)


def md_table(rows,columns):
    return '\n'.join(['| '+' | '.join(label for _,label in columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+['| '+' | '.join(fmt(r.get(k)).replace('|','/') for k,_ in columns)+' |' for r in rows])


def latex_table(rows,columns,caption):
    def escape(x):return fmt(x).replace('_',r'\_').replace('%',r'\%')
    env='table*' if len(columns)>6 else 'table'
    return '\n'.join(['\\begin{'+env+'}[t]',r'\centering',r'\small',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{'+'l'+'r'*(len(columns)-1)+'}',r'\toprule',' & '.join(label for _,label in columns)+r' \\',r'\midrule']+[' & '.join(escape(r.get(k)) for k,_ in columns)+r' \\' for r in rows]+[r'\bottomrule',r'\end{tabular}',r'}',r'\caption{'+caption+'}','\\end{'+env+'}'])


def report(out,inventory,steps,rollouts,pairs,mainsteps,mechanics,trends,cf,stalls,c26_horizon):
    hinge=[d for d in steps if d['mode']=='hinge' and d.get('frontier') is not None]
    suppressed=[]
    for bench in sorted({d['benchmark'] for d in hinge}):
        ds=[d for d in hinge if d['benchmark']==bench]
        n=sum(d['suppression_token_mass'] for d in ds);p=sum(d['boost_token_mass'] for d in ds)
        suppressed.append(dict(benchmark=bench,runs=len({d['run'] for d in ds}),steps=len(ds),suppression=safe_ratio(n,n+p),boost=safe_ratio(p,n+p)))
    cols=[('benchmark','Task'),('mode','Mode'),('runs','Runs'),('stale_positive_token_share','Stale credit'),('inversion_higher_group_rate','Inversion'),('token_mean_advantage','Mean A')]
    tex_main=latex_table(mechanics,cols,'Descriptive matched-horizon mechanism comparison. C26 is an unpaired cohort; averages weight runs equally. Stale credit uses positive token-weighted advantage mass. Inversion conditions on eligible lagging groups. These are not causal effect estimates.')
    cfcols=[('benchmark','Task'),('eps_rel',r'$\epsilon$'),('regime','Regime'),('steps','Steps'),('scale_pearson','Scale corr.'),('unchanged_rollout_fraction','Unchanged')]
    tex_cf=latex_table([x for x in cf if x['regime']=='advancing' and x['steps']],cfcols,'Offline scale counterfactuals on the same saved hinge trajectories. Advancing means at least one strict breakthrough, including numerical jitter. Unchanged uses atol=1e-10, rtol=1e-8. No retraining or causal performance inference.')
    (out/'tables'/'main_mechanisms.tex').write_text(tex_main+'\n')
    (out/'tables'/'appendix_scale.tex').write_text(tex_cf+'\n')
    pcols=[('benchmark','Task'),('pair','Trial'),('horizon','Last step'),('entropic_step0','RS step 0'),('hinge_step0','PRPO step 0'),('entropic_final','RS final'),('hinge_final','PRPO final'),('entropic_delta_raw','RS delta'),('hinge_delta_raw','PRPO delta')]
    tex_pairs=latex_table(pairs,pcols,'Trial-label pairs evaluated at their common completed horizon. Delta is raw final minus step-0 best; negative is improvement for AC1 and Erdos. Seeds and sampling batches are not shared.')
    (out/'tables'/'paired_scores.tex').write_text(tex_pairs+'\n')
    txt=['# ICML run analysis','', '## Scope and reproducibility',
         f'Inventory: {len(inventory)} run directories, {sum(bool(r["completed_steps"]) for r in inventory)} with completed step summaries. Mechanistic data: {len(steps)} completed RS-GRPO/PRPO steps and {len(rollouts):,} rollouts. Other modes remain in inventory only.',
         'A completed step requires `completed: true` in its summary. A completed run is NOT inferred from its name, current `num_steps`, or having some completed steps. `final_marker` and `name_says_done` are recorded separately. Current configs can have been edited after the run. Archived runs are inventoried and archived hinge runs enter stress diagnostics, never the main benchmark comparisons. Restarted step copies are excluded.',
         'Run from the repository root: `python3.11 icml_analysis/analyze_runs.py`. Dependencies are pinned in `requirements.txt`. The script reads source artifacts, executes no generated code, and writes only to its output directory. `input_manifest.csv` fingerprints consumed metadata, response text hashes, configs, and summaries; `schema.json` records observed fields. Rerunning after files arrive intentionally changes the dataset. Figures are PDF/PNG in `figures/`; all intermediate metrics are CSV in `data/`.',
         '## Main benchmark pairing and step-0 fairness',
         'AC1 trials 1–3 and Erdős trials 1–2 are paired by matching trial labels, not verified randomized pairs. Erdős RS-GRPO trial 3 is unmatched and excluded from the main comparison. C26 has two RS-GRPO runs both labeled triout1 and three PRPO runs; no unique pairing is defensible. It is explicitly an **unpaired cohort**. C32 is a different task and is never pooled into C26. C26 main plots use common steps 0–'+str(c26_horizon)+'. AC1/Erdős use each pair’s common horizon. Individual-run values and changing contributor counts are available in CSV.',
         'Step 0 is an **untrained sampling/evaluation batch**, followed by the first update; it is not the archived seed itself. `step00.parents.json` identifies seed parents at timestep -1. In hinge, frontier is None at step 0 and advantages equal sibling advantages. Source: `orchestrator.py` seed initialization, train_step, and training/checkpoint loop; `training/hinge.py` frontier-None branch. The saved seed-parent scores vary between Erdős runs. All numerical seed-parent ranges, score quantiles, response fingerprints, and deterministic flags are in `inventory.csv`. A common integer seed is not evidence of identical sampled batches.',
         md_table(pairs,pcols),
         'Positive `PRPO_minus_RS_*_quality` and direction-adjusted improvements mean better quality; raw delta remains final minus step0 as requested. Both initial and final scores must be shown: subtracting step0 does not remove seed selection, stochastic execution, unequal hardware, or regression-to-the-mean confounding.',
         '### Step-0 distributions and seed-parent ranges',
         md_table([r for r in inventory if r['run'] in {d['run'] for d in mainsteps}], [('run','Run'),('seed_parent_raw_min','Seed min'),('seed_parent_raw_max','Seed max'),('step0_raw_q0.25','Step0 Q25'),('step0_raw_q0.5','Step0 median'),('step0_raw_q0.75','Step0 Q75'),('step0_valid_rate','Valid'),('deterministic','Deterministic')]),
         '## Paired mechanistic comparison',md_table(mechanics,cols),
         '**Metric definitions.** Positive shares divide by the total positive advantage mass over all rollouts, not only valid rollouts. Stale/advancing require validity; ties and invalids are separate columns, so stale+advancing need not sum to one. Zero-positive-mass steps have missing shares, not zeros. Token weighting uses generated response length, before importance ratios and KL correction.',
         'For credit inversion, select each group’s highest-reward valid child (largest advantage breaks reward ties). If it is stale, compare it with strictly higher-reward valid children in other groups. Inversion means at least one such child receives strictly less advantage. A separate column restricts comparators to breakthroughs. Group rates condition on having an eligible comparator; step rates condition on at least one eligible group. This is an existential ordering diagnostic, not a count of pairwise inversions.',
         '### Failure trends at matched horizons',md_table(trends,[('run','Run'),('window_steps','Window'),('timeout_rate_early','Early timeout'),('timeout_rate_late','Late timeout'),('timeout_rate_change','Change'),('code_rate_change','Code change'),('memory_rate_change','Memory change')]),
         'Early/late windows are the first/last floor(number of matched completed steps / 3), at least one step. These are descriptive within-run contrasts; sibling rollouts are dependent and only 2–3 benchmark trials exist, so we do not report rollout-level significance tests. C26’s common three-step horizon is too short for a late-stage claim. Timeout creep differences and stall-conditioned failure summaries are in `failure_contrasts.csv` and `stall_failure_by_run.csv`; neither identifies a causal hinge effect.',
         '**Failure classification is disjoint:** valid; explicit memory allocation/OOM; timeout; code error; unspecified process exit; constraint; other. Memory matches explicit error text only, not guessed from exit codes. `original_code_failure_count` preserves the original broader classification. Training OOM quarantine is not sandbox OOM. Missing code extraction is reported separately.',
         '**Diversity is behavioral, not entropy.** Exact code hashes and AST-normalized code hashes count unique valid programs, not unique mathematical constructions. AST normalization removes formatting/comments but retains names and literal values. Unparseable extracted code uses whitespace normalization and is flagged. Sibling Jaccard uses lexical token sets from extracted final code, up to 64 deterministically selected pairs per parent group; it is a proxy, not semantic distance. Top-decile breadth includes reward ties and reports both group and actual parent-ID breadth. Response-length means and positive-minus-negative length gaps are descriptive, not proof of length hacking.',
         '**No true policy entropy is stored in the inspected schemas/logging path.** `reference_kl_mean` is labeled `policy_drift_proxy` throughout: sampled old-policy minus base log-probability difference, not entropy or exact distributional KL. No missing entropy is imputed from text diversity or drift. Scalar drift alone cannot establish an entropy explosion.',
         '## Hinge-wide regime and stall diagnostics',md_table(suppressed,[('benchmark','Task'),('runs','Runs'),('steps','Frontier steps'),('suppression','Suppression share'),('boost','Boost share')]),
         'Suppression/boost here measure absolute change from saved sibling advantage weighted by response tokens; they do not measure gradient norms, optimizer updates, or causal performance gains. Regime plots include every hinge run, archived runs labeled by their full run path. Offline suppression-only and boost-only means are in `steps.csv`.',
         md_table([x for x in stalls if x['length']>=2],[('run','Run'),('kind','Criterion'),('start','Start'),('end','End'),('length','Length'),('valid_rate_start','Initial valid'),('valid_rate_end','Final valid')]),
         'Strict stall means no valid r > b_t; effective plateau means best valid reward improvement < 1e-9, in reward units, with no-valid batches included. These definitions differ from raw-score improvement for transformed AC1/Erdős rewards. Fraction saturated uses |tanh| > 0.95 among valid rollouts. Stale-positive fraction conditions on valid r < b_t. Net-negative scalar advantage does not mean every trajectory or parameter gradient is negative.',
         '## Offline normalization-scale counterfactuals',
         'Original runtime scale is Q95−Q75 with the actual implementation’s Q95−median then full-range fallback. `scale_q95_q75`, `scale_runtime`, and `scale_fallback_used` are separately exported; silently replacing the real fallback would misstate the comparison. Reconstructed original hinge advantages must agree with saved values (maximum error recorded below).',
         'Fixed scale: `max(max(Q95,b_t)-Q75, eps_rel*(b_t-r_init))`, for eps_rel=1e-4 and 1e-3. `r_init` is the best valid reward in step 0, not raw score. If no valid step0 exists, the first valid observed batch is used and must be interpreted separately. For no valid batch, Q75=Q95=b_t; all-invalid hinge penalties do not depend on the scale. At exactly zero scale, valid lever is zero, matching runtime behavior. Kappa stays 0.7.',
         md_table([x for x in cf if x['steps']],cfcols),
         'Advancing includes any strict breakthrough; it is not synonymous with a numerically meaningful improvement. The script additionally exports a meaningful-advancing subset with max reward gap >=1e-9. Correlation compares per-step scales; unchanged fraction weights rollouts and uses atol=1e-10, rtol=1e-8 on advantages. Both can differ substantially: high correlation is not equivalence.',
         '### Circle-packing jitter and AC2 stall details',
         'The following are counterfactual **signal** effects on fixed saved trajectories, not outcomes from training modified policies. The multiplier is on (1+A_sibling), not on A itself.',
         md_table([d for d in steps if (d['run']=='circle_packing-hinge-1203-0858-triout32-done' and 3<=d['step']<=7) or (d['run']=='ac2-hinge-1203-1415-triout100' and 15<=d['step']<=17)], [('run','Run'),('step','Step'),('scale_runtime','s original'),('fixed_0.0001_scale','s fixed 1e-4'),('fixed_0.001_scale','s fixed 1e-3'),('fixed_0.0001_jitter_original_max_multiplier','Jitter original'),('fixed_0.0001_jitter_max_multiplier','Jitter fixed'),('saturation_down_fraction_valid','Down sat original'),('fixed_0.0001_down_saturation_valid','Down sat fixed')]),
         'Near/far stale separation is exported as mean tanh for top/bottom reward quartiles of valid stale rollouts, with thresholds and ties inclusive; empty strata remain missing. Early real breakthrough multiplier summaries are exported in `early_breakthrough_preservation.csv`. Claims of preservation or unchanged behavior must use those numbers, not the proposed formula alone.',
         '## Copy-paste LaTeX (requires booktabs and graphicx)', '### Main', '```latex',tex_main,'```','```latex',tex_pairs,'```','### Appendix','```latex',tex_cf,'```',
         '## Logging true token-level entropy in the next causal runs (read-only code inspection)',
         'The selected-token vectors returned by `compute_token_logprobs` cannot recover categorical entropy. The full response-token distribution exists in `training/trainers.py`, `_score_hidden_token_chunks.project`, immediately after `log_probs = F.log_softmax(logits, dim=-1)`. The following four lines, placed there, emit exact full-vocabulary response-token entropy totals during a dedicated `with_grad=False` policy-scoring pass:',
         '```python','        if not with_grad:','            with torch.no_grad():','                entropy_nats = torch.special.entr(log_probs.exp()).sum(dim=-1)','                print(f"[policy_entropy_chunk] sum_nats={entropy_nats.double().sum().item():.12g} response_tokens={entropy_nats.numel()}", flush=True)','```',
         'Aggregate sum_nats / response_tokens across chunks, trajectories and ranks; never average chunk means. This is entropy of the trainer’s unwarped full-vocabulary policy at sampled response histories, not sequence entropy or necessarily the temperature/top-p warped sampler. Run the diagnostic once with adapters enabled, dropout disabled, fixed pre/post-update timing, and tag the outer pass with step/rank/policy version. Do not enable this during normal backward/checkpoint recomputation, base-reference scoring or OOM retries: those would duplicate or mix measurements. The snippet intentionally gates on the closure’s `with_grad`, rather than torch.is_grad_enabled(), because reentrant checkpoints run a no-grad forward. The alternate/fallback scorer needs equivalent instrumentation if this decoder path is bypassed. Instrumentation and the dedicated pass are recommendations only; training files were not modified.',
         'A causal follow-up should start suppression-only, boost-only, full hinge and fixed-scale policies from the same checkpoint/archive, use declared independent seeds and equal generation/evaluation budgets, keep failure categories separate, and log entropy alongside drift. This observational suite does not replace that experiment.'
         ]
    errors=[d['hinge_reconstruction_max_error'] for d in hinge]
    txt.insert(5,f'Maximum reconstructed hinge-advantage error: {max(errors) if errors else None:.3g}. Warnings: {len(WARNINGS)} (see warnings.json).')
    inventory_sections=['## Complete inventory (including incomplete-run status)']
    for label,predicate in [
        ('A. Main trial-label pairs and explicitly unpaired C26 cohort',lambda r:r.get('main_comparison_included')),
        ('B. Hinge-only scale and archived hinge diagnostics',lambda r:r['mode']=='hinge' and not r.get('main_comparison_included')),
        ('C. Unmatched RS-GRPO and other-mode runs (not pooled with main comparisons)',lambda r:r['mode']!='hinge' and not r.get('main_comparison_included'))]:
        inventory_sections.extend([label,md_table([r for r in inventory if predicate(r)],[('run','Run'),('benchmark','Task'),('mode','Mode'),('completed_steps','Steps'),('last_step','Last'),('rollouts_per_step','Batch sizes'),('best_final','Raw best'),('delta_raw_final_minus_step0','Raw delta'),('final_marker','Final marker')])])
    insertion=txt.index('## Main benchmark pairing and step-0 fairness')
    txt[insertion:insertion]=inventory_sections
    txt.insert(txt.index('## Paired mechanistic comparison'),
               'Figures A/B and paired proxy panels show equal-run means; translucent bands show observed run minima/maxima, not confidence intervals. `plot_contributors.csv` supplies the exact number of runs at each point; pair-specific horizons can leave one contributing pair at the tail. C26 common-horizon curves are deliberately short.')
    extra=['### All hinge counterfactual case studies: saturation and near/far separation']
    cases=[d for d in hinge if d.get('zero_breakthrough') and (d['benchmark'] in {'AC2','ERDOS'})]
    for eps in [1e-4,1e-3]:
        prefix='fixed_'+str(eps)+'_'
        extra.extend([f'eps_rel={eps}',md_table(cases,[('run','Run'),('step','Step'),('saturation_down_fraction_valid','Original saturated'),(prefix+'down_saturation_valid','Fixed saturated'),(prefix+'original_near_stale_lever_mean','Original near'),(prefix+'original_far_stale_lever_mean','Original far'),(prefix+'near_stale_lever_mean','Fixed near'),(prefix+'far_stale_lever_mean','Fixed far')])])
    early=[d for d in hinge if d['step']<=2 and d.get('max_reward_gap') is not None and d['max_reward_gap']>=1e-9]
    extra.extend(['### Early real breakthrough preservation (same saved trajectories)',md_table(early,[('run','Run'),('step','Step'),('fixed_0.0001_breakthrough_original_mean_multiplier','Original mean multiplier'),('fixed_0.0001_breakthrough_mean_multiplier','Fixed 1e-4'),('fixed_0.001_breakthrough_mean_multiplier','Fixed 1e-3')])])
    txt[txt.index('## Copy-paste LaTeX (requires booktabs and graphicx)'):txt.index('## Copy-paste LaTeX (requires booktabs and graphicx)')]=extra
    (out/'report.md').write_text('\n\n'.join(txt)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--diversity-pairs',type=int,default=64)
    args=parser.parse_args();root=args.root.resolve();out=args.output.resolve()
    for name in ['data','tables','figures']: (out/name).mkdir(parents=True,exist_ok=True)
    inventory,steps,rollouts,inversions,manifest=collect(root,out,args.diversity_pairs)
    pairs,chosen=make_pairs(inventory,steps)
    mainsteps,c26_horizon=main_data(steps,pairs)
    mechanics,trends,cf=tables(mainsteps,steps,pairs);stalls=streaks(steps)
    main_runs={d['run'] for d in mainsteps}
    for inv in inventory:
        inv['main_comparison_included']=inv['run'] in main_runs
        inv['pair_status']='trial_label_pair' if inv['run'] in chosen else 'unpaired_C26' if inv['cohort']=='C26_unpaired_cohort' else 'not_paired'
    contributors=[]
    for bench,mode,step in sorted({(d['benchmark'],d['mode'],d['step']) for d in mainsteps}):
        contributors.append(dict(benchmark=bench,mode=mode,step=step,runs=len({d['run'] for d in mainsteps if (d['benchmark'],d['mode'],d['step'])==(bench,mode,step)})))
    write_csv(out/'data'/'plot_contributors.csv',contributors)
    failure_contrasts=[]
    for p in pairs:
        e=next(t for t in trends if t['run']==p['RS_GRPO']);h=next(t for t in trends if t['run']==p['PRPO'])
        failure_contrasts.append(dict(benchmark=p['benchmark'],pair=p['pair'],RS_timeout_change=e['timeout_rate_change'],PRPO_timeout_change=h['timeout_rate_change'],difference_PRPO_minus_RS=h['timeout_rate_change']-e['timeout_rate_change']))
    stall_failures=[]
    for run in sorted({d['run'] for d in steps}):
        for status in [False,True]:
            ds=[d for d in steps if d['run']==run and d.get('frontier') is not None and d.get('zero_breakthrough')==status]
            if ds:stall_failures.append(dict(run=run,mode=ds[0]['mode'],stall=status,steps=len(ds),rollouts=sum(d['n'] for d in ds),valid_rate=sum(d['valid'] for d in ds)/sum(d['n'] for d in ds),timeout_rate=sum(d['timeout_count'] for d in ds)/sum(d['n'] for d in ds),code_rate=sum(d['code_count'] for d in ds)/sum(d['n'] for d in ds)))
    for name,rows in [('inventory',inventory),('steps',steps),('rollouts',rollouts),('group_inversions',inversions),('input_manifest',manifest),('paired_scores',pairs),('main_comparison_steps',mainsteps),('main_mechanisms',mechanics),('failure_trends',trends),('failure_contrasts',failure_contrasts),('stall_failure_by_run',stall_failures),('stalls',stalls),('counterfactual_summary',cf)]:write_csv(out/'data'/f'{name}.csv',rows)
    early=[d for d in steps if d['mode']=='hinge' and 1<=d['step']<=2 and d.get('max_reward_gap',0) is not None and d.get('max_reward_gap',0)>=1e-9]
    write_csv(out/'data'/'early_breakthrough_preservation.csv',[{k:v for k,v in d.items() if k in ['run','step','benchmark','breakthrough_count'] or 'breakthrough_mean_multiplier' in k or 'breakthrough_original_mean_multiplier' in k} for d in early])
    meaningful=[d for d in steps if d['mode']=='hinge' and d.get('max_reward_gap') is not None and d['max_reward_gap']>=1e-9]
    _,_,meaningful_cf=tables([],meaningful,[])
    write_csv(out/'data'/'meaningful_advancing_counterfactual.csv',[d for d in meaningful_cf if d['regime']=='advancing'])
    (out/'data'/'schema.json').write_text(json.dumps({k:sorted(v) for k,v in SCHEMA.items()},indent=2))
    (out/'data'/'warnings.json').write_text(json.dumps(WARNINGS,indent=2))
    (out/'data'/'source_manifest.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'training/hinge.py',root/'training/trainers.py',root/'training/hybrid.py',root/'orchestrator.py',Path(__file__).resolve()]},indent=2))
    figures(out,mainsteps,steps,pairs,rollouts)
    report(out,inventory,steps,rollouts,pairs,mainsteps,mechanics,trends,cf,stalls,c26_horizon)
    print(f'DONE: {len(inventory)} inventories, {len(steps)} analyzed steps, {len(rollouts)} rollouts; {out}',flush=True)


if __name__=='__main__':
    main()
