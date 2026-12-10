"""Reevaluate recovered programs through the original denoising sandbox."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
from queue import Queue
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from evaluation.sandbox import run_code
from problems.base import ParentContext
from problems.denoising import Denoising


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def original_sota(run, fallback):
    best = fallback
    for path in run.glob('step*/step*.best.json'):
        try:
            snapshot = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if snapshot['raw_score'] < best['raw_score']:
            best = snapshot
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=100)
    parser.add_argument('--timeout', type=float, default=None)
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= args.workers <= len(cpus):
        parser.error(f'--workers must be between 1 and {len(cpus)} available CPUs')
    manifest = json.loads((HERE / 'manifest.json').read_text())
    cfg = json.loads((HERE / 'config.json').read_text())
    cfg['eval_python'] = sys.executable
    timeout = args.timeout if args.timeout is not None else cfg['sandbox_timeout_s']
    problem = Denoising(cfg)
    baseline = problem.baseline
    run = ROOT / manifest['run']
    sota = original_sota(run, json.loads((HERE / 'original_sota.json').read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    cpu_pool = Queue()
    for cpu in cpus[:args.workers]:
        cpu_pool.put(cpu)

    def evaluate(row):
        path = args.output / (row['name'] + '.json')
        if path.exists():
            return json.loads(path.read_text())
        started = time.monotonic()
        result = {'name': row['name'], 'file': row['file'], 'reason': row['reason'],
                  'valid': False, 'mse': None, 'poisson': None,
                  'mse_normalized': None, 'poisson_normalized': None,
                  'score': None, 'reward': 0.0, 'error': None}
        cpu = cpu_pool.get()
        try:
            code = (HERE / row['file']).read_text()
            # Future directives must precede the evaluator's injected imports.
            lines = code.splitlines(keepends=True)
            directives = []
            for node in ast.parse(code).body:
                if isinstance(node, ast.ImportFrom) and node.module == '__future__':
                    directives.append(''.join(lines[node.lineno - 1:node.end_lineno]))
                    lines[node.lineno - 1:node.end_lineno] = ['\n'] * (node.end_lineno - node.lineno + 1)
            program = '\n'.join(directives) + '\n' + problem.preprocess(''.join(lines), ParentContext())
            outcome = run_code(program, problem.entrypoint, timeout, max_cpus=1,
                               cpu_id=cpu, python_executable=sys.executable,
                               stdout_feedback=True)
            diagnostics = '\n'.join(str(outcome.get(key) or '') for key in ('stdout', 'traceback', 'stderr'))
            (args.output / (row['name'] + '.log')).write_text(diagnostics)
            if not outcome['ok']:
                result['error'] = outcome.get('error', 'sandbox failed')
            else:
                mse, poisson = map(float, outcome['value'][:2])
                result['mse'] = mse if math.isfinite(mse) else None
                result['poisson'] = poisson if math.isfinite(poisson) else None
                scored = problem.score(outcome['value'], outcome.get('stdout', ''))
                result.update(valid=scored.valid, reward=float(scored.reward),
                              error=None if scored.valid else scored.msg)
                if math.isfinite(mse) and math.isfinite(poisson):
                    mn = (baseline['baseline_mse'] - mse) / (baseline['baseline_mse'] - baseline['perfect_mse'])
                    pn = (baseline['baseline_poisson'] - poisson) / (baseline['baseline_poisson'] - baseline['perfect_poisson'])
                    result.update(mse_normalized=mn, poisson_normalized=pn, score=(mn + pn) / 2)
        except Exception as error:
            result['error'] = f'{type(error).__name__}: {error}'
        finally:
            cpu_pool.put(cpu)
        result.update(cpu=cpu, elapsed_s=time.monotonic() - started)
        write_json(path, result)
        return result

    # rows = manifest['candidates']
    rows = sorted(manifest['candidates'], key=lambda row: row['name'], reverse=True)
    print(f'{len(rows)} candidates; {args.workers} parallel workers; 1 CPU each; timeout={timeout}s', flush=True)
    print(f'Current valid SOTA MSE={sota["raw_score"]:.12g}', flush=True)
    results = []
    fields = ['name', 'valid', 'mse', 'poisson', 'mse_normalized', 'poisson_normalized', 'score', 'reward', 'error', 'elapsed_s', 'cpu', 'reason', 'file']
    with (args.output / 'scores.tsv').open('w', newline='') as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.DictWriter(output, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        futures = [pool.submit(evaluate, row) for row in rows]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            writer.writerow(result)
            output.flush()
            sota = original_sota(run, sota)
            if result['valid'] and result['mse'] < sota['raw_score']:
                sota = dict(result, raw_score=result['mse'])
                write_json(args.output / 'sota.json', sota)
                (args.output / 'sota.py').write_text((HERE / result['file']).read_text())
                print(f'NEW SOTA {result["name"]}: MSE={result["mse"]:.12g} Poisson={result["poisson"]:.12g} reward={result["reward"]:.12g}', flush=True)
            print(f'[{len(results)}/{len(rows)}] {result["name"]} valid={result["valid"]} MSE={result["mse"]} Poisson={result["poisson"]} error={result["error"]}', flush=True)
    write_json(args.output / 'summary.json', {'total': len(results), 'valid': sum(r['valid'] for r in results), 'best': sota})
    print(f'Done. Best valid MSE={sota["raw_score"]:.12g}; scores: {args.output / "scores.tsv"}', flush=True)


if __name__ == '__main__':
    main()
