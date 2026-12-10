#!/usr/bin/env python3
"""Evaluate an unchanged reference denoiser on the full prepared Tabula split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.denoising_reporting import REPORT_DATA_DIR, prepared_datasets, reporting_program, table_metrics
from evaluation.sandbox import run_code

BASELINES = Path(__file__).resolve().parent / 'baselines'


def evaluate(method, output, cpus, timeout):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((BASELINES / 'sources.json').read_text())[method]
    code = (BASELINES / f'{method}.py').read_text()
    if hashlib.sha256(code.encode()).hexdigest() != source['code_sha256']:
        raise ValueError(f'{method}: reference source hash does not match')
    dataset = prepared_datasets(REPORT_DATA_DIR)['tabula']
    cfg = SimpleNamespace(dataset='ttt', eval_seed=42)
    program = reporting_program(code, cfg, REPORT_DATA_DIR / 'tabula')
    (output / 'program.py').write_text(program)
    report = dict(method=method, dataset='tabula', source=source, status='running',
                  split_seed=0, shape=dataset['shape'], baseline=dataset['baseline'],
                  candidate_kwargs={'verbose': True}, cpus=cpus, timeout_s=timeout,
                  cpu_ids=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None)
    path = output / 'metrics.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(f'{method}: full Tabula {dataset["shape"]}, CPUs {report["cpu_ids"]}', flush=True)
    start = time.monotonic()
    try:
        result = run_code(program, 'run_denoising', timeout, max_cpus=cpus,
                          python_executable=sys.executable, stdout_feedback=True,
                          include_stderr=True)
        (output / 'stdout.log').write_text(result.get('stdout', ''))
        (output / 'stderr.log').write_text(result.get('stderr', '') + '\n' + result.get('traceback', ''))
        if not result['ok']:
            raise RuntimeError(result.get('error', 'Evaluation failed'))
        mse, poisson = result['value']
        report.update(status='complete', **table_metrics(mse, poisson, dataset['baseline']))
    except Exception as error:
        report.update(status='failed', error=str(error))
    report['elapsed_s'] = time.monotonic() - start
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)
    return report['status'] == 'complete'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['ttt', 'simpletes'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpus', type=int, default=8)
    parser.add_argument('--timeout', type=float, default=7200)
    args = parser.parse_args()
    if args.cpus < 1 or args.timeout <= 0:
        parser.error('cpus and timeout must be positive')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.exit(0 if evaluate(args.method, args.output, args.cpus, args.timeout) else 1)
