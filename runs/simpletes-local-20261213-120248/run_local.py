"""Run the released SimpleTES constructors concurrently in HierDiscover's sandbox."""
import concurrent.futures
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

from evaluation.sandbox import run_code
from problems.ac_inequalities import evaluate_sequence_ac1, evaluate_sequence_ac2


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify(task, heights):
    evaluator = evaluate_sequence_ac1 if task == 'ac1' else evaluate_sequence_ac2
    code = ('import numpy as np\n' + inspect.getsource(evaluator)
            + '\ndef verify():\n    return float(evaluate_sequence('
            + repr(heights) + '))\n')
    return run_code(code, 'verify', 1800, max_cpus=2,
                    stdout_feedback=True, hard_timeout=True, include_stderr=True)


def execute(task):
    start = time.monotonic()
    saved = json.loads((OUT / f'{task}_best_construction.json').read_text())
    initial = saved['construction'] if isinstance(saved, dict) else saved
    code = ('GLOBAL_BEST_CONSTRUCTION = ' + repr(initial) + '\n'
            + (OUT / f'{task}_best.py').read_text())
    entrypoint = 'propose_candidate' if task == 'ac1' else 'construct_function'
    (OUT / f'{task}_sandbox_input.py').write_text(code)
    metadata = dict(task=task, status='running', entrypoint=entrypoint,
                    timeout_s=1100, max_cpus=2, initialization='released best construction',
                    initial_length=len(initial), started_at=time.time())
    save(f'{task}_result.json', metadata)
    print(f'{task}: started; initial length {len(initial)}', flush=True)
    result = run_code(code, entrypoint, 1100, max_cpus=2,
                      stdout_feedback=True, hard_timeout=True, include_stderr=True)
    metadata['search_elapsed_s'] = time.monotonic() - start
    heights = result.pop('value', None)
    metadata['sandbox'] = result
    metadata['status'] = 'verifying' if result['ok'] else 'failed'
    if heights is not None:
        save(f'{task}_returned_construction.json', heights)
        metadata['returned_length'] = len(heights)
    save(f'{task}_result.json', metadata)
    print(f'{task}: search finished: {metadata["status"]}', flush=True)
    metadata['initial_verification'] = verify(task, initial)
    if result['ok']:
        metadata['returned_verification'] = verify(task, heights)
        metadata['status'] = 'completed' if metadata['returned_verification']['ok'] else 'verification_failed'
    metadata['total_elapsed_s'] = time.monotonic() - start
    save(f'{task}_result.json', metadata)
    print(json.dumps(metadata), flush=True)
    return metadata


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(execute, task): task for task in ('ac1', 'ac2')}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception:
                error = traceback.format_exc()
                save(f'{futures[future]}_driver_error.json', {'error': error})
                print(error, flush=True)
