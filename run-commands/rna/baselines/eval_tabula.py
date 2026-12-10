"""Run the pinned denoisers on prepared Tabula data and print live source locations."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from evaluation.denoising_reporting import REPORT_DATA_DIR, SPLIT_SEED, reporting_program, table_metrics
from evaluation.sandbox import run_code


def start_progress(method, path):
    """Included in the generated program so its frame locations match the saved copy."""
    import linecache
    import sys
    import threading
    import time

    main_thread = threading.get_ident()
    start = time.monotonic()

    def report():
        with open(path, 'a', buffering=1) as log:
            while True:
                frame = sys._current_frames()[main_thread]
                calls = []
                while frame is not None and len(calls) < 2:
                    if frame.f_code.co_filename == __file__:
                        line = linecache.getline(__file__, frame.f_lineno).strip()
                        name = frame.f_code.co_name
                        if name in ('_inverse_anscombe_refined', '_inverse_ft_refined') and '_' in frame.f_locals:
                            name += f' iteration {frame.f_locals["_"] + 1}/{frame.f_locals["n_iter"]}'
                        elif name == '_construct_diffusion_operator':
                            name += f' {frame.f_locals["metric"]} on {frame.f_locals["X_rep"].shape}'
                        calls.append(f'{name} (program.py:{frame.f_lineno}) {line}')
                    frame = frame.f_back
                del frame
                if calls:
                    print(f'[{method} {time.monotonic() - start:.0f}s] ' + ' <- '.join(calls), file=log)
                time.sleep(15)

    threading.Thread(target=report, daemon=True).start()


def echo_progress(path, done):
    with path.open() as reader:
        while not done.wait(0.5):
            print(reader.read(), end='', flush=True)
        print(reader.read(), end='', flush=True)


def evaluate(method, directory, metadata):
    source = json.loads((HERE / 'sources.json').read_text())[method]
    code = (HERE / f'{method}.py').read_bytes()
    if hashlib.sha256(code).hexdigest() != source['code_sha256']:
        raise ValueError(f'{method} source hash differs from the published baseline')

    directory.mkdir()
    progress = directory / 'progress.log'
    progress.touch()
    cfg = SimpleNamespace(dataset='tabula', eval_seed=42)
    program = (inspect.getsource(start_progress) + f'\nstart_progress({method!r}, {str(progress)!r})\n'
               + reporting_program(code.decode(), cfg, REPORT_DATA_DIR / 'tabula'))
    (directory / 'program.py').write_text(program)
    record = dict(method=method, dataset='tabula', **metadata, source=source, status='running')
    metrics = directory / 'metrics.json'
    metrics.write_text(json.dumps(record, indent=2) + '\n')
    print(f'[{method}] Starting {metadata["shape"]}. Live log: {progress}', flush=True)

    done = threading.Event()
    reader = threading.Thread(target=echo_progress, args=(progress, done))
    reader.start()
    start = time.monotonic()
    try:
        result = run_code(program, 'run_denoising', None, max_cpus=2,
                          python_executable=sys.executable, stdout_feedback=True, include_stderr=True)
        (directory / 'stdout.log').write_text(result.get('stdout', ''))
        (directory / 'stderr.log').write_text(result.get('stderr', '') + '\n' + result.get('traceback', ''))
        if not result['ok']:
            raise RuntimeError(result.get('error', 'Sandbox failed'))
        record.update(table_metrics(*result['value'], metadata['baseline']), status='complete')
    except Exception as error:
        record.update(status='failed', error=str(error))
    except KeyboardInterrupt:
        record.update(status='interrupted')
        raise
    finally:
        done.set()
        reader.join()
        record['elapsed_s'] = time.monotonic() - start
        metrics.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        print(json.dumps(record), flush=True)
    return record['status'] == 'complete'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('ttt', 'simpletes'))
    args = parser.parse_args()
    if sys.platform == 'darwin':
        os.environ.setdefault('NUMBA_THREADING_LAYER', 'workqueue')
    dataset = REPORT_DATA_DIR / 'tabula'
    for filename in ('baseline.json', 'train.npy', 'test.npy'):
        if not (dataset / filename).is_file():
            parser.exit(1, f'Missing prepared Tabula file: {dataset / filename}\n')
    metadata = json.loads((dataset / 'baseline.json').read_text())
    if metadata.get('split_seed') != SPLIT_SEED or metadata.get('version') != 1:
        parser.exit(1, f'Unexpected Tabula split metadata: {dataset / "baseline.json"}\n')

    runs = HERE / '.runtime'
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='tabula-', dir=runs))
    print(f'Results: {output}', flush=True)
    success = True
    for method in ([args.method] if args.method else ['ttt', 'simpletes']):
        if not evaluate(method, output / method, metadata):
            success = False
    sys.exit(0 if success else 1)
