"""Export the 1,801 identified harness failures from the original run as a zip."""

import io
import json
from pathlib import Path
import re
import sys
import zipfile


run = Path('runs/denoising-hinge-1210-0422-triout100')
rows = []
archive = io.BytesIO()
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
    output.writestr('config.json', (run / 'config.json').read_bytes())
    snapshots = [json.loads(f.read_text()) for f in run.glob('step*/step*.best.json')]
    best = min(snapshots, key=lambda x: x['raw_score'])
    output.writestr('original_sota.json', json.dumps(best, indent=2))
    for step in range(12):
        for meta in sorted((run / f'step{step:02d}').glob('*.meta.json')):
            record = json.loads(meta.read_text())
            message = record.get('msg', '')
            future = 'from __future__ imports must occur at the beginning' in message
            missing = message == "run_failed: name 'magic_denoise' is not defined"
            if not (future or missing):
                continue
            response = meta.with_suffix('').with_suffix('.txt').read_text()
            blocks = [m.group(1).rstrip() for m in re.finditer(
                r'```python\n(?!```)(.*?)(?:\n```)?(?=\n```|$)', response, re.DOTALL)]
            definitions = [code for code in blocks[:-1]
                           if re.search(r'^def magic_denoise\(', code, re.MULTILINE)]
            if missing:
                if not definitions or re.search(r'^def magic_denoise\(', blocks[-1], re.MULTILINE):
                    continue
                code = definitions[-1]
                reason = 'discarded_implementation'
            else:
                code = blocks[-1]
                reason = 'future_import_wrapper'
            name = meta.name.removesuffix('.meta.json')
            filename = f'code/{name}.py'
            extraction_note = None
            try:
                compile(code, filename, 'exec')
                syntax_error = None
            except SyntaxError as error:
                syntax_error = str(error)
                # One answer closes its implementation with two backticks.
                clean = re.split(r'\n``[ \t]*\n', code, maxsplit=1)[0]
                if clean != code:
                    compile(clean, filename, 'exec')
                    code = clean
                    syntax_error = None
                    extraction_note = 'Removed prose after malformed two-backtick closing fence'
            output.writestr(filename, code + '\n')
            rows.append({'name': name, 'file': filename, 'reason': reason,
                         'source_meta': str(meta), 'source_response': str(meta.with_suffix('').with_suffix('.txt')),
                         'original_error': message, 'syntax_error': syntax_error,
                         'extraction_note': extraction_note})
    counts = {reason: sum(row['reason'] == reason for row in rows)
              for reason in ('discarded_implementation', 'future_import_wrapper')}
    if counts != {'discarded_implementation': 1412, 'future_import_wrapper': 389}:
        raise RuntimeError(f'Unexpected extraction counts: {counts}')
    output.writestr('manifest.json', json.dumps({'run': str(run), 'counts': counts,
                                              'candidates': rows}, indent=2))
sys.stdout.buffer.write(archive.getvalue())
