"""One fixed development-only Qwen3 4B experiment; no provider credentials."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / 'veritaslab').is_dir() else HERE.parents[2]
sys.path.insert(0, str(ROOT))
from veritaslab import recognition_pilot as rp
from veritaslab.runner import HttpTransport, NoRedirect, Reply, utc_now

MODEL = 'Qwen3-4B-Q4_K_M'
HF_REV = 'bc640142c66e1fdd12af0bd68f40445458f3869b'
WEIGHTS = {
    'size': 2497280256,
    'sha256': '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5',
    'url': 'https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/' + HF_REV + '/Qwen3-4B-Q4_K_M.gguf',
}
RUNTIME = {
    'release': 'b13678',
    'size': 24821060,
    'sha256': '8b2d4ac1c4d03bf7b31e847bc091919c155cc63f5ec5f1d0d744651b6c680316',
    'url': 'https://github.com/ggml-org/llama.cpp/releases/download/b13678/llama-b13678-bin-ubuntu-x64.tar.gz',
}
SOURCE_SHA = '08a45b62d10e5341e63bc4ab54280269788dcca75c963f56cec2f508785ba25a'
PORT = 19213
MAX_CALLS = 20
DEADLINE = 900
SERVER_FLAGS = [
    '--alias', MODEL, '--host', '127.0.0.1', '--port', str(PORT),
    '--threads', '6', '--threads-batch', '6', '--ctx-size', '2048',
    '--parallel', '1', '--seed', '42', '--n-gpu-layers', '0',
    '--no-cache-prompt', '--cache-ram', '0', '--no-webui',
    '--chat-template-kwargs', '{"enable_thinking":false}',
]
CODE_FILES = ('driver.py', 'veritaslab/__init__.py', 'veritaslab/runner.py',
              'veritaslab/recognition_pilot.py')
PLAN_FILES = ('truth-plan.jsonl', 'requests.jsonl', 'plan-manifest.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def code_path(name):
    return HERE / 'driver.py' if name == 'driver.py' else ROOT / name


def code_hashes():
    return {name: digest(code_path(name)) for name in CODE_FILES}


def validated_inputs(raw):
    require(rp.sha(raw) == SOURCE_SHA, 'Historical truth plan hash mismatch')
    items = [rp.strict_json(line) for line in raw.decode('utf-8').splitlines()]
    require(len(items) == MAX_CALLS and len({x['id'] for x in items}) == MAX_CALLS,
            'Expected exactly 20 distinct historical IDs')
    for item in items:
        require(set(item) == {'id', 'phase', 'arm', 'input', 'prompt'} and
                item['phase'] == 'truth' and item['arm'] == 'unmasked' and
                set(item['input']) == {'id', 'claim', 'as_of'} and
                item['input']['id'] == item['id'] and
                all(type(v) is str for v in item['input'].values()) and
                type(item['prompt']) is str, 'Nonblind or nontruth input')
    requests = [rp.request_for(x, MODEL, 'truth') for x in items]
    return items, requests


def manifest(raw, requests):
    return {
        'cohort': 'exact historical LLM-03 twenty v3 development cases; no validation/test',
        'model': MODEL, 'hf_revision': HF_REV, 'weights': WEIGHTS, 'runtime': RUNTIME,
        'server_flags': SERVER_FLAGS, 'port': PORT, 'source_truth_plan_sha256': rp.sha(raw),
        'requests_sha256': rp.sha(rp.dump_rows(requests)), 'code_sha256': code_hashes(),
        'planned_calls': MAX_CALLS, 'max_tokens': rp.MAX_TOKENS, 'temperature': rp.TEMPERATURE,
        'seed': rp.SEED, 'timeout_seconds': 120, 'deadline_seconds': DEADLINE,
        'retries': 0, 'response_format': 'json_object with explicit schema',
    }


def freeze(source, output):
    raw = Path(source).read_bytes()
    _, requests = validated_inputs(raw)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'truth-plan.jsonl').write_bytes(raw)
    (output / 'requests.jsonl').write_bytes(rp.dump_rows(requests))
    (output / 'plan-manifest.json').write_bytes(rp.canonical(manifest(raw, requests)))


def verify_plan(plan):
    require(set(p.name for p in plan.iterdir()) == set(PLAN_FILES), 'Unexpected plan files')
    raw = (plan / 'truth-plan.jsonl').read_bytes()
    items, requests = validated_inputs(raw)
    require((plan / 'requests.jsonl').read_bytes() == rp.dump_rows(requests),
            'Frozen requests mismatch')
    require((plan / 'plan-manifest.json').read_bytes() == rp.canonical(manifest(raw, requests)),
            'Frozen settings/code mismatch')
    return items, requests


def stage(plan, output):
    verify_plan(plan)
    output.mkdir(parents=True, exist_ok=False)
    for name in CODE_FILES:
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(code_path(name), dest)
    shutil.copytree(plan, output / 'plan')
    # No key or crosswalk copied. The run command checks the staged inventory.


def verify_stage(plan):
    require(ROOT == HERE and plan.resolve() == HERE / 'plan', 'Run only in staged directory')
    paths = list(HERE.rglob('*'))
    require(not any(p.is_symlink() for p in paths), 'No symlinks in staged input')
    actual = {str(p.relative_to(HERE)) for p in paths if p.is_file()}
    expected = set(CODE_FILES) | {'plan/' + p for p in PLAN_FILES}
    require(actual == expected, 'Unexpected staged files (possible data leakage)')
    return verify_plan(plan)


def verify_file(path, spec):
    require(path.is_file() and path.stat().st_size == spec['size']
            and digest(path) == spec['sha256'], 'Size or SHA-256 mismatch')


def parse(reply, item):
    try:
        # Encode-check the parsed envelope and row before writing UTF-8.
        if reply.status == 'http_ok':
            rp.canonical(rp.strict_json(reply.raw_body))
        row = rp.parse_response(reply, item, MODEL)
        rp.canonical(row)
        return row
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
        return {'id': item['id'], 'phase': 'truth', 'arm': 'unmasked',
                'status': 'invalid_response', 'raw_response': reply.raw_body,
                'http_status': reply.http_status, 'recognized': None, 'p_true': None}


def collect(plan, output, transport, executable_sha, runtime_version):
    items, requests = verify_plan(plan)
    output.mkdir(parents=True, exist_ok=False)
    request_bytes = rp.dump_rows(requests)
    (output / 'requests.jsonl').write_bytes(request_bytes)
    run_manifest = {
        'plan_manifest_sha256': digest(plan / 'plan-manifest.json'),
        'source_truth_plan_sha256': SOURCE_SHA, 'requests_sha256': rp.sha(request_bytes),
        'weights_sha256': WEIGHTS['sha256'], 'model': MODEL,
        'runtime_archive_sha256': RUNTIME['sha256'], 'runtime_executable_sha256': executable_sha,
        'runtime_version': runtime_version, 'started_utc': utc_now(),
    }
    run_bytes = rp.canonical(run_manifest)
    (output / 'manifest.json').write_bytes(run_bytes)
    counts = Counter()
    start = time.monotonic()
    with (output / 'predictions.jsonl').open('xb') as f:
        for item, request in zip(items, requests):
            t = time.monotonic()
            reply = (Reply('not_attempted_deadline') if t - start >= DEADLINE
                     else transport(request['body']))
            row = parse(reply, item)
            row['elapsed_ms'] = round((time.monotonic() - t) * 1000)
            row['request_sha256'] = rp.sha(rp.canonical(request))
            row['manifest_sha256'] = rp.sha(run_bytes)
            f.write(rp.canonical(row))
            f.flush()
            os.fsync(f.fileno())
            counts[row['status']] += 1
    summary = {'model': MODEL, 'planned': MAX_CALLS, 'recorded': sum(counts.values()),
               'statuses': dict(counts), 'manifest_sha256': rp.sha(run_bytes),
               'predictions_sha256': digest(output / 'predictions.jsonl'),
               'completed_utc': utc_now()}
    (output / 'summary.json').write_bytes(rp.canonical(summary))
    print(json.dumps(summary, sort_keys=True), flush=True)


def run(plan, output, weights, archive):
    verify_stage(plan)
    require(not output.exists() and not output.resolve().is_relative_to(HERE), 'Result must be new and outside stage')
    verify_file(weights, WEIGHTS)
    verify_file(archive, RUNTIME)
    # Derive executable and all bundled libraries directly from the pinned archive.
    with tempfile.TemporaryDirectory(prefix='stronger-llama-') as tmp:
        with tarfile.open(archive, 'r:gz') as f:
            f.extractall(tmp, filter='data')
        binaries = [p for p in Path(tmp).rglob('llama-server') if p.is_file()]
        require(len(binaries) == 1, 'Expected one server executable')
        server = binaries[0]
        env = {'PATH': '/usr/bin:/bin', 'LD_LIBRARY_PATH': str(server.parent), 'LANG': 'C.UTF-8'}
        version = subprocess.run([str(server), '--version'], env=env, capture_output=True,
                                 timeout=15, check=True).stderr.decode(errors='replace').strip()
        require('13678' in version, 'Unexpected runtime version')
        # Refuse preexisting service at the dedicated port.
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', PORT))
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen([str(server), '--model', str(weights.resolve()), *SERVER_FLAGS],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
                for _ in range(90):
                    require(proc.poll() is None, 'Local server exited before readiness')
                    try:
                        with opener.open(f'http://127.0.0.1:{PORT}/health', timeout=2) as res:
                            if res.status == 200 and json.load(res).get('status') == 'ok':
                                break
                    except (OSError, ValueError):
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError('Local server did not become ready')
                print('Local verified server ready; starting frozen 20 claims', flush=True)
                collect(plan, output, HttpTransport('local', PORT, None, 120),
                        digest(server), version)
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                # Publication of raw server logs is not required. On preflight
                # failure preserve diagnostics locally, never as model results.
                if not output.exists():
                    log.seek(0)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    diag = output.parent / (output.name + '-preflight.log')
                    with diag.open('xb') as f:
                        shutil.copyfileobj(log, f)


def verify_results(plan, result):
    items, requests = verify_plan(plan)
    run_bytes = (result / 'manifest.json').read_bytes()
    r = rp.strict_json(run_bytes)
    p = (result / 'predictions.jsonl').read_bytes()
    rows = rp.read_rows(result / 'predictions.jsonl')
    sm = rp.strict_json((result / 'summary.json').read_text())
    require(r['plan_manifest_sha256'] == digest(plan / 'plan-manifest.json') and
            r['source_truth_plan_sha256'] == SOURCE_SHA and
            r['weights_sha256'] == WEIGHTS['sha256'] and r['model'] == MODEL and
            r['runtime_archive_sha256'] == RUNTIME['sha256'] and
            (result / 'requests.jsonl').read_bytes() == rp.dump_rows(requests) and
            r['requests_sha256'] == rp.sha(rp.dump_rows(requests)), 'Run manifest mismatch')
    require(len(rows) == sm['recorded'] == sm['planned'] == MAX_CALLS and sm['model'] == MODEL
            and sm['predictions_sha256'] == rp.sha(p) and sm['manifest_sha256'] == rp.sha(run_bytes)
            and sm['statuses'] == dict(Counter(x['status'] for x in rows)), 'Incomplete/corrupt journal')
    for item, request, row in zip(items, requests, rows):
        require(row['id'] == item['id'] and row['manifest_sha256'] == rp.sha(run_bytes)
                and row['request_sha256'] == rp.sha(rp.canonical(request)) and
                type(row['elapsed_ms']) is int and row['elapsed_ms'] >= 0,
                'Prediction binding mismatch')
        # Reparse HTTP results; non-HTTP errors retain their recorded status.
        typ = 'http_ok' if row['http_status'] == 200 else row['status']
        reply = Reply(typ, row['raw_response'], row['http_status'], row.get('error'))
        require(parse(reply, item) == {k:v for k,v in row.items()
                                      if k not in ('elapsed_ms', 'request_sha256', 'manifest_sha256')},
                'Stored row differs from independent parser')
    return {x['id']:x for x in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--source', type=Path, required=True)
    f.add_argument('--output', type=Path, required=True)
    s = sub.add_parser('stage')
    s.add_argument('--plan', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    e = sub.add_parser('run')
    e.add_argument('--weights', type=Path, required=True)
    e.add_argument('--server-archive', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--max-calls', type=int, required=True)
    e.add_argument('--execute', action='store_true')
    a = parser.parse_args()
    if a.command == 'freeze':
        freeze(a.source, a.output)
    elif a.command == 'stage':
        stage(a.plan, a.output)
    else:
        require(a.execute and a.max_calls == MAX_CALLS, 'Explicit exact call cap 20 required')
        run(HERE / 'plan', a.output, a.weights, a.server_archive)


if __name__ == '__main__':
    main()
