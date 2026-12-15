"""Check release assets and the holdout protocol lock against their recorded SHA-256 hashes.

Run from the repository root after unzipping the release assets:
    python tools/verify_artifacts.py
Exits with status 1 if any recorded hash does not match.
"""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(label, path, expected, bad):
    if not path.exists():
        print(f'MISSING  {label}: {path.relative_to(ROOT)}'); bad.append(label); return
    ok = sha(path) == expected
    if not ok:
        print(f'MISMATCH {label}: {path.relative_to(ROOT)}'); bad.append(label)
    return ok


bad = []

# 1. Frozen run: every file listed in its manifest.
run = ROOT/'hasil_eksperimen/penelitian_revisi_giga_v1'
if (run/'artifact_manifest.json').exists():
    entries = json.loads((run/'artifact_manifest.json').read_text())
    # Cross-validation checkpoints (fits/ other than *_final_*) are published separately.
    is_cv = lambda e: e['path'].startswith('fits/') and '_final_' not in e['path']
    cv_absent = [e for e in entries if is_cv(e) and not (run/e['path']).exists()]
    listed = [e for e in entries if e not in cv_absent]
    n = sum(bool(check('run', run/e['path'], e['sha256'], bad)) for e in listed)
    print(f'frozen run: {n}/{len(listed)} released files match the manifest; '
          f'{len(cv_absent)} cross-validation checkpoints not in this release')
else:
    print('frozen run: not unzipped, skipped')

# 2. Holdout protocol: lock -> protocol -> code and frozen inputs.
H = ROOT/'holdout_20261215'
lock = json.loads((H/'KUNCI_PROTOKOL.json').read_text())
check('protocol', H/'protokol_holdout.json', lock['protokol_holdout_json_sha256'], bad)
proto = json.loads((H/'protokol_holdout.json').read_text())
for name, digest in proto['code_sha256'].items():
    check('holdout code', H/name, digest, bad)
frozen = proto['frozen_inputs_sha256']
present = {p: d for p, d in frozen.items() if (ROOT/p).exists()}
n = sum(bool(check('frozen input', ROOT/p, d, bad)) for p, d in present.items())
print(f'holdout protocol locked {lock["locked_utc"]}: code checked, '
      f'{n}/{len(frozen)} frozen inputs match ({len(frozen) - len(present)} not present locally)')

print('OK' if not bad else f'FAILED: {len(bad)} problem(s)')
sys.exit(1 if bad else 0)
