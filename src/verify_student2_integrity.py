"""Final automated evidence: original hashes, dependencies, compilation and tests."""
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from student2_common import ROOT, TABLES, sha256, save_json


def main():
    original = json.loads((TABLES / 'student1_reproducibility.json').read_text())
    changed = [name for name, digest in original['original_file_sha256'].items()
               if sha256(ROOT / name) != digest]
    data_changes = [name for name, digest in original['data_sha256'].items()
                    if sha256(ROOT / name) != digest]
    pins = [line.split('==') for line in (ROOT / 'requirements.txt').read_text().splitlines() if line.strip()]
    mismatches = [name for name, version in pins if importlib.metadata.version(name) != version]
    runs = []
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1')
    for arguments in (['-m', 'pip', 'check'], ['-m', 'compileall', '-q', 'src', 'experiments', 'app'],
                       ['-m', 'pytest', 'tests', '-v']):
        result = subprocess.run([sys.executable, *arguments], cwd=ROOT, env=env,
                                 capture_output=True, text=True)
        runs.append({'arguments': arguments, 'exit_code': result.returncode,
                     'stdout': result.stdout, 'stderr': result.stderr})
    test_output = runs[-1]['stdout']
    counts = re.search(r'(\d+) passed', test_output)
    report = {'python': platform.python_version(), 'original_files_checked': len(original['original_file_sha256']),
              'changed_original_files': changed, 'changed_data_files': data_changes,
              'pinned_packages_checked': len(pins), 'pin_mismatches': mismatches,
              'test_count': int(counts[1]) if counts else 0, 'runs': runs,
              'working_environment_314_preserved': (ROOT / '.venv/Scripts/python.exe').exists()}
    save_json('student2_quality_assurance.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'runs'}, indent=2))
    for result in runs:
        print(result['stdout'][-3000:], result['stderr'][-1000:])
    assert not changed and not data_changes and not mismatches
    assert all(row['exit_code'] == 0 for row in runs) and report['test_count'] >= 28


if __name__ == '__main__':
    main()
