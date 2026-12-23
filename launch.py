"""Set up and launch the dashboard; standard library only, no desktop automation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be in 1..65535')
    if sys.version_info < (3, 10):
        parser.exit(1, 'Python 3.10 or newer is required.\n')
    executable = BASE / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not executable.is_file():
        print('Creating local Python environment...', flush=True)
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(BASE/'.venv')], check=True)
    probe = subprocess.run([str(executable), '-c',
        'import numpy,pandas,scipy,sklearn,matplotlib,joblib,threadpoolctl,streamlit; '
        'from importlib.metadata import version; from packaging.requirements import Requirement; '
        'from pathlib import Path; '
        'reqs=[Requirement(s) for s in Path("requirements.txt").read_text().splitlines() if s.strip()]; '
        'assert all(r.specifier.contains(version(r.name)) for r in reqs)'], cwd=BASE, capture_output=True)
    if probe.returncode:
        print('Installing project dependencies...', flush=True)
        subprocess.run([str(executable), '-m', 'pip', 'install', '--disable-pip-version-check', '-r', str(BASE/'requirements.txt')], check=True)
    subprocess.run([str(executable), str(BASE/'src/prepare_demo.py'), '--if-needed'], cwd=BASE, check=True)
    if args.prepare_only:
        return
    print(f'Dashboard: http://localhost:{args.port}\nPress Ctrl+C to stop.', flush=True)
    subprocess.run([str(executable), '-m', 'streamlit', 'run', str(BASE/'src/app.py'),
        '--server.headless=true', '--server.address=127.0.0.1', f'--server.port={args.port}',
        '--browser.gatherUsageStats=false'], cwd=BASE, check=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nDashboard stopped.')
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f'Startup failed: {exc}', file=sys.stderr)
        raise SystemExit(1)
