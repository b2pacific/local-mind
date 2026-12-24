"""Every test file, a few at a time. This is what CI runs.

    python tests/run_all.py [-j N]

Each file makes and drops a database of its own name, so they do not meet. Needs
Postgres and Chromium, no model and no network. Prints the output of what failed.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = sorted([*HERE.glob("test_*.py"), *HERE.glob("smoke_*.py")])
ARGS = {"test_email_flow.py": ["--mock"]}       # otherwise it wants an embedding model
LIMIT_S = 300


def run(path):
    start = time.time()
    try:
        done = subprocess.run(
            [sys.executable, str(path)] + ARGS.get(path.name, []), cwd=str(HERE.parent),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=LIMIT_S, env=dict(os.environ, PYTHONUTF8="1"))
        code, out = done.returncode, done.stdout
    except subprocess.TimeoutExpired as e:
        code, out = "timeout", e.stdout or b""
    print("%-24s %-8s %3.0fs" % (path.name, "ok" if code == 0 else "FAILED",
                                 time.time() - start), flush=True)
    return path.name, code, out.decode("utf-8", "replace")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-j", type=int, default=4, help="how many at once (default: 4)")
    with ThreadPoolExecutor(max(1, p.parse_args().j)) as pool:
        failed = [r for r in pool.map(run, FILES) if r[1] != 0]
    for name, code, out in failed:
        print("\n===== %s (exit %s)\n%s" % (name, code, out))
    print("\n%d of %d file(s) passed" % (len(FILES) - len(failed), len(FILES)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
