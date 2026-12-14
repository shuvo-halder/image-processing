"""Run every ``test_*.py`` file in the tests folder.

Usage::

    python tests/run_all.py

Each test file is executed in its own Python process so a failure in one
suite does not hide the others. Exits non-zero if any suite fails.
"""

import os
import subprocess
import sys
import time


def main():
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    files = sorted(
        name
        for name in os.listdir(tests_dir)
        if name.startswith("test_") and name.endswith(".py")
    )
    if not files:
        print("no test files found")
        return 1

    failures = []
    started_all = time.perf_counter()
    for name in files:
        path = os.path.join(tests_dir, name)
        started = time.perf_counter()
        result = subprocess.run(
            [sys.executable, path],
            cwd=os.path.dirname(tests_dir),
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - started
        if result.returncode == 0:
            last = (result.stdout.strip().splitlines() or ["ok"])[-1]
            print(f"PASS  {name:<24} {elapsed:5.2f}s  ({last})")
        else:
            failures.append(name)
            print(f"FAIL  {name:<24} {elapsed:5.2f}s")
            output = (result.stdout + result.stderr).strip()
            for line in output.splitlines()[-15:]:
                print(f"      {line}")

    total = time.perf_counter() - started_all
    print(
        f"\n{len(files) - len(failures)}/{len(files)} suites passed in {total:.2f}s"
    )
    if failures:
        print("failed:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
