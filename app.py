"""Backward-compatible entry point.

The real CLI lives in :mod:`improc.cli`, so it can also be installed as a
console script (``improc ...``). Running ``python app.py ...`` still works.
"""

from improc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
