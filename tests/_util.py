"""Tiny test runner shared by the plain-assert test files.

Works both with ``python tests/test_x.py`` and with pytest (all functions
are named ``test_*`` and take no arguments).
"""


def run_tests(namespace):
    tests = [
        value
        for name, value in sorted(namespace.items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\nall {len(tests)} checks passed")
    return 0
