"""Module entry point.

Scaffold placeholder. The eval runner CLI arrives in a later session; for now
this exists so the container image has something runnable to verify against.
"""

from regressor import __version__


def main() -> int:
    print(f"regressor {__version__} - scaffold only, no eval logic yet")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
