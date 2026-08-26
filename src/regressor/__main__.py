"""Module entry point.

Still a placeholder: the feature under test exists, but the eval runner CLI
that drives it over the golden set arrives in a later session. For now this
exists so the container image has something runnable to verify against.
"""

from regressor import __version__


def main() -> int:
    print(f"regressor {__version__} - classifier implemented, no eval runner yet")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
