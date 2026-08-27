"""Module entry point.

Delegates to `regressor.cli`. Invoked with no arguments it prints status and
exits 0, which is what the container smoke check in CI relies on.
"""

import sys

from regressor.cli import main

if __name__ == "__main__":
    sys.exit(main())
