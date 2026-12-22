"""Compatibility identity for :mod:`trex.app.toi`."""

import sys

from trex.app import toi as _canonical

if __name__ == "__main__":
    from trex.runtime.logging import standalone_cli

    raise SystemExit(standalone_cli("trex.app.toi"))
else:
    sys.modules[__name__] = _canonical
