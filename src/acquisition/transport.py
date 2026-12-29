"""Compatibility identity for :mod:`trex.runtime.transport`."""

import sys

from trex.runtime import transport as _canonical

sys.modules[__name__] = _canonical
