"""Portable TREX conditional false-positive calculations.

``trex.scene.TargetScene`` and ``trex.engine.run_trex_vetting`` own the inference
contract. ``trex.target.target`` adds evidence-bound TESS
acquisition, probability-table and representative-fit compatibility. This is
not numerical equivalence to the official TRICERATOPS population model or planet
validation. Importing this namespace performs no device/network work.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("trex")
except PackageNotFoundError:  # a source tree imported without installed metadata
    __version__ = "0+unknown"
