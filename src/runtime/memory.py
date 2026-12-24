"""Host allocator hygiene.

Long TREX runs free large draw arrays between scenarios.  glibc otherwise
raises its mmap threshold to 32 MiB and retains those freed blocks in thread
arenas, so a process's resident memory stays at its transient peak.  Fixing
the threshold, bounding arenas and trimming between phases releases that
memory without touching any numerical array or draw budget.
"""

from __future__ import annotations

import ctypes
import gc

# glibc <malloc.h> constants; malloc_trim(0) returns released top-of-arena pages.
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
_M_ARENA_MAX = -8
_MMAP_THRESHOLD_BYTES = 128 * 1024
_TRIM_THRESHOLD_BYTES = 128 * 1024
_ARENA_MAX = 2

_libc_loaded = False
_libc = None


def _glibc():
    global _libc_loaded, _libc
    if not _libc_loaded:
        _libc_loaded = True
        try:
            libc = ctypes.CDLL(None)
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
            libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
            libc.mallopt.restype = ctypes.c_int
        except (AttributeError, OSError):
            libc = None
        _libc = libc
    return _libc


def configure_host_allocator() -> None:
    """Bound glibc retention for large NumPy draw buffers.

    Idempotent; non-glibc platforms are left unchanged.
    """
    libc = _glibc()
    if libc is None:
        return
    libc.mallopt(_M_MMAP_THRESHOLD, _MMAP_THRESHOLD_BYTES)
    libc.mallopt(_M_TRIM_THRESHOLD, _TRIM_THRESHOLD_BYTES)
    libc.mallopt(_M_ARENA_MAX, _ARENA_MAX)


def release_host_memory(*, collect: bool = False) -> None:
    """Return freed arena pages to the OS; optionally collect unreachable Python cycles."""
    if collect:
        gc.collect()
    libc = _glibc()
    if libc is not None:
        libc.malloc_trim(0)


__all__ = ["configure_host_allocator", "release_host_memory"]
