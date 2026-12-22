"""Host allocator hygiene and per-process accelerator batch memory ceiling.

Long TREX runs free large draw arrays between scenarios.  glibc otherwise
raises its mmap threshold to 32 MiB and retains those freed blocks in thread
arenas, so a process's resident memory stays at its transient peak.  Fixing
the threshold, bounding arenas and trimming between phases releases that
memory without touching any numerical array or draw budget.
"""

from __future__ import annotations

import ctypes
import gc
import os
from contextlib import contextmanager
from typing import Iterator

# glibc <malloc.h> constants; malloc_trim(0) returns released top-of-arena pages.
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
_M_ARENA_MAX = -8
_MMAP_THRESHOLD_BYTES = 128 * 1024
_TRIM_THRESHOLD_BYTES = 128 * 1024
_ARENA_MAX = 2
_BATCH_MEMORY_ENV = "TREX_JAX_BATCH_MEMORY_BYTES"
_HOST_BATCH_MEMORY_BYTES = 1 << 30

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


@contextmanager
def limit_host_batch_memory(limit_bytes: int = _HOST_BATCH_MEMORY_BYTES) -> Iterator[None]:
    """Cap the accelerator working-set budget when the caller has not chosen one.

    The JAX batch scheduler still uses immutable compiler-sized blocks; only the
    scheduler's draw chunk shrinks, which bounds host-side window buffers per
    evaluation while preserving every draw and its executable shape.
    """
    previous = os.environ.get(_BATCH_MEMORY_ENV)
    if previous is not None and previous.strip():
        yield
        return
    os.environ[_BATCH_MEMORY_ENV] = str(int(limit_bytes))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_BATCH_MEMORY_ENV, None)
        else:
            os.environ[_BATCH_MEMORY_ENV] = previous


__all__ = ["configure_host_allocator", "limit_host_batch_memory", "release_host_memory"]
