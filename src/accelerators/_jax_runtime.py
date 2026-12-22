"""Shared JAX setup for the TREX accelerator kernels."""

import os
from pathlib import Path
import sys

from trex.foundation.environment import read_environment
from trex.runtime.hardware import available_cpu_count, configure_jax_memory
from trex.runtime.jax_cuda_runtime import prepare_jax_cuda_libraries
from trex.runtime.logging import host_logger


JAX_COMPILATION_CACHE_ENVIRONMENT_VARIABLE: str = "JAX_COMPILATION_CACHE_DIR"
JAX_COMPILATION_CACHE_RELATIVE_PATH = Path("trex") / "jax-compile-cache"
HOST_DEVICE_FLAG = "--xla_force_host_platform_device_count"


def configure_jax_compilation_cache():
    """Point JAX's persistent compilation cache at a host directory once.

    An explicit ``JAX_COMPILATION_CACHE_DIR`` wins because a job may keep its
    cache on a volume that survives the session. An imported JAX is updated
    through its config; before import the environment variable is enough. An
    unwritable directory remains JAX's own warning, never a failed run.
    """
    configured = (os.environ.get(JAX_COMPILATION_CACHE_ENVIRONMENT_VARIABLE) or "").strip()
    if configured:
        directory = configured
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        directory = str(Path(base) / JAX_COMPILATION_CACHE_RELATIVE_PATH)
        os.environ[JAX_COMPILATION_CACHE_ENVIRONMENT_VARIABLE] = directory
    jax = sys.modules.get("jax")
    if jax is None:
        return directory
    try:
        jax.config.update("jax_compilation_cache_dir", directory)
    except (AttributeError, TypeError, ValueError):
        return None
    return directory


def configure_jax_host_devices() -> str:
    """Expose the process CPU allocation as JAX host devices before import.

    The existing device split can then shard draws across cores when no
    accelerator is admitted. An explicit ``XLA_FLAGS`` device count wins, and
    ``TREX_N_JOBS``/``EXONYM_N_JOBS`` bounds the host device count when a
    supervisor divides the machine.
    """
    existing = os.environ.get("XLA_FLAGS") or ""
    # XLA reads its flags once, when JAX starts its backends. After that a new
    # value changes nothing but the environment a host process records about
    # itself, so a library import leaves it alone.
    if "jax" in sys.modules:
        return existing
    if any(token.startswith(HOST_DEVICE_FLAG) for token in existing.split()):
        return existing
    override = read_environment("TREX_N_JOBS", "EXONYM_N_JOBS")
    if override is not None and override.strip():
        try:
            count = int(override.strip())
        except ValueError as exc:
            raise ValueError(
                "TREX_N_JOBS must be a positive integer, got {0!r}".format(override)
            ) from exc
        if count < 1:
            raise ValueError("TREX_N_JOBS must be a positive integer, got {0!r}".format(override))
    else:
        count = available_cpu_count()
    flags = existing.strip()
    flag = "{0}={1}".format(HOST_DEVICE_FLAG, max(1, int(count)))
    # Keep the host-device flag ahead of any unprefixed intra-op token a
    # supervisor appended; XLA stops parsing flags after such a token.
    os.environ["XLA_FLAGS"] = " ".join(part for part in (flag, flags) if part)
    return os.environ["XLA_FLAGS"]


# The Monte Carlo model precision is selected once per process because JAX
# compiles, device decisions and checkpoint identity must stay on one setting.
MONTE_CARLO_PRECISION_ENVIRONMENT_VARIABLE: str = "TREX_MC_PRECISION"
MONTE_CARLO_PRECISIONS = ("float64", "float32")
# The T4's FP64 rate is 1/32 of its FP32 rate; float32 models with float64
# reductions gave identical per-scenario evidence on TOI-181 b and halved the
# Monte Carlo phase. ``TREX_MC_PRECISION=float64`` keeps the full-precision reference.
DEFAULT_MONTE_CARLO_PRECISION: str = "float32"


def monte_carlo_precision() -> str:
    """Resolve the Monte Carlo model precision from ``TREX_MC_PRECISION``."""
    raw = read_environment(MONTE_CARLO_PRECISION_ENVIRONMENT_VARIABLE)
    if raw is None or not raw.strip():
        return DEFAULT_MONTE_CARLO_PRECISION
    value = raw.strip().lower()
    if value not in MONTE_CARLO_PRECISIONS:
        raise ValueError(
            "{0} must be one of {1}, got {2!r}".format(
                MONTE_CARLO_PRECISION_ENVIRONMENT_VARIABLE,
                ", ".join(MONTE_CARLO_PRECISIONS),
                raw,
            )
        )
    return value


MONTE_CARLO_PRECISION = monte_carlo_precision()

JAX_COMPILATION_CACHE_DIRECTORY = configure_jax_compilation_cache()
JAX_HOST_DEVICE_XLA_FLAGS = configure_jax_host_devices()
JAX_ALLOCATION_POLICY = configure_jax_memory()
JAX_SETUP_FAILURE = None
JAX_CUDA_LIBRARY_POLICY = {"preloaded": False, "reason": "CUDA library preparation has not completed"}

try:
    JAX_CUDA_LIBRARY_POLICY = prepare_jax_cuda_libraries()
    import jax as jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp  # noqa: F401 - shared runtime export

    try:
        from jaxoplanet.core.limb_dark import light_curve as core_limb_dark  # noqa: F401 - shared runtime export
    except ImportError:
        from jaxoplanet.light_curves.limb_dark import _limb_dark_light_curve as core_limb_dark  # noqa: F401 - shared runtime export
    HAS_JAX_TREX = True
except (ImportError, OSError, RuntimeError, AttributeError) as exc:
    HAS_JAX_TREX = False
    JAX_SETUP_FAILURE = {
        "error_type": type(exc).__name__,
        "reason": "JAX setup failed; CPU reference execution selected",
    }
    host_logger("trex").warning(
        JAX_SETUP_FAILURE["reason"], exc_info=True,
        extra={"event": "trex.hardware.fallback", "error_type": type(exc).__name__},
    )
