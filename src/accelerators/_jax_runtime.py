"""Shared JAX setup for the TREX accelerator kernels."""

from trex.foundation.environment import read_environment
from trex.runtime.hardware import configure_jax_memory
from trex.runtime.jax_cuda_runtime import prepare_jax_cuda_libraries
from trex.runtime.logging import host_logger


# The Monte Carlo model precision is selected once per process because JAX
# compiles, device decisions and checkpoint identity must stay on one setting.
MONTE_CARLO_PRECISION_ENVIRONMENT_VARIABLE: str = "TREX_MC_PRECISION"
MONTE_CARLO_PRECISIONS = ("float64", "float32")
DEFAULT_MONTE_CARLO_PRECISION: str = "float64"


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
