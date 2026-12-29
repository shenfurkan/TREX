"""Source-supported atmosphere photon light; historical reference APIs stay separate."""

from importlib import import_module

# The package's own modules import each other through this package, so it names
# their public parts without importing them until one is asked for.
_OWNERS = {
    "components": ("BandStellarLight", "ComponentLight", "StellarLight"),
    "extinction": ("ExtinctionCurve", "ExtinctionUnsupportedError"),
    "host_limb_darkening": ("LimbDarkeningUnavailableError", "resolve_host_ldc"),
    "interpolation": ("PhotonAtmosphereGrid", "UnsupportedAtmosphereError"),
    "passband": ("PhotonPassband", "integrate_photon_intensity"),
    "preparation": ("AtmospherePreparation", "prepare_atmospheres"),
    "release": ("acquire_phoenix_intensity", "read_phoenix_intensity"),
    "response": (
        "SpectralResponse", "ZeroPoint", "require_common_zero_point_system", "require_response_zero_point_edition",
    ),
    "support": ("population_atmosphere_demand",),
}

__all__ = [
    "AtmospherePreparation", "BandStellarLight", "ComponentLight",
    "ExtinctionCurve", "ExtinctionUnsupportedError", "LimbDarkeningUnavailableError",
    "PhotonAtmosphereGrid", "PhotonPassband", "SpectralResponse", "StellarLight",
    "UnsupportedAtmosphereError", "ZeroPoint", "acquire_phoenix_intensity",
    "integrate_photon_intensity", "read_phoenix_intensity",
    "population_atmosphere_demand", "prepare_atmospheres", "resolve_host_ldc",
    "require_common_zero_point_system", "require_response_zero_point_edition",
]


def __getattr__(name: str):
    for module, names in _OWNERS.items():
        if name in names:
            return getattr(import_module(f"{__name__}.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
