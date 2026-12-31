"""The lowest mass ratio whose secondary is still a star."""

import numpy as np

from trex.foundation._validation import real_array, real_scalar

# Moe & Di Stefano (2017), ApJS 230, 15, DOI 10.3847/1538-4365/aa6fb6, §2 Eq. 2: lowest
# mass ratio of the solar-type law, a 0.1 Msun secondary beside a 1 Msun primary.
MOE2017_Q_BREAK_LOW = 0.1

# The stellar-grid secondary needs M2>=0.1 Msun; M1=0.1 has zero-width support.
MOE2017_Q_DOMAIN_MINIMUM_PRIMARY_MASS_SOLAR = np.nextafter(MOE2017_Q_BREAK_LOW, np.inf)

# A correctly rounded secondary-mass product needs at most one ULP lift;
# the larger bound guards the floor-adjustment loop, not physical support.
_MASS_RATIO_FLOOR_MAX_ULP_STEPS = 8


# Lowest stellar mass of the Winters et al. (2019) companion survey, the bound-companion law's limit too.
ECLIPSING_SECONDARY_MASS_MINIMUM_SOLAR = 0.075

# Triaud et al. (2017), A&A 608, A129, DOI 10.1051/0004-6361/201730993, table of orbital parameters:
# F/G/K primaries (0.81-1.86 Msun) with transit-like eclipses. Three companions lie between
# the two floors below, against 19 expected from the 57 between the upper floor and q = 0.2
# and the q**0.3 law. The 68 % Poisson range of the three is 0.07 to 0.31.
RARE_COMPANION_FACTOR = 3.0 / 19.0
# shortcut: the deficit is measured for F/G/K primaries only; lighter ones keep the 0.1 Msun floor
# until a survey measures companions of 0.075-0.1 Msun around M dwarfs.
RARE_COMPANION_PRIMARY_MASS_MINIMUM_SOLAR = 0.6


def _stellar_mass_ratio_floor(primary_mass_solar: float) -> float:
    """Smallest mass ratio whose secondary is still a star.

    ``MOE2017_Q_BREAK_LOW`` is the mass-ratio break Moe & Di Stefano quote for a
    solar-mass primary, i.e. a secondary at the hydrogen-burning boundary.  For
    a lighter primary the same absolute secondary mass is a larger ratio, so the
    support floor rises accordingly -- the reference implementation's
    "prevent M_comp < 0.1 solar masses" condition.
    """
    mass = real_scalar(primary_mass_solar, "primary mass", positive=True)
    return float(_stellar_mass_ratio_floors(np.array([mass]))[0])


def _stellar_mass_ratio_floors(primary_mass_solar: np.ndarray) -> np.ndarray:
    """Per-primary mass-ratio floors whose secondaries stay on the stellar floor.

    NUMERICAL_GUARD: in binary64 ``(MOE2017_Q_BREAK_LOW / M) * M`` falls one ulp
    short of ``MOE2017_Q_BREAK_LOW`` for a fraction of primary masses, so a draw
    at the floor would yield a secondary a hair below the hydrogen-burning
    boundary and outside the stellar mass-radius relation's domain. The floor is
    therefore raised to the smallest representable ratio whose product with the
    primary mass is not below that boundary. The ratios skipped are those whose
    exact secondary mass is below the boundary, so no supported draw is removed;
    because rounded multiplication is monotone, every ratio at or above the
    returned floor yields a secondary mass at or above the boundary.
    """
    masses = real_array(primary_mass_solar, "primary masses")
    if np.any(masses <= 0):
        raise ValueError("primary masses must be positive")
    with np.errstate(over="ignore", divide="ignore"):
        floors = np.where(masses >= 1.0, MOE2017_Q_BREAK_LOW, MOE2017_Q_BREAK_LOW / masses)
    return _lifted_floors(floors, masses, MOE2017_Q_BREAK_LOW)


def eclipsing_mass_ratio_floors(primary_mass_solar: np.ndarray) -> np.ndarray:
    """Per-primary mass-ratio floors of an eclipsing pair.

    From 0.6 Msun up the secondary reaches the hydrogen-burning limit; its rarity below
    ``rare_companion_edge`` is part of the mass-ratio law. Lighter primaries keep
    ``_stellar_mass_ratio_floors``.
    """
    floors = _stellar_mass_ratio_floors(primary_mass_solar)
    masses = real_array(primary_mass_solar, "primary masses")
    lower = ECLIPSING_SECONDARY_MASS_MINIMUM_SOLAR / np.maximum(masses, RARE_COMPANION_PRIMARY_MASS_MINIMUM_SOLAR)
    solar = masses >= RARE_COMPANION_PRIMARY_MASS_MINIMUM_SOLAR
    lower = _lifted_floors(lower, np.maximum(masses, RARE_COMPANION_PRIMARY_MASS_MINIMUM_SOLAR),
                           ECLIPSING_SECONDARY_MASS_MINIMUM_SOLAR)
    return np.where(solar, lower, floors)


def rare_companion_edge(floors, array_module=np):
    """Mass ratio below which an eclipsing secondary is rare; the floor itself where none is.

    ``floors`` come from ``eclipsing_mass_ratio_floors``: only primaries from 0.6 Msun up reach
    below 0.075/0.6, so the floor alone recovers ``max(0.1, 0.1 Msun / M1)``.
    """
    ratio = MOE2017_Q_BREAK_LOW / ECLIPSING_SECONDARY_MASS_MINIMUM_SOLAR
    reach = ECLIPSING_SECONDARY_MASS_MINIMUM_SOLAR / RARE_COMPANION_PRIMARY_MASS_MINIMUM_SOLAR
    return array_module.where(floors <= reach * (1.0 + 1e-12),
                              array_module.maximum(MOE2017_Q_BREAK_LOW, floors * ratio), floors)


def _lifted_floors(floors, masses, minimum_mass_solar):
    """Raise each floor by the few ULPs that keep its secondary at or above the minimum mass."""
    if not np.isfinite(floors).all():
        raise ValueError("mass-ratio floor cannot represent the stellar secondary-mass boundary")
    # The shortfall is at most an ulp of the boundary, so a few increments of
    # the ratio suffice; the bound only guards the loop.
    for _ in range(_MASS_RATIO_FLOOR_MAX_ULP_STEPS):
        short = floors * masses < minimum_mass_solar
        if not np.any(short):
            return floors
        floors = np.where(short, np.nextafter(floors, np.inf), floors)
    raise ValueError("mass-ratio floor cannot represent the stellar secondary-mass boundary")


# Public support planners use the same ULP-safe floor as the sampling kernels.
stellar_mass_ratio_floor = _stellar_mass_ratio_floor
stellar_mass_ratio_floors = _stellar_mass_ratio_floors
