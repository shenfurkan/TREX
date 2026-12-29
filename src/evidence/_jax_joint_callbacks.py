"""Route a joint scenario to the device twin that covers it, or to none."""

from trex.accelerators import _jax_models as models
from trex.evidence._jax_joint_unit_integrand import JointEclipsingPairUnitIntegrand, JointPlanetUnitIntegrand


class _JointCallback:
    """Picklable boundary from the scalar integrand to its device joint twin."""

    def __init__(self, reference, factory):
        self.reference = reference
        self.factory = factory

    def __call__(self, *, device):
        return self.factory(self.reference, device=device)


def joint_planet_callback(reference):
    """Device factory for a supported joint TP scenario, or ``None``.

    The fixed-host family uses the twin in this module; the unresolved
    population slots (diluting ``PTP``/``DTP``, hosted ``STP``/``BTP``) use
    the population twin. Characterized-host configurations keep the scalar
    joint integrand, so the caller neither reuses a single-band callback nor
    fabricates a band flux.
    """
    joint = getattr(reference, "joint_observations", None)
    if joint is None:
        raise ValueError("joint callback requested for a scenario without joint observations")
    if not models.HAS_JAX_TREX or not models.jax.config.jax_enable_x64:
        return None
    population = reference.population
    if population is None and not getattr(reference, "hosted", False):
        return _JointCallback(reference, JointPlanetUnitIntegrand)
    from functools import partial

    from trex.evidence.nested_population import _BoundCompanionPopulation
    from trex.evidence.nested_background_population import _BackgroundStarPopulation

    if isinstance(population, _BoundCompanionPopulation):
        from trex.evidence._jax_joint_population_integrand import (
            JointBoundPopulationUnitIntegrand,
        )

        return _JointCallback(reference, partial(JointBoundPopulationUnitIntegrand, planet=True))
    if isinstance(population, _BackgroundStarPopulation):
        from trex.evidence._jax_joint_background_integrand import JointBackgroundPopulationUnitIntegrand

        return _JointCallback(
            reference, partial(JointBackgroundPopulationUnitIntegrand, planet=True))
    return None


def joint_eclipsing_pair_callback(reference):
    """Device factory for a supported joint EB scenario, or ``None``.

    The same routing rule as :func:`joint_planet_callback`: the fixed-host
    family uses the twin in this module, the unresolved population slots
    (diluting ``PEB``/``PEBx2P``/``DEB``/``DEBx2P``, hosted
    ``SEB``/``SEBx2P``/``BEB``/``BEBx2P``) use the population twin, and
    characterized hosts keep the scalar joint integrand.
    """
    joint = getattr(reference, "joint_observations", None)
    if joint is None:
        raise ValueError("joint callback requested for a scenario without joint observations")
    if not models.HAS_JAX_TREX or not models.jax.config.jax_enable_x64:
        return None
    population = reference.population
    if population is None and not getattr(reference, "hosted", False):
        return _JointCallback(reference, JointEclipsingPairUnitIntegrand)
    from functools import partial

    from trex.evidence.nested_population import _BoundCompanionPopulation
    from trex.evidence.nested_background_population import _BackgroundStarPopulation

    if isinstance(population, _BoundCompanionPopulation):
        from trex.evidence._jax_joint_population_integrand import (
            JointBoundPopulationUnitIntegrand,
        )

        return _JointCallback(reference, partial(JointBoundPopulationUnitIntegrand, planet=False))
    if isinstance(population, _BackgroundStarPopulation):
        from trex.evidence._jax_joint_background_integrand import JointBackgroundPopulationUnitIntegrand

        return _JointCallback(
            reference, partial(JointBackgroundPopulationUnitIntegrand, planet=False))
    return None
