"""Materials at a given instant and state."""

from .. import element_field
from .._pyrucast import ElementField

__all__ = ["gauss_temperature", "gauss_variables", "materials_at"]


def gauss_temperature(problem, temperature, t):
    """The temperature at the Gauss points of ``problem.fespace`` at ``t``: the
    one a thermal model computed (``temperature``, at the nodes, brought to the
    Gauss points), else the ``T`` of the prescribed ``variables``, else
    ``None``."""
    if temperature is not None:
        return element_field.interp_to_gauss(
            temperature.filter_components(["T"]), problem.fespace
        )
    given = problem.variables_at(t)
    if given is not None and "T" in given.components():
        return given.filter_components(["T"])
    return None


def gauss_variables(problem, temperature, t):
    """What the material laws read, at the Gauss points of ``problem.fespace``:
    the time ``t``, the temperature a thermal model computed (``temperature``,
    at the nodes) and the prescribed ``variables`` at ``t`` — each law reads
    its own by name."""
    variables = ElementField(problem.fespace, [("t", t)])
    if temperature is not None:
        variables = variables | element_field.interp_to_gauss(
            temperature.filter_components(["T"]), problem.fespace
        )
    given = problem.variables_at(t)
    if given is not None:
        variables = variables | given
    return element_field.consolidate(variables)


def materials_at(problem, temperature, t):
    """The materials at time ``t`` and temperature ``temperature``.

    The constant part — a field, or an ``Evolution`` of fields read at ``t`` —
    was built once, without what the laws give. When the problem has
    ``material_laws`` — scalar curves such as ``E(T)``, ``sigma_y(T, phi)`` or
    ``E(t)``, each on its support — they are applied like ``cos`` to
    ``gauss_variables``, and their zones join the constant part: on its
    support, a law gives its component in place of the constant.
    """
    base = problem.base_materials_at(t)
    if problem.laws is None:
        return base
    varied = problem.laws.interpolate_element_field(
        gauss_variables(problem, temperature, t)
    )
    return element_field.consolidate(base | varied)
