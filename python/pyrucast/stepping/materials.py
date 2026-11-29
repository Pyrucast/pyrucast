"""Materials at a given instant and state."""

from .. import element_field
from .._pyrucast import ElementField

__all__ = ["gauss_variables", "materials_at"]


def gauss_variables(problem, temperature, t):
    """What the material laws read, at the Gauss points of every model that
    carries a behaviour (``problem.behaviour_fespace``): the time ``t``, the
    temperature a thermal model computed (``temperature``, at the nodes) and
    the prescribed ``variables`` at ``t`` — each law reads its own by name."""
    fespace = problem.behaviour_fespace
    variables = ElementField(fespace, [("t", t)])
    if temperature is not None:
        variables = variables | element_field.interp_to_gauss(
            temperature.filter_components(["T"]), fespace
        )
    given = problem.variables_at(t)
    if given is not None:
        variables = variables | given
    return element_field.consolidate(variables)


def materials_at(problem, temperature, t):
    """The materials at time ``t`` and temperature ``temperature``.

    The constant part, without what the laws give, was built once by
    ``describe_problem`` and is read here at ``t``. When the problem has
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
