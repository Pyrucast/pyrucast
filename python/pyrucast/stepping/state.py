"""The evolving state of a step-by-step computation.

What the loop carries from one step to the next — the converged solution,
the behaviour state, the iteration operator while it stays valid, what the
next step's predictor needs — gathered in one mutable ``State``.
"""

from dataclasses import dataclass

from .. import element_field, solver
from .._pyrucast import NodeField
from .materials import materials_at

__all__ = ["State", "carried_behaviour", "initial_state", "solve_system"]


@dataclass
class State:
    """Everything the next step starts from.

    ``solution`` is the full mechanical unknown — displacement **and** the
    constraints' multipliers, in total;
    ``behaviour`` the converged output of the laws (stresses, internal
    variables, strains), the laws' rest state before the first step;
    ``temperature`` likewise for the heat problem, with the previous one kept
    for a three-level scheme, and ``heat_behaviour`` the heat laws' state.
    """

    time: float
    materials: object
    solution: object | None = None
    behaviour: object | None = None
    temperature: object | None = None
    temperature_before: object | None = None
    velocity: object | None = None
    acceleration: object | None = None
    # Cᵀλ of the mechanics, the opposite of the mechanical reactions, at the
    # last converged step.
    constraint_forces: object | None = None
    # Cᵀλ of the heat, the opposite of the thermal reactions.
    heat_constraint_forces: object | None = None
    heat_behaviour: object | None = None
    # The iteration operator, kept while it stays valid: the
    # materials it was built from and, in dynamics, the time step.
    operator: object | None = None
    operator_key: tuple = (None, None)
    # The physics, ``"mechanics"`` or ``"heat"``, solved by the LU: it succeeded
    # where the factorization their matrix calls for was refused.
    lu_physics: frozenset = frozenset()
    mass: object | None = None
    mass_materials: object | None = None
    # What the next step's predictor reads.
    nonlinear_forces: object | None = None
    load_increment: object | None = None
    first_correction: object | None = None
    final_residual: object | None = None
    dt_before: float = 0.0
    substeps_before: int = 0
    converged: bool = True
    failed_before: bool = False
    iterations: int = 0
    accelerations: int = 0
    # Automatic control: the fraction of the step's load applied.
    load_fraction: float = 1.0
    # Indirect control: the load multiplier reached.
    load_multiplier: float = 0.0
    replays: int = 0


def solve_system(state, operator, rhs, physics):
    """The solution of ``operator · x = rhs``, a system of ``physics``
    (``"mechanics"`` or ``"heat"``): by ``ldlt`` or ``ldmt``, as the matrix is
    symmetric or not. When that factorization is refused, by the LU, which then
    does every later solve of the same physics."""
    if physics in state.lu_physics:
        return solver.solve(operator, rhs)
    try:
        return solver.solve(
            operator, rhs, method="ldlt" if operator.symmetric else "ldmt"
        )
    except RuntimeError:
        solution = solver.solve(operator, rhs)
        state.lu_physics |= {physics}
        return solution


def initial_state(data, problem, options):
    """The state the computation starts from.

    ``data["initial"]`` may give ``time``, the instant of this state (the first
    of ``times`` otherwise), ``displacement``, ``behaviour`` (stresses and
    internal variables), ``temperature``, ``velocity``, ``acceleration`` and
    ``load_multiplier``: a record of ``results`` holds them all, and resumes its
    computation. It holds neither the temperature before its own nor the length
    of its step: Dupont's scheme and ``adaptive_step`` start as in a first step.

    What is not given starts at rest: zero displacement, motion and multiplier,
    the laws' rest state (``element_field.initial_state``), and, with a thermal
    model, a uniform temperature equal to ``t_ref`` (the stress-free
    temperature). Without one there is no computed temperature: a prescribed
    one is read from ``variables`` at each instant. The heat laws start from
    their rest state too: every step then hands each law the state it starts
    from.
    """
    initial = data.get("initial", {})
    t0 = options.start

    if problem.heat is not None:
        temperature = initial.get("temperature")
        if temperature is None:
            temperature = NodeField(
                problem.heat_domain.fespace().mesh().deduplicate(),
                [("T", options.t_ref)],
            )
    else:
        temperature = None

    state = State(time=t0, materials=materials_at(problem, temperature, t0))
    state.temperature = temperature
    state.load_multiplier = float(initial.get("load_multiplier", 0.0))
    if problem.heat is not None:
        state.heat_behaviour = element_field.initial_state(
            problem.heat_domain, state.materials
        )

    if problem.mechanics is not None:
        mesh = problem.fespace.mesh().deduplicate()
        names = problem.displacement_names
        at_rest = lambda key: (
            initial[key] if initial.get(key) is not None else NodeField(mesh, names)
        )
        state.solution = at_rest("displacement")
        if initial.get("behaviour") is None:
            state.behaviour = element_field.initial_state(
                problem.mechanics_domain, state.materials
            )
        else:
            state.behaviour = carried_behaviour(
                initial["behaviour"], problem.mechanics_domain, state.materials
            )
        if options.dynamics:
            state.velocity = at_rest("velocity")
            state.acceleration = at_rest("acceleration")
    return state


def carried_behaviour(behaviour, domain, materials):
    """The laws' state ``behaviour`` on the laws of ``domain``: cell by cell,
    each component it holds; at rest where it holds none (a law or an exchange
    just added). Refuses to leave the state of a cell behind and to start a law
    at rest there, on other Gauss points."""
    rest = element_field.initial_state(domain, materials)
    # Of the cells both have, those where each is alone on its Gauss points.
    lost, new = (
        own.support().restrict(other.support().mesh()).mesh().cell_count
        - own.restrict(other.support()).support().mesh().cell_count
        for own, other in ((behaviour, rest), (rest, behaviour))
    )
    if lost > 0 and new > 0:
        raise ValueError(
            "step_by_step: cells have another interpolation or quadrature than the "
            "state they start from, which cannot follow — keep those they had"
        )
    held = element_field.restrict_like(behaviour * 0.0 + 1.0, rest)
    return rest * (1.0 - held) + element_field.restrict_like(behaviour, rest)
