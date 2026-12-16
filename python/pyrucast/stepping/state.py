"""The evolving state of a step-by-step computation.

What the loop carries from one step to the next — the converged solution,
the behaviour state, the iteration operator while it stays valid, what the
next step's predictor needs — gathered in one mutable ``State``.
"""

from dataclasses import dataclass, field

from .. import element_field
from .._pyrucast import NodeField
from .materials import materials_at

__all__ = ["State", "initial_state"]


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
    # How each physics solves: the relations eliminated and the rest factorized
    # by Cholesky, until a solve refuses it; the LU with multipliers from then
    # on (`fields.solve`).
    mechanics_method: str = "cholesky"
    mechanics_relations: str = "eliminate"
    heat_method: str = "cholesky"
    heat_relations: str = "eliminate"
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
    # Automatic control: the fraction of the step's load applied (AUTOCOEF).
    load_fraction: float = 1.0
    # Indirect control: the load multiplier reached.
    load_multiplier: float = 0.0
    replays: int = 0
    log: list = field(default_factory=list)


def initial_state(data, problem, options):
    """The state at the first instant.

    ``data["initial"]`` may give ``displacement``, ``behaviour`` (stresses and
    internal variables), ``temperature``, ``velocity`` and ``acceleration``;
    what it does not give starts at rest: zero displacement and motion, the
    laws' rest state (``element_field.initial_state``), and, with a thermal
    model, a uniform temperature equal to ``t_ref`` (the stress-free
    temperature). Without one there is no computed temperature: a prescribed
    one is read from ``variables`` at each instant. The heat laws start from
    their rest state too: every step then hands each law the state it starts
    from.
    """
    initial = data.get("initial", {})
    t0 = options.times[0]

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
        state.behaviour = initial.get("behaviour")
        if state.behaviour is None:
            state.behaviour = element_field.initial_state(
                problem.mechanics_domain, state.materials
            )
        if options.dynamics:
            state.velocity = at_rest("velocity")
            state.acceleration = at_rest("acceleration")
        # With contact, the active-set loop factorizes by LU whatever is asked:
        # eliminating the other relations would only cost.
        if len(problem.mechanics.filter("contact")) > 0:
            state.mechanics_method = "lu"
            state.mechanics_relations = "lagrange"
    return state
