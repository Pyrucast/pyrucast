"""The evolving state of a step-by-step computation.

What the loop carries from one step to the next — the converged solution,
the behaviour state, the iteration operator while it stays valid, what the
next step's predictor needs — gathered in one mutable ``State``.
"""

from dataclasses import dataclass, field, replace

from .. import element_field, mesh
from .._pyrucast import NodeField
from .materials import materials_at

__all__ = ["State", "carried_behaviour", "carried_state", "initial_state"]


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
    # Whether the LU succeeded where the factorization the matrix calls for was
    # refused: it does every solve of that physics from then on.
    mechanics_lu: bool = False
    heat_lu: bool = False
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
    """The state the computation starts from.

    ``data["initial"]`` may give ``time``, the instant of this state — the first
    of ``times`` otherwise —, ``displacement``, ``behaviour`` (stresses and
    internal variables), ``temperature``, ``velocity`` and ``acceleration``: a
    record of ``results`` holds them all, and resumes its computation. What is
    not given starts at rest: zero displacement and motion, the
    laws' rest state (``element_field.initial_state``), and, with a thermal
    model, a uniform temperature equal to ``t_ref`` (the stress-free
    temperature). Without one there is no computed temperature: a prescribed
    one is read from ``variables`` at each instant. The heat laws start from
    their rest state too: every step then hands each law the state it starts
    from.
    """
    initial = data.get("initial", {})
    t0 = float(initial.get("time", options.times[0]))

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
    return state


def carried_behaviour(behaviour, domain, materials):
    """The laws' state ``behaviour`` on the laws of ``domain``: cell by cell,
    each component it holds; at rest where it holds none (a law or an exchange
    just added)."""
    rest = element_field.initial_state(domain, materials)
    held = element_field.restrict_like(behaviour * 0.0 + 1.0, rest)
    return rest * (1.0 - held) + element_field.restrict_like(behaviour, rest)


def carried_state(state, problem):
    """``state`` on ``problem``, the one described after a hook has replaced an
    entry of ``data``.

    The displacement, the temperature and the multipliers are kept as they are:
    the operators read what they need by node, a constraint just added starting
    from a zero multiplier. The laws' state is carried by
    ``carried_behaviour``. The operator and the predictor belong to the problem
    before: they start over. Refuses a physics and nodes the computation did
    not have: they have no state to go on from.
    """
    for physics, domain, reached in (
        ("mechanical", problem.mechanics_domain, state.solution),
        ("thermal", problem.heat_domain, state.temperature),
    ):
        if domain is None:
            continue
        if reached is None:
            raise ValueError(
                f"step_by_step: a hook adds a {physics} model to a computation that had "
                "none — give it from the start"
            )
        nodes = mesh.consolidate(mesh.to_poi1(domain.fespace().mesh()))
        added = mesh.difference(nodes, mesh.to_poi1(reached.support())).cell_count
        if added > 0:
            raise ValueError(
                f"step_by_step: a hook adds {added} nodes to the {physics} model, which "
                "have no state to go on from — a model may only lose nodes"
            )
    materials = materials_at(problem, state.temperature, state.time)
    state = replace(
        state, materials=materials, operator=None, mass=None, nonlinear_forces=None
    )
    if problem.mechanics_domain is not None:
        state.behaviour = carried_behaviour(
            state.behaviour, problem.mechanics_domain, materials
        )
    if problem.heat_domain is not None:
        state.heat_behaviour = carried_behaviour(
            state.heat_behaviour, problem.heat_domain, materials
        )
    return state
