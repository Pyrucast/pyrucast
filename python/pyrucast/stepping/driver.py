"""The loop over time."""

import math
from dataclasses import replace

from .. import mesh, node_field
from .heat import heat_step, heat_step_dupont, heat_step_linear
from .materials import materials_at
from .mechanics import mechanical_step
from .options import resolve_options
from .problem import ENTRIES, describe_problem
from .results import store_step
from .state import carried_behaviour, initial_state
from .time_step import adjust_time_step

__all__ = ["step_by_step"]

_HEAT = {"nonlinear": heat_step, "linear": heat_step_linear, "dupont": heat_step_dupont}


def _call_hook(name, data, state, options, *outcome):
    """Call what the user gave as the hook ``name``, one of the three
    ``after_*``, and put in ``data`` the entries it returns."""
    changes = options.hook(name)(data, state, *outcome)
    if changes is None:
        return
    if not isinstance(changes, dict) or not changes.keys() <= set(ENTRIES):
        raise ValueError(
            f"step_by_step: the hook `{name}` returned {changes!r} — expected None, or a "
            f"dict of the entries to replace, among {', '.join(ENTRIES)}"
        )
    data.update(changes)


def _is_current(problem, data):
    """Whether ``data`` still holds the entries ``problem`` was read from: the
    same objects."""
    return all(data.get(key) is entry for key, entry in problem.entries.items())


def _current(data, problem, state, start, options):
    """The problem ``data`` holds and the state on it: the two given, unless a
    hook has replaced an entry since.

    The state is then taken from ``start``, that of the start of the step: cells
    taken out in one pass and put back in the next one find theirs again. The
    displacement, the temperature and the multipliers are kept as they are: the
    operators read what they need by node, a constraint just added starting from
    a zero multiplier. The laws' state is carried by ``carried_behaviour``. The
    operator and the predictor belong to the problem before: they start over.
    Refuses a physics added or taken away, and nodes the computation did not
    have: they have no state to go on from.
    """
    if _is_current(problem, data):
        return problem, state
    problem = describe_problem(data, replace(options, start=start.time))
    for physics, domain, reached in (
        ("mechanical", problem.mechanics_domain, start.solution),
        ("thermal", problem.heat_domain, start.temperature),
    ):
        if (domain is None) != (reached is None):
            change = "takes away the" if domain is None else "adds a"
            raise ValueError(
                f"step_by_step: a hook {change} {physics} model — a computation keeps "
                "the physics it starts with"
            )
        if domain is None:
            continue
        nodes = mesh.consolidate(mesh.to_poi1(domain.fespace().mesh()))
        added = mesh.difference(nodes, mesh.to_poi1(reached.support())).cell_count
        if added > 0:
            raise ValueError(
                f"step_by_step: a hook adds {added} node(s) to the {physics} model, which "
                "have no state to go on from — a model may only lose nodes"
            )
    materials = materials_at(problem, start.temperature, start.time)
    state = replace(
        start, materials=materials, operator=None, mass=None, nonlinear_forces=None
    )
    if problem.mechanics_domain is not None:
        state.behaviour = carried_behaviour(
            state.behaviour, problem.mechanics_domain, materials
        )
    if problem.heat_domain is not None:
        state.heat_behaviour = carried_behaviour(
            state.heat_behaviour, problem.heat_domain, materials
        )
    return problem, state


def _one_step(data, problem, state, instant, options):
    """Heat then mechanics from ``state.time`` to ``instant``, repeated in
    passes until the temperature no longer changes when ``coherence`` is on.

    Each solve is that of the problem ``data`` holds then: a hook may have
    replaced it. The passes go on until one of them solves the same problem
    from its start to its end. Returns the problem of the last solve, the state
    it started from and the outcomes, ``(problem, state, heat, mechanics,
    temperature)``; the state is not advanced."""
    start = state
    heat = mechanics = None
    temperature = state.temperature
    solution = state.solution
    previous = None
    for k in range(options.coupling_passes):
        problem, state = _current(data, problem, state, start, options)
        begun = problem
        if problem.heat is not None:
            # In large displacements, on the configuration X + u the mechanics
            # last reached — at the start of the step, then in the pass before —
            # laid here; the reference stays active.
            if problem.configurations is not None:
                problem.configurations.lay(solution[problem.displacement_names])
            heat = _HEAT[options.heat_scheme](
                data, problem, state, instant, solution, options
            )
            temperature = heat.temperature
            _call_hook("after_heat", data, state, options, heat)
            # No mechanics at a temperature that is not the solution.
            if not heat.converged:
                return problem, state, heat, None, temperature
            problem, state = _current(data, problem, state, start, options)
            if problem is not begun:
                behaviour = carried_behaviour(
                    heat.behaviour, problem.heat_domain, state.materials
                )
                heat = replace(heat, behaviour=behaviour)
        if problem.mechanics is not None:
            mechanics = mechanical_step(
                data, problem, state, instant, temperature, options
            )
            _call_hook("after_mechanics", data, state, options, mechanics)
            # No heat on a shape that is not the solution.
            if not mechanics.converged:
                break
            solution = mechanics.solution
        if options.coupling_passes == 1:
            break
        # What a hook has replaced during the pass, the whole pass has not solved.
        if problem is begun and _is_current(problem, data):
            # Without a thermal model there is no temperature to agree on.
            if problem.heat is None:
                break
            # Two passes agreeing on the temperature, relative to its size.
            if previous is not None:
                reached = temperature["T"]
                before = node_field.restrict_like(previous["T"], reached)
                size = max(temperature.norm(0, ["T"]), 1e-300)
                if (reached - before).norm(0) <= options.coherence_tolerance * size:
                    break
        if k == options.coupling_passes - 1:
            raise RuntimeError(
                "step_by_step: the temperature, or the problem a hook gives, still "
                f"changes after {k + 1} coupling passes at t = {instant}"
            )
        previous = temperature
    return problem, state, heat, mechanics, temperature


def _commit(problem, state, instant, heat, mechanics, temperature):
    """Make the step's results the state the next one starts from. Under
    automatic control only the fraction ``α`` of the step was applied: the
    time advances by ``α (instant − t)``."""
    if mechanics is not None and mechanics.fraction < 1.0:
        instant = state.time + mechanics.fraction * (instant - state.time)
    dt = instant - state.time
    if heat is not None:
        state.temperature_before = state.temperature
        state.temperature = temperature
        state.heat_constraint_forces = heat.constraint_forces
    if heat is not None:
        state.heat_behaviour = heat.behaviour
    converged = True
    if mechanics is not None:
        converged = mechanics.converged
        state.solution = mechanics.solution
        state.behaviour = mechanics.behaviour
        state.materials = mechanics.materials
        state.constraint_forces = mechanics.constraint_forces
        state.velocity = (
            mechanics.velocity if mechanics.velocity is not None else state.velocity
        )
        state.acceleration = (
            mechanics.acceleration
            if mechanics.acceleration is not None
            else state.acceleration
        )
        state.iterations = mechanics.iterations
        state.accelerations = mechanics.accelerations
        state.substeps_before = mechanics.substeps
        state.load_fraction = mechanics.fraction
        state.load_multiplier = mechanics.multiplier
    elif heat is not None:
        converged = heat.converged
        state.materials = heat.materials
        state.iterations = heat.iterations
    state.failed_before = not state.converged
    state.converged = converged
    state.dt_before = dt
    state.time = instant


def step_by_step(data):
    """Run a step-by-step computation and fill ``data["results"]``.

    ``data`` is the input table: ``model`` and ``times`` are required,
    ``materials`` too; ``loads``, ``variables`` (prescribed state variables at
    the Gauss points — an element field or an ``Evolution`` of them, read at
    the time ``t``; its ``T`` a prescribed temperature, without a thermal
    model), ``material_laws`` (each on its support), ``initial`` and every
    setting of ``resolve_options`` are optional. At each instant the heat
    problem is solved, then the mechanics with the temperature reached; the
    results are recorded at ``save_times``. With ``adaptive_step`` the
    instants between two targets are chosen from the iteration counts and a
    failed step is replayed shorter. Returns ``data``.

    The hooks ``after_heat``, ``after_mechanics`` and ``after_step`` may change
    the problem on the way: they return the entries of ``data`` to replace
    among ``model``, ``materials``, ``material_laws``, ``loads`` and
    ``variables``, or ``None``. ``data`` then holds them, and what is solved
    next is solved with them, from the state reached; a step replayed shorter
    starts again from the entries it had.

    To resume a computation, give a record of its results as ``initial``: its
    ``time`` is the instant to start from, and the ``times`` up to it are
    skipped. The first resumed step is like the first step of any computation,
    which changes the values of two settings: the heat scheme ``dupont`` makes
    it by ``nonlinear``, for want of the temperature before, and
    ``adaptive_step`` goes straight to the next of ``times``.
    """
    options = resolve_options(data)
    problem = describe_problem(data, options)
    state = initial_state(data, problem, options)
    data["results"] = []
    store_step(data, problem, state, options, initial=True)

    targets = [
        t
        for t in options.times
        if t > state.time
        and not math.isclose(t, state.time, rel_tol=1e-12, abs_tol=1e-12)
    ]
    k = 0
    dt = None
    while k < len(targets):
        target = targets[k]
        if options.adaptive_step:
            instant, dt = adjust_time_step(state, target, dt)
        else:
            instant = target
        given = {key: data.get(key) for key in ENTRIES}
        solved, start, heat, mechanics, temperature = _one_step(
            data, problem, state, instant, options
        )
        failed = (mechanics is not None and not mechanics.converged) or (
            heat is not None and not heat.converged
        )
        if failed and options.adaptive_step:
            # Not kept: the step is replayed, halved, with the entries it had.
            data.update(given)
            state.failed_before = True
            state.converged = False
            if dt < 1e-10 * (target - options.start):
                raise RuntimeError(
                    f"step_by_step: no convergence at t = {instant}, step exhausted"
                )
            continue
        if failed and mechanics is not None and mechanics.inverted:
            raise RuntimeError(
                f"step_by_step: a cell turns inside out (J = det F <= 0) on the way "
                f"to t = {instant} — take shorter steps (adaptive_step=True), or "
                "refine where the mesh is crushed"
            )
        if failed and any(p is not None and p.diverged for p in (heat, mechanics)):
            raise RuntimeError(
                f"step_by_step: the iterations diverge on the way to t = {instant} — "
                "take shorter steps (adaptive_step=True)"
            )
        if failed:
            raise RuntimeError(
                f"step_by_step: no convergence at t = {instant} "
                f"({options.max_substeps} substeps of forced convergence)"
            )
        problem, state = solved, start
        _commit(problem, state, instant, heat, mechanics, temperature)
        store_step(data, problem, state, options)
        _call_hook("after_step", data, state, options)
        if math.isclose(state.time, target, rel_tol=1e-12, abs_tol=1e-12):
            k += 1
            state.replays = 0
        else:
            state.replays += 1
            if state.replays > options.automatic_replays:
                raise RuntimeError(
                    f"step_by_step: automatic control still short of t = {target} after "
                    f"{options.automatic_replays} steps"
                )
    return data
