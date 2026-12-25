"""The heat step, in its three schemes.

The same bookkeeping as the mechanics: the unknown carries the temperature and
the multipliers of the imposed temperatures, every solve returns a
temperature correction with the multipliers in total, and the residual comes
from integrating the laws — conduction, radiation — at the current
temperature. A model without heat capacity (no ``cp``) is solved steady.

In large displacements the heat runs through the deformed part, laid at
``X + u`` before each heat step, ``u`` being the displacement the mechanics last
reached: the conduction, the exchanges, the radiation and the
fluxes are computed there, each evaluation in an ``in_config`` block — the
reference stays active. The material is the material as it is; its axes, when
it has some, turn with the part, by the rotation ``R`` of ``F = R U``
(``rotate_frame``), so that ``k = R k₀ Rᵀ``. The capacity alone stays on the
reference: mass conservation makes ``ρ c dv = ρ₀ c dV₀`` exact there. A matrix
holds the values of the configuration it was assembled on, so the capacity and
the conduction add into one operator as they are.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass

from .. import element_field, matrix, node_field, solver
from .._pyrucast import Matrix
from .anderson import Accelerator
from .materials import materials_at

__all__ = ["HeatOutcome", "heat_step", "heat_step_dupont", "heat_step_linear"]

_TINY = 1e-300

# The materials of the heat capacity.
_CAPACITY = ("rho", "cp")


@dataclass
class HeatOutcome:
    """A heat step: the temperature reached (with the multipliers), the laws'
    state there, the materials it was solved with, ``Cᵀλ`` — the thermal
    reactions' opposite, ``None`` without an imposed temperature — and how."""

    converged: bool
    temperature: object
    behaviour: object
    materials: object
    constraint_forces: object | None
    iterations: int
    # The iterates grew past what a number holds.
    diverged: bool = False


def _advanced(problem, temperature, increment):
    """Temperature ``+ δT``, multipliers as returned (totals)."""
    step = increment["T"]
    moved = node_field.restrict_like(temperature["T"], step) + step
    return moved | increment[problem.heat_multiplier_names]


def _on_current(problem):
    """The block on the current shape, as last laid, in large displacements;
    on the one configuration otherwise."""
    configurations = problem.configurations
    if configurations is None:
        return nullcontext()
    return configurations.coords.in_config(configurations.current)


def _loads(data, problem, state, t, materials, options):
    """The heat loads at ``t``: the given ones, the hook's, and those the
    model carries (fluxes, the ambient of an exchange) — one field each, the
    carried ones on the current shape."""
    loads = [problem.loads_at(t), options.hook("extra_heat_load")(data, state, t)]
    with _on_current(problem):
        carried_loads = node_field.external_forces(problem.heat, materials)
    if len(carried_loads) > 0:
        loads.append(carried_loads)
    return [load for load in loads if load is not None]


def _frame_gradient(problem, solution):
    """The gradient ``F`` of the configuration the step runs on, ``X + u``,
    where the laws read material axes — computed on the reference, which is
    active; ``None`` when there is nothing to turn."""
    if problem.configurations is None or problem.frame_fespace is None:
        return None
    displacement = solution[problem.displacement_names]
    return element_field.deformation(displacement, problem.frame_fespace, "gradient")


def _materials(data, problem, state, temperature, t, options, gradient):
    """The materials at ``t`` and ``temperature``, through the
    ``heat_material_update`` hook when given — their axes turned with the part
    by ``gradient`` when there is one."""
    materials = materials_at(problem, temperature, t)
    updated = options.hook("heat_material_update")(data, state)
    materials = materials if updated is None else updated
    if gradient is None:
        return materials
    return element_field.rotate_frame(materials, gradient)


def _laws(problem, temperature, materials, dt, prev):
    """The heat flux at ``temperature``: its gradient (what ``strain`` gives
    on a heat model) put through the heat laws from ``prev``, their state at
    the start of the step, on the current shape."""
    with _on_current(problem):
        strain = element_field.strain(problem.heat_domain, temperature, materials)
        return element_field.integrate_behavior(
            problem.heat_domain, prev, strain, materials, dt=dt
        )


def _system(problem, loads, evaluated, behaviour, constrained, materials, extra=None):
    """``Σ loads − F(T_eval) [− extra]`` on the temperature rows and
    ``g − C T`` on the imposed rows, with ``T`` the ``constrained``
    temperature — the right-hand side whose solve returns the multipliers in
    total. Returns ``(system, out_of_balance)``, the second less ``Cᵀλ``."""
    temperature = evaluated["T"]
    with _on_current(problem):
        internal = node_field.internal_forces(
            problem.heat, behaviour, temperature, materials
        )
    if problem.heat_constraints is not None and constrained is not evaluated:
        held = constrained["T"]
        shift = held - node_field.restrict_like(temperature, held)
        internal = internal + node_field.restrict_like(
            node_field.internal_forces(
                problem.heat_constraints, behaviour, shift, materials
            ),
            internal,
        )
    system = internal * -1.0
    for load in loads:
        system = system + node_field.restrict_like(load, internal)
    if extra is not None:
        system = system - node_field.restrict_like(extra, internal)
    constraint_forces = _constraint_forces(
        problem, constrained, system, behaviour, materials
    )
    if constraint_forces is None:
        return system, system
    return system, system - constraint_forces


def _constraint_forces(problem, temperature, system, behaviour, materials):
    """``Cᵀλ`` on the rows of ``system``, the thermal reactions' opposite, as
    the mechanics' ``balance`` gives the mechanical one."""
    multipliers = temperature[problem.heat_multiplier_names]
    if len(multipliers) == 0:
        return None
    return node_field.restrict_like(
        node_field.internal_forces(
            problem.heat_constraints, behaviour, multipliers, materials
        ),
        system,
    )


def _operator(problem, materials, temperature, weight, capacity_over_dt, prev):
    """``weight·K(T) + C/Δt + constraints``: the domain's tangent at
    ``temperature`` from ``prev`` (the stiffness for a linear law, the
    radiative ``4σεT³`` film for radiation) scaled by the scheme's weight,
    the capacity, and the constraints left unscaled. Returns the operator and
    the tangent ``K`` alone, which the Dupont scheme also reads."""
    with _on_current(problem):
        strain = element_field.strain(problem.heat_domain, temperature, materials)
        tangent = matrix.tangent(problem.heat_domain, prev, strain, materials)
    operator = tangent * weight + capacity_over_dt
    if problem.heat_constraints is not None:
        operator = operator + matrix.stiffness(problem.heat_constraints, materials)
    return operator, tangent


def _capacity(problem, materials, dt):
    """``C/Δt``, empty for a steady problem — on the active configuration,
    the reference: ``ρ₀ c dV₀``."""
    if not problem.transient_heat or dt <= 0.0:
        return Matrix.empty()
    return matrix.mass(problem.heat_domain, materials) * (1.0 / dt)


def heat_step(data, problem, state, t_end, solution, options):
    """The heat problem from ``state.time`` to ``t_end`` by the θ-scheme,
    iterated — in large displacements, on the shape of ``solution``, the
    mechanical solution last reached.

    The residual ``F − F_int(T_θ) − C(T_θ)(T − Tₙ)/Δt`` is exact at
    ``T_θ = Tₙ + θ(T − Tₙ)``, with the materials re-evaluated there at every
    iteration. The operator ``θK + C/Δt`` is built once at the start
    temperature, and again at every iteration when a material law gives the
    capacity: frozen, it would not converge where ``C`` varies much within a
    step. Converged when the correction is below ``precision`` relative
    to the temperature's size; Anderson's correction (unweighted) every other
    iteration from the fourth. A residual that is no longer finite ends the
    iterations: they diverged. A steady problem uses ``θ = 1``.
    """
    dt = t_end - state.time
    theta = options.theta if problem.transient_heat else 1.0
    start = state.temperature
    gradient = _frame_gradient(problem, solution)
    materials = _materials(data, problem, state, start, t_end, options, gradient)
    capacity = _capacity(problem, materials, dt)
    operator, _ = _operator(
        problem,
        materials,
        start["T"],
        theta,
        capacity,
        state.heat_behaviour,
    )
    loads = _loads(data, problem, state, t_end, materials, options)
    capacity_varies = any(
        law.ordinate_type() in _CAPACITY for law in problem.laws or ()
    )
    accelerator = None
    if options.acceleration:
        accelerator = Accelerator(None, False, None)
    size_start = start.norm(0, ["T"])
    temperature = start
    evaluated = start["T"]
    pause = 0
    for i in range(1, options.max_iterations + 1):
        pause -= 1
        behaviour = _laws(problem, evaluated, materials, dt, state.heat_behaviour)
        moved = temperature["T"] - node_field.restrict_like(
            start["T"], temperature["T"]
        )
        storage = capacity * moved
        system, out = _system(
            problem, loads, evaluated, behaviour, temperature, materials, storage
        )
        # The squares are what overflows first, and Anderson's correction sums them.
        diverged = not math.isfinite(system.norm(2))
        if diverged:
            break
        rhs = system
        if accelerator is not None:
            correction = accelerator(
                out["q"], pause <= 0 and i > 3 and i % 2 == 0, None
            )
            if correction is not None:
                pause = 2
                rhs = rhs - node_field.restrict_like(correction, rhs)
        method = "ldlt" if operator.symmetric else "ldmt"
        try:
            increment = solver.solve(
                operator, rhs, method="lu" if state.heat_lu else method
            )
        except RuntimeError:
            increment = solver.solve(operator, rhs)
            state.heat_lu = True
        temperature = _advanced(problem, temperature, increment)
        change = increment.norm(0, ["T"])
        size = 0.5 * (size_start + temperature.norm(0, ["T"]))
        if change <= options.precision * max(size, _TINY):
            # The state kept is that of the end of the step: so are the
            # materials it is computed with, not those read at T_θ.
            reached = materials
            if problem.laws is not None:
                reached = _materials(
                    data, problem, state, temperature["T"], t_end, options, gradient
                )
            behaviour = _laws(
                problem,
                temperature["T"],
                reached,
                dt,
                state.heat_behaviour,
            )
            return HeatOutcome(
                True,
                temperature,
                behaviour,
                materials,
                _constraint_forces(problem, temperature, system, behaviour, materials),
                i,
            )
        # What the next iteration reads, at the new T_θ.
        evaluated = temperature["T"]
        if theta != 1.0:
            evaluated = (
                node_field.restrict_like(start["T"] * (1.0 - theta), evaluated)
                + evaluated * theta
            )
        if problem.laws is not None:
            materials = _materials(
                data, problem, state, evaluated, t_end, options, gradient
            )
            if capacity_varies:
                capacity = _capacity(problem, materials, dt)
                operator, _ = _operator(
                    problem,
                    materials,
                    evaluated,
                    theta,
                    capacity,
                    state.heat_behaviour,
                )
    return HeatOutcome(
        False,
        temperature,
        behaviour,
        materials,
        _constraint_forces(problem, temperature, system, behaviour, materials),
        i,
        diverged,
    )


def heat_step_linear(data, problem, state, t_end, solution, options):
    """The heat problem in a single solve, materials frozen at the start:
    ``(θK + C/Δt) ΔT = F − K Tₙ`` linearised at ``Tₙ`` — radiation included
    through its tangent."""
    dt = t_end - state.time
    theta = options.theta if problem.transient_heat else 1.0
    start = state.temperature
    materials = _materials(
        data,
        problem,
        state,
        start,
        state.time,
        options,
        _frame_gradient(problem, solution),
    )
    capacity = _capacity(problem, materials, dt)
    operator, _ = _operator(
        problem,
        materials,
        start["T"],
        theta,
        capacity,
        state.heat_behaviour,
    )
    loads = _loads(data, problem, state, t_end, materials, options)
    behaviour = _laws(problem, start["T"], materials, dt, state.heat_behaviour)
    system, _ = _system(problem, loads, start, behaviour, start, materials)
    method = "ldlt" if operator.symmetric else "ldmt"
    try:
        increment = solver.solve(
            operator, system, method="lu" if state.heat_lu else method
        )
    except RuntimeError:
        increment = solver.solve(operator, system)
        state.heat_lu = True
    temperature = _advanced(problem, start, increment)
    behaviour = _laws(
        problem,
        temperature["T"],
        materials,
        dt,
        state.heat_behaviour,
    )
    return HeatOutcome(
        True,
        temperature,
        behaviour,
        materials,
        _constraint_forces(problem, temperature, system, behaviour, materials),
        1,
    )


def heat_step_dupont(data, problem, state, t_end, solution, options):
    """The heat problem by Dupont's three-level scheme.

    ``(C/Δt + (½+λ)K) T₂ = (C/Δt + (2λ−½)K) T₁ − λK T₀ + F``, linearised at
    ``T* = T₁ + ½ Δt/Δt₀ (T₁ − T₀)`` — the temperature extrapolated to the
    middle of the step, where the materials are read and the sources taken;
    imposed temperatures are read at the end. ``T₀`` is the true previous
    temperature, so the scheme stays three-level from one step to the next. The first step, or a step whose length changed, goes through
    ``heat_step``.
    """
    dt = t_end - state.time
    before = state.temperature_before
    if (
        not problem.transient_heat
        or before is None
        or state.dt_before <= 0.0
        or abs(dt - state.dt_before) > 1e-5 * dt
    ):
        return heat_step(data, problem, state, t_end, solution, options)
    lam = options.dupont_relaxation
    middle = state.time + 0.5 * dt
    t1 = state.temperature["T"]
    t0 = node_field.restrict_like(before["T"], t1)
    extrapolated = t1 + (t1 - t0) * (0.5 * dt / state.dt_before)
    materials = _materials(
        data,
        problem,
        state,
        extrapolated,
        middle,
        options,
        _frame_gradient(problem, solution),
    )
    capacity = _capacity(problem, materials, dt)
    operator, tangent = _operator(
        problem, materials, extrapolated, 0.5 + lam, capacity, state.heat_behaviour
    )
    imposed = (
        list(problem.heat_constraints.dual_vars()) if problem.heat_constraints else []
    )
    sources = [
        load.filter_components([c for c in load.components() if c not in imposed])
        for load in _loads(data, problem, state, middle, materials, options)
    ]
    targets = [
        load[imposed]
        for load in _loads(data, problem, state, t_end, materials, options)
    ]
    loads = sources + targets
    behaviour = _laws(problem, extrapolated, materials, dt, state.heat_behaviour)
    # The flux at the weighted temperature, linearised at T*.
    weighted = t1 * (1.0 - lam) + t0 * lam
    system, _ = _system(
        problem,
        loads,
        extrapolated,
        behaviour,
        state.temperature,
        materials,
        tangent * (weighted - extrapolated),
    )
    method = "ldlt" if operator.symmetric else "ldmt"
    try:
        increment = solver.solve(
            operator, system, method="lu" if state.heat_lu else method
        )
    except RuntimeError:
        increment = solver.solve(operator, system)
        state.heat_lu = True
    temperature = _advanced(problem, state.temperature, increment)
    behaviour = _laws(
        problem,
        temperature["T"],
        materials,
        dt,
        state.heat_behaviour,
    )
    return HeatOutcome(
        True,
        temperature,
        behaviour,
        materials,
        _constraint_forces(problem, temperature, system, behaviour, materials),
        1,
    )
