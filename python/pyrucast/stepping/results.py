"""The record of a step."""

import math

__all__ = ["store_step"]


def _reactions(problem, state):
    """The reactions ``−Cᵀλ``: the forces the mechanical supports exert on the
    part, and the heat the thermal ones bring into it, negative where they
    take it out; ``None`` when no constraint holds the model."""
    parts = []
    if state.constraint_forces is not None:
        parts.append(
            state.constraint_forces[problem.force_names + problem.moment_names]
        )
    if state.heat_constraint_forces is not None:
        parts.append(state.heat_constraint_forces[problem.heat_dual_names])
    if len(parts) == 0:
        return None
    reactions = parts[0]
    for part in parts[1:]:
        reactions = reactions | part
    return reactions * -1.0


def store_step(data, problem, state, options, initial=False):
    """Append the state reached to ``data["results"]`` when its time is one of
    ``save_times`` and the step converged (the initial state is always kept).

    Each record holds ``time``, ``displacement`` (multipliers left out),
    ``reactions`` (``−Cᵀλ``, the forces the mechanical supports exert on the
    part and the heat the thermal ones bring into it, negative where they
    take it out), ``behaviour``
    (stresses, internal variables, strains), ``temperature``, ``velocity`` and
    ``acceleration`` in dynamics, the pilot ``load_multiplier`` under
    indirect control, and the counts ``iterations``, ``accelerations``,
    ``converged``. In large displacements ``behaviour`` holds the Lagrangian
    stress the laws write (``S_*``, ``T_*`` or ``P_*``); any other measure is the
    caller's to compute from ``displacement`` and ``behaviour``, through
    ``deformation(…, "gradient")`` and ``stress_measure``.
    """
    if not initial and (
        not state.converged
        or not any(
            math.isclose(state.time, s, rel_tol=1e-12, abs_tol=1e-12)
            for s in options.save_times
        )
    ):
        return
    solution = state.solution
    record = {
        "time": state.time,
        "displacement": (
            None if solution is None else solution[problem.displacement_names]
        ),
        "reactions": _reactions(problem, state),
        "behaviour": state.behaviour,
        "temperature": None if state.temperature is None else state.temperature["T"],
        "velocity": state.velocity,
        "acceleration": state.acceleration,
        "load_multiplier": state.load_multiplier,
        "iterations": state.iterations,
        "accelerations": state.accelerations,
        "converged": state.converged,
    }
    data.setdefault("results", []).append(record)
