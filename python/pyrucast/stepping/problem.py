"""What is being solved, read once from the input.

The model is split by physics, each part with its own supports; the loads, the
materials and the prescribed variables become functions of time; the names
the convergence tests read are listed. A ``Problem`` never changes during the
computation: everything that does lives in the ``State``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from operator import or_

from .. import element_field, node_field
from .._pyrucast import ElementField, Evolution, FiniteElementSpace, Model, NodeField
from .configuration import configurations

__all__ = ["Problem", "describe_problem"]


def _of_time(spec, interpolate):
    """A function of time from a field or an ``Evolution`` of fields; ``None``
    stays ``None``. Decided here, once: the loop calls it without asking.
    ``interpolate`` is the interpolation of the field's kind; the evolution is
    read at the time under its name, ``t``."""
    if spec is None:
        return lambda _t: None
    if isinstance(spec, Evolution):
        return lambda t: interpolate(spec, [("t", t)])
    return lambda _t: spec


def _given_by_laws(laws):
    """What each material law gives, and where: its support → the names its
    curves give there, ``None`` keying the laws that apply on every zone."""
    given = {}
    for i in range(len(laws)):
        law = laws[i]
        given.setdefault(law.support(), set()).add(law.ordinate_type())
    return given


def _constant_part(field, given):
    """``field`` without what the laws give: each zone loses the components a
    law gives on its support, an emptied zone goes, and the rest is fused into
    one zone per support — how the physics read their materials. ``field``
    itself when there is nothing to take out or to fuse."""
    zones, changed = [], False
    for zone in field:
        taken = given.get(None, set()) | given.get(zone.support(), set())
        kept = [c for c in zone.components() if c not in taken]
        if len(kept) < len(zone.components()):
            changed = True
            if not kept:
                continue
            zone = zone.filter_components(kept)
        zones.append(zone)
    if not changed and len({z.support() for z in zones}) == len(zones):
        return field
    return element_field.consolidate(reduce(or_, zones, ElementField.empty()))


def _constant_materials(materials, laws):
    """The constant part of the materials, built once: a field, or an
    ``Evolution`` of fields whose frames are reduced and fused (every curve
    then takes the first curve's out-of-range policy). A component a law
    gives on a support is the law's there, and only there."""
    given = {} if laws is None else _given_by_laws(laws)
    if not isinstance(materials, Evolution):
        return _constant_part(materials, given)
    frames = materials.frames()
    reduced = [_constant_part(frame, given) for frame in frames]
    if all(r is f for r, f in zip(reduced, frames, strict=True)):
        return materials
    return Evolution(
        list(zip(materials.shared_abscissas(), reduced, strict=True)),
        out_of_range=materials[0].out_of_range,
        abscissa_type=materials.abscissa_type(),
    )


# The strain measure a law reads, from the prefix of what it reads.
_MEASURES = {"E": "green_lagrange", "H": "hencky"}


def _strain_measure(domain, fespace, displacement_names, materials):
    """The strain measure the mechanical laws read: ``"linear"``, or the one
    large-transformation measure every law of the domain shares. The laws
    declare it — what ``strain`` produces at rest carries its name (``E_*``,
    ``H_*``) — the loop only reads it. Refuses a domain mixing a measure of
    large transformations with anything else: beams and shells have no
    large-transformation formulation yet, and a bar reads Green–Lagrange."""
    rest = NodeField(fespace.mesh().deduplicate(), displacement_names)
    names = element_field.strain(domain, rest, materials).components()
    prefixes = {name.split("_")[0] for name in names}
    finite = prefixes & set(_MEASURES)
    if not finite:
        return "linear"
    if len(prefixes) > 1:
        raise ValueError(
            "step_by_step: in large displacements every mechanical law reads the same "
            f"strain measure, and these read {sorted(prefixes)} — beams and shells have no "
            "large-transformation formulation yet, and a bar reads green_lagrange"
        )
    return _MEASURES[finite.pop()]


@dataclass(frozen=True)
class Problem:
    """The model split by physics, and the data as functions of time.

    ``mechanics`` / ``heat`` are the parts with their constraints,
    ``*_domain`` the same without, ``*_constraints`` the constraints alone
    (``None`` when absent). The name tuples are what the convergence tests
    read: forces and moments of the mechanical duals, the multipliers of the
    constraints.
    """

    model: object
    mechanics: object | None
    mechanics_domain: object | None
    heat: object | None
    heat_domain: object | None
    heat_constraints: object | None
    fespace: object | None
    displacement_names: tuple
    multiplier_names: tuple
    heat_multiplier_names: tuple
    translation_names: tuple
    rotation_names: tuple
    force_names: tuple
    moment_names: tuple
    duality: dict
    loads_at: Callable
    # The constant part of the materials at a time: without the components the
    # laws give on their supports, one zone per support.
    base_materials_at: Callable
    # The prescribed variables at a time — an element field (its ``T`` the
    # prescribed temperature), or ``None``.
    variables_at: Callable
    laws: object | None
    transient_heat: bool
    radiating: bool
    weights: object | None
    indirect_domain: object | None = None
    # Large displacements: the strain measure the laws read (``"linear"``
    # otherwise), the reference and current configurations, the loads that
    # follow the wall — recomputed at every iterate on the current one — and
    # the model whose loads are computed once per step.
    strain_measure: str = "linear"
    configurations: object | None = None
    follower_loads: object | None = None
    step_loads: object | None = None
    # Large displacements with heat: the FE space of the laws that read
    # material axes, where the gradient turning them with the part is
    # computed; ``None`` when no law does.
    frame_fespace: object | None = None
    # Large displacements with contact: the contacts are updated to the
    # configuration each time the operator is rebuilt.
    updates_contact: bool = False
    # Large displacements: the zones of ``fespace`` that fill the space, where
    # each iterate is checked for a cell turned inside out (``J ≤ 0``).
    volume_zones: tuple = ()


def describe_problem(data, options):
    """The ``Problem`` of ``data``: the model split by physics, its loads,
    materials and prescribed variables as functions of time.

    The constant part of the materials is built here, once: without what the
    material laws give on their supports, one zone per support. Refuses a model
    with neither a mechanical nor a thermal domain, and prescribed variables
    that carry ``T`` alongside a thermal model (the model then computes it).

    Large displacements are read off the laws: when the mechanical laws read a
    large-transformation measure (``strain_measure`` of their constructor), the
    problem carries that measure, the reference and current configurations
    (one more set in the ``Coords``, added by the first computation), its
    follower loads, and the FE space where the material axes a heat step
    reads are turned with the part. Its contacts are updated to the
    configuration of the iterate each time the operator is rebuilt
    (``updates_contact``), and every iterate is checked for a cell turned
    inside out (``volume_zones``).
    """
    model = data["model"]
    # Each physics with its constraints, its domain without them, and the
    # constraints alone; a physics without a domain is absent.
    mechanics = model.filter("mechanical")
    mechanics_domain = mechanics.exclude("constraint")
    if len(mechanics_domain) == 0:
        mechanics = mechanics_domain = None
    heat = model.filter("thermal")
    heat_domain = heat.exclude("constraint")
    heat_constraints = heat.filter("constraint")
    if len(heat_domain) == 0:
        heat = heat_domain = heat_constraints = None
    elif len(heat_constraints) == 0:
        heat_constraints = None
    if mechanics is None and heat is None:
        raise ValueError(
            "step_by_step: the model has neither a mechanical nor a thermal domain"
        )
    variables_at = _of_time(data.get("variables"), Evolution.interpolate_element_field)
    first_variables = variables_at(options.times[0])
    if (
        heat is not None
        and first_variables is not None
        and "T" in first_variables.components()
    ):
        raise ValueError(
            "step_by_step: `variables` carries T, which the thermal model computes — "
            "give one or the other"
        )

    laws = data.get("material_laws")
    first_materials = _of_time(data["materials"], Evolution.interpolate_element_field)(
        options.times[0]
    )
    materials_at = _of_time(
        _constant_materials(data["materials"], laws),
        Evolution.interpolate_element_field,
    )
    outputs_of_laws = (
        {laws[i].ordinate_type() for i in range(len(laws))}
        if laws is not None
        else set()
    )
    if mechanics is not None:
        fespace = mechanics_domain.fespace()
        displacement_names = tuple(mechanics_domain.primal_vars())
        # Unknowns and duals are listed in step: `u_x` with `f_x`, a multiplier
        # with its imposed value.
        duality = dict(zip(mechanics.primal_vars(), mechanics.dual_vars(), strict=True))
        multiplier_names = tuple(
            v for v in mechanics.primal_vars() if v not in displacement_names
        )
        duals = mechanics_domain.dual_vars()
        force_names = tuple(d for d in duals if not d.startswith("m_"))
        moment_names = tuple(d for d in duals if d.startswith("m_"))
        rotation_names = tuple(
            v for v in displacement_names if duality[v].startswith("m_")
        )
        translation_names = tuple(
            v for v in displacement_names if v not in rotation_names
        )
        weights = None
        if options.acceleration:
            # (Σ cell measures around each node + ε)^-½ on every force: the
            # weight that puts residuals at comparable scales before they are
            # combined.
            # On the cells of the domain, each once: two laws may share a mesh.
            cells = fespace.mesh().deduplicate()
            ones = ElementField(
                FiniteElementSpace(cells), [(name, 1.0) for name in force_names]
            )
            centres = FiniteElementSpace(cells, quadrature="REDUCED")
            volumes = node_field.to_nodes(
                element_field.cell_integral(ones, centres), "sum"
            )
            weights = (volumes + 1e-300) ** -0.5
        strain_measure = _strain_measure(
            mechanics_domain, fespace, displacement_names, first_materials
        )
    else:
        fespace = heat_domain.fespace()
        displacement_names = multiplier_names = translation_names = rotation_names = ()
        force_names = moment_names = ()
        duality = {}
        weights = None
        strain_measure = "linear"

    large = strain_measure != "linear"
    if options.geometric_stiffness and not large:
        raise ValueError(
            "step_by_step: `geometric_stiffness` belongs to large displacements — in small "
            "ones the residual is written on the reference geometry, and K_σ would not be "
            "its derivative"
        )
    follower_loads, step_loads = None, mechanics
    frame_fespace = None
    updates_contact = False
    volume_zones = ()
    if large:
        # The loads that follow the wall (``flux`` in its normal mode, density
        # ``phi_n``) apart from the rest of the mechanics. The contacts stay out
        # of both: their gap follows their pairing, read on the model they are
        # updated in.
        follower_loads, step_loads = Model.empty(), Model.empty()
        for sub in mechanics:
            if sub.label() == "Contact":
                continue
            if (sub.material_components() or []) == ["phi_n"]:
                follower_loads.add_sub(sub)
            else:
                step_loads.add_sub(sub)
        follower_loads = follower_loads if len(follower_loads) > 0 else None
        step_loads = step_loads if len(step_loads) > 0 else None
        updates_contact = len(mechanics.filter("contact")) > 0
        volume_zones = tuple(
            i for i in range(len(fespace)) if fespace[i].ref_dim == fespace[i].space_dim
        )
        if heat is not None:
            # The FE space of the laws that read material axes (``V1X`` and the
            # others), where the gradient turning them with the part is
            # computed. Every physics counts — a zone the heat and the
            # mechanics share carries the axes of both.
            oriented = Model.empty()
            for sub in model:
                if "V1X" in (sub.material_components() or []):
                    oriented.add_sub(sub)
            if len(oriented) > 0:
                frame_fespace = oriented.fespace()

    return Problem(
        model=model,
        mechanics=mechanics,
        mechanics_domain=mechanics_domain,
        heat=heat,
        heat_domain=heat_domain,
        heat_constraints=heat_constraints,
        fespace=fespace,
        displacement_names=displacement_names,
        multiplier_names=multiplier_names,
        heat_multiplier_names=(
            tuple(v for v in heat.primal_vars() if v != "T") if heat is not None else ()
        ),
        translation_names=translation_names,
        rotation_names=rotation_names,
        force_names=force_names,
        moment_names=moment_names,
        duality=duality,
        loads_at=_of_time(data.get("loads"), Evolution.interpolate_node_field),
        base_materials_at=materials_at,
        variables_at=variables_at,
        laws=laws,
        # A heat capacity, constant or given by a law, makes the heat transient.
        transient_heat=heat is not None
        and ("cp" in first_materials.components() or "cp" in outputs_of_laws),
        radiating=heat is not None and len(model.filter("radiation")) > 0,
        weights=weights,
        indirect_domain=(
            (options.indirect_control or {}).get("region") or mechanics_domain
            if options.indirect_control is not None
            else None
        ),
        strain_measure=strain_measure,
        configurations=(configurations(fespace, displacement_names) if large else None),
        follower_loads=follower_loads,
        step_loads=step_loads,
        frame_fespace=frame_fespace,
        updates_contact=updates_contact,
        volume_zones=volume_zones,
    )
