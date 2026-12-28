"""A model cut down to part of its cells: `pyrucast.model.restrict`."""

import itertools
import math

import pyrucast
import pytest

ABSCISSAE = [0.0, 1.0, 1.5, 3.5, 4.0, 5.0]


def _strip(dim):
    """A line of five cells of different lengths, and the strip above it."""
    c = pyrucast.Coords(dim)
    nodes = [c.add_node([x, 0.0, 0.0][:dim]) for x in ABSCISSAE]
    line = pyrucast.Mesh(c, "SEG2")
    for pair in itertools.pairwise(nodes):
        line.unit().add_cell(list(pair))
    return line, pyrucast.mesh.extrude(line, [0.0, 1.0, 0.0][:dim], 1, "QUA4")


def _models():
    """One model per physics that has cells."""
    model = pyrucast.model
    line, strip = _strip(2)
    edge, plate = pyrucast.FiniteElementSpace(line), pyrucast.FiniteElementSpace(strip)
    heat = model.heat_conduction(plate)
    solid = model.elasticity(plate, "plane_strain")
    deflection = pyrucast.FiniteElementSpace(line, "HERMITE3")
    beam = model.bernoulli(deflection)
    fluid = model.acoustic_fluid(plate)
    facing = pyrucast.FiniteElementSpace(pyrucast.mesh.translate(line, [0.0, 0.0]))
    # The cells of the wall do not all turn their normal to the same side.
    wall = pyrucast.Mesh(line.coords(), "SEG2")
    for cell in range(5):
        ends = [line.node(0, cell, 0), line.node(0, cell, 1)]
        wall.unit().add_cell(ends[::-1] if cell in (1, 3) else ends)
    _, shell = _strip(3)
    return {
        "heat_conduction": heat,
        "fick": model.fick(plate, "H2"),
        "radiation": model.radiation(edge, heat),
        "boundary_transfer": model.boundary_transfer(edge, heat, ["T"]),
        "interface_transfer": model.interface_transfer(edge, facing, heat, ["T"]),
        "flux": model.flux(edge, solid, "n"),
        "beam_flux": model.flux(deflection, beam, "f_y"),
        "elasticity": solid,
        "truss": model.truss(edge),
        "bernoulli": beam,
        "timoshenko": model.timoshenko(
            pyrucast.FiniteElementSpace(line, "MODEL_EMBEDDED")
        ),
        "shell": model.shell(pyrucast.FiniteElementSpace(shell), "thick"),
        "acoustic_fluid": fluid,
        "fluid_structure": model.fluid_structure(
            pyrucast.FiniteElementSpace(wall), beam, fluid
        ),
    }


def _cells(sub, ranks):
    """The cells of these ranks of the sub-model `sub`, on a zone of their own."""
    zone = sub.fespace().submesh()
    mesh = pyrucast.Mesh(zone[0][0].coords(), zone.element_type)
    for rank in ranks:
        mesh.unit().add_cell(list(zone[rank]))
    return mesh


def _assembled(model, material, solution):
    """What `model` assembles: its matrices on `solution`, and its loads."""
    return [
        pyrucast.matrix.stiffness(model, material) * solution,
        pyrucast.matrix.mass(model, material) * solution,
        pyrucast.node_field.external_forces(model, material),
    ]


MODELS = _models()


@pytest.mark.parametrize("physics", MODELS)
def test_the_parts_of_a_model_add_up_to_the_whole(physics):
    """Cells 2 and 1 on one side, 0, 3 and 4 on the other: with the material
    brought to their subspaces, they assemble what the whole does."""
    whole = MODELS[physics]
    names = {*whole[0].material_components(), *whole[0].mass_components()}
    material = pyrucast.element_field.material_field(
        whole, [(name, 0.25 + rank) for rank, name in enumerate(sorted(names))]
    )
    parts = [whole.restrict(_cells(whole[0], ranks)) for ranks in ([2, 1], [0, 3, 4])]
    cut = parts[0] | parts[1]
    assert [sub.fespace().cell_count for sub in cut] == [2, 3]
    cut_material = material.restrict(cut[0].fespace() | cut[1].fespace())
    nodes = pyrucast.mesh.from_live_nodes(whole[0].fespace().submesh()[0][0].coords())
    unknowns = whole.primal_vars() or ["none"]
    solution = pyrucast.NodeField(
        nodes,
        unknowns,
        values=[
            [math.cos(3 * rank + var) for var in range(len(unknowns))]
            for rank in range(nodes.cell_count)
        ],
    )
    expected = [f for f in _assembled(whole, material, solution) if len(f)]
    found = [f for f in _assembled(cut, cut_material, solution) if len(f)]
    assert max(field.norm() for field in expected) > 0
    for one, other in zip(expected, found, strict=True):
        assert (one - other.restrict_like(one)).norm() <= 1e-13 * one.norm()


def test_a_doubled_cell_keeps_its_two_facing_cells():
    """The first side lists one cell twice, each time facing another cell: cut
    down to it, the interface still exchanges with both."""
    c = pyrucast.Coords(2)

    def side(*cells):
        mesh = pyrucast.Mesh(c, "SEG2")
        for cell in cells:
            mesh.unit().add_cell(cell)
        return pyrucast.FiniteElementSpace(mesh)

    a, b, d = (c.add_node([x, 0.0]) for x in (0.0, 1.0, 2.0))
    facing = [[c.add_node([x, 0.0]) for x in (0.0, 1.0)] for _ in range(2)]
    far = [c.add_node([x, 0.0]) for x in (1.0, 2.0)]
    first = side([a, b], [a, b], [b, d])
    whole = pyrucast.model.interface_transfer(
        first, side(*facing, far), pyrucast.model.heat_conduction(first), ["T"]
    )
    part = whole.restrict(_cells(whole[0], [0]))
    assert part[0].fespace().cell_count == 2
    # The cell left out is at zero on both sides: it exchanges nothing.
    temperature = pyrucast.NodeField(
        pyrucast.mesh.poi1_from_nodes(facing[0] + facing[1]),
        ["T"],
        values=[[1.0], [1.0], [5.0], [5.0]],
    )
    flux = [
        pyrucast.matrix.stiffness(
            model, pyrucast.element_field.material_field(model, [("h_T", 1.0)])
        )
        * temperature
        for model in (whole, part)
    ]
    for node, expected in [(a, -3.0), (facing[0][0], 0.5), (facing[1][0], 2.5)]:
        for field in flux:
            assert field.value(node, "q") == pytest.approx(expected, rel=1e-14)


def test_a_restricted_model_survives_the_archive(tmp_path):
    """Its two laws still share their subspace once read back."""
    whole = MODELS["elasticity"] | MODELS["heat_conduction"]
    path = str(tmp_path / "cut.pyrucast")
    pyrucast.save(path, {"model": whole.restrict(_cells(whole[0], [1, 2]))})
    read = pyrucast.load(path)["model"]
    assert [sub.label() for sub in read] == [sub.label() for sub in whole]
    assert read[0].fespace() == read[1].fespace()
    assert read[0].fespace().cell_count == 2


@pytest.mark.parametrize("constraint", ["dirichlet", "contact"])
def test_a_constraint_is_refused(constraint):
    """Neither the relations nor a contact have cells to choose from."""
    solid = MODELS["elasticity"]
    if constraint == "dirichlet":
        held = pyrucast.mesh.from_live_nodes(solid.fespace().mesh().coords())
        added = pyrucast.model.dirichlet(held, solid, "u_x")
    else:
        line, strip = _strip(2)
        solid = pyrucast.model.elasticity(
            pyrucast.FiniteElementSpace(strip), "plane_strain"
        )
        slave = pyrucast.mesh.translate(line, [0.0, -0.1])
        added = pyrucast.model.contact(slave, line, solid)
    whole = solid | added
    with pytest.raises(RuntimeError, match='model.exclude\\("constraint"\\)'):
        whole.restrict(solid.fespace().mesh())
    kept = whole.exclude("constraint").restrict(solid.fespace().mesh())
    assert len(kept) == len(solid)
