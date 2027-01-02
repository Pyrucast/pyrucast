"""Nodes are never matched across two `Coords`.

A node id only names a node inside its own `Coords`. An aggregate whose zones
stood on two of them would read two different nodes under one id — a model on
two `Coords` assembled a matrix whose rows mixed both bodies. Every union
therefore refuses a zone from another `Coords`: mesh, FE space, node field,
field at the Gauss points, matrix, model. An operator that reads one operand at
the nodes of another refuses in the same way; `tests/mismatched_coords.rs`
covers them all, and one per Python module is enough here.
"""

import pyrucast
import pytest


def _body():
    """One triangle on a `Coords` of its own."""
    c = pyrucast.Coords(2)
    a, b, d = c.add_node([0.0, 0.0]), c.add_node([1.0, 0.0]), c.add_node([0.0, 1.0])
    mesh = pyrucast.Mesh(c, "TRI3")
    mesh.unit().add_cell([a, b, d])
    return mesh, pyrucast.FiniteElementSpace(mesh), a


@pytest.fixture
def two_bodies():
    return _body(), _body()


def _refused(call, *args):
    with pytest.raises(RuntimeError, match="mismatched Coords"):
        call(*args)


def test_mesh_and_fe_space(two_bodies):
    (m1, f1, _), (m2, f2, _) = two_bodies
    _refused(lambda: m1 | m2)
    _refused(lambda: f1 | f2)


def test_fields(two_bodies):
    (m1, f1, _), (m2, f2, _) = two_bodies
    k1, k2 = pyrucast.ElementField(f1, ["k"]), pyrucast.ElementField(f2, ["k"])
    _refused(lambda: k1 | pyrucast.ElementField(f2, ["E"]))
    _refused(lambda: k1 | k2[0])
    # Arithmetic would leave the two supports side by side: it refuses too.
    _refused(lambda: k1 + k2)
    _refused(lambda: pyrucast.NodeField(m1, ["T"]) | pyrucast.NodeField(m2, ["q"]))


def _stiffness(model):
    k = pyrucast.element_field.material_field(model, [("k", 1.0)])
    return pyrucast.matrix.stiffness(model, k)


def test_matrix_and_model(two_bodies):
    (_, f1, a1), (_, f2, a2) = two_bodies
    h1 = pyrucast.model.heat_conduction(f1)
    h2 = pyrucast.model.heat_conduction(f2)
    _refused(lambda: h1 | h2)
    k1, k2 = _stiffness(h1), _stiffness(h2)
    _refused(lambda: k1 | k2)
    # A single block whose rows and columns stand on two Coords.
    p1, p2 = pyrucast.mesh.poi1_from_nodes([a1]), pyrucast.mesh.poi1_from_nodes([a2])
    _refused(lambda: pyrucast.Matrix.block(p1, p2, ["q"], ["T"], symmetry="full"))


def test_operators(two_bodies, tmp_path):
    (m1, f1, a1), (m2, f2, _) = two_bodies
    h1 = pyrucast.model.heat_conduction(f1)
    k1, k2 = _stiffness(h1), _stiffness(pyrucast.model.heat_conduction(f2))
    corner = pyrucast.mesh.poi1_from_nodes([a1])
    held = _stiffness(h1 | pyrucast.model.dirichlet(corner, h1, "T"))
    values = [("T", 1.0), ("q", 1.0), ("u_x", 0.0), ("u_y", 0.0)]
    x1, x2 = pyrucast.NodeField(m1, values), pyrucast.NodeField(m2, values)
    above = pyrucast.mesh.poi1_from_nodes([m1.coords().add_node([0.5, -0.1])])
    edge = pyrucast.mesh.border(m1)
    truss = pyrucast.model.truss(pyrucast.FiniteElementSpace(edge))
    contact = pyrucast.model.contact(above, edge, truss)

    operators = [
        lambda x, k: k1 + k,
        lambda x, k: k1 * x["T"],
        lambda x, k: pyrucast.solver.solve(held, x["q"]),
        lambda x, k: pyrucast.element_field.gradient(x["T"], f1),
        lambda x, k: pyrucast.measure.xty(x1, x),
        lambda x, k: pyrucast.field.psca(x1, x),
        lambda x, k: contact.update_contact(x),
        lambda x, k: pyrucast.export.to_arrays({"m": m1}, node_fields=[x]),
        lambda x, k: pyrucast.export.export_vtk(m1, str(tmp_path / "m.vtk"), x),
    ]
    if "viz" in pyrucast.__features__:
        save = str(tmp_path / "m.svg")
        operators += [
            lambda x, k: m1.plot(field=x, save=save),
            lambda x, k: m1[0].plot(field=x, save=save),
            lambda x, k: pyrucast.Evolution([(0.0, x), (1.0, x)]).plot(
                mesh=m1, save=save
            ),
        ]
    for operator in operators:
        operator(x1, k1)
        _refused(operator, x2, k2)
