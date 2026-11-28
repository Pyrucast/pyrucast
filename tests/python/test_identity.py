"""`==` and `hash` by identity on the Python wrappers of shared objects.

Each access to a subspace, a mesh zone or a `Coords` builds a new Python
object around the same Rust object: equality and hash follow that object, so
that it can key a dictionary, as `stepping` keys the laws by their support.
"""

import pyrucast
import pytest


def _mesh():
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0])]
    m = pyrucast.Mesh(c, "TRI3")
    m.unit().add_cell(n)
    return m


# Each case: two accesses to one object, and an object of the same content.
CASES = {
    "SubFiniteElementSpace": lambda m, fes: (fes[0], fes[0]),
    "SubMesh": lambda m, fes: (m[0], fes[0].submesh()),
    "Coords": lambda m, fes: (m.coords(), fes.mesh().coords()),
}
TWINS = {
    "SubFiniteElementSpace": lambda m: pyrucast.FiniteElementSpace(m)[0],
    "SubMesh": lambda m: _mesh()[0],
    "Coords": lambda m: pyrucast.Coords(2),
}


@pytest.mark.parametrize("kind", sorted(CASES))
def test_identity(kind):
    m = _mesh()
    fes = pyrucast.FiniteElementSpace(m)
    a, b = CASES[kind](m, fes)
    assert a is not b  # two Python objects…
    assert a == b and hash(a) == hash(b)  # …around one object
    assert {a: 1}[b] == 1
    # The same content in another object is another object.
    twin = TWINS[kind](m)
    assert a != twin
    # An object of another class is equal to none.
    assert a != 1 and a != "x"
