"""Python tests for `export_vtm` — what the binding alone does: a lone mesh,
the `binary` flag, the types it refuses. The writing rules are tested beside
the Rust writer; `test_doc_visualization.py` runs named meshes, a list of
fields and an evolution."""

import pyrucast
import pytest


def _plate():
    """A unit square of two TRI3, on a 2-D Coords."""
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
    plaque = pyrucast.Mesh(c, "TRI3")
    plaque.unit().add_cell([n[0], n[1], n[2]])
    plaque.unit().add_cell([n[0], n[2], n[3]])
    return plaque


def test_a_lone_mesh_is_named_after_the_path_and_binary_is_raw(tmp_path):
    written = pyrucast.export.export_vtm(
        _plate(), [], str(tmp_path / "essai.vtm"), binary=True
    )
    assert written == [
        str(tmp_path / "essai" / "essai.vtu"),
        str(tmp_path / "essai.vtm"),
    ]
    vtm = (tmp_path / "essai.vtm").read_text()
    assert 'name="essai" file="essai/essai.vtu"' in vtm
    vtu = (tmp_path / "essai" / "essai.vtu").read_bytes()
    assert b'<AppendedData encoding="raw">' in vtu


def test_refuses_what_is_neither_a_field_nor_a_mesh(tmp_path):
    plaque = _plate()
    path = str(tmp_path / "x.vtm")
    with pytest.raises(TypeError, match="NodeField, ElementField or Evolution"):
        pyrucast.export.export_vtm(plaque, [plaque], path)
    with pytest.raises(TypeError, match="a Mesh or a dict of Mesh"):
        pyrucast.export.export_vtm([plaque], [], path)
