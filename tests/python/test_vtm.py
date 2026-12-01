"""Python tests for `export_vtm` — the binding: what it takes and what it
gives back. The writing rules are tested beside the Rust writer."""

import json

import pyrucast
import pytest


def _plate():
    """A unit square of two TRI3 and its bottom SEG2, on a 2-D Coords."""
    c = pyrucast.Coords(2)
    n = [c.add_node(p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
    plaque = pyrucast.Mesh(c, "TRI3")
    plaque.unit().add_cell([n[0], n[1], n[2]])
    plaque.unit().add_cell([n[0], n[2], n[3]])
    bas = pyrucast.Mesh(c, "SEG2")
    bas.unit().add_cell([n[0], n[1]])
    return plaque, bas


def test_a_lone_mesh_is_a_block_named_after_the_path(tmp_path):
    plaque, _bas = _plate()
    written = pyrucast.export.export_vtm(plaque, [], str(tmp_path / "essai.vtm"))
    assert written == [
        str(tmp_path / "essai" / "essai.vtu"),
        str(tmp_path / "essai.vtm"),
    ]
    vtm = (tmp_path / "essai.vtm").read_text()
    assert 'name="essai" file="essai/essai.vtu"' in vtm


def test_named_meshes_and_a_list_of_fields(tmp_path):
    plaque, bas = _plate()
    u = pyrucast.NodeField(plaque, ["u_x", "u_y"])
    sigma = pyrucast.ElementField(
        pyrucast.FiniteElementSpace(plaque),
        ["sigma_xx", "sigma_yy", "sigma_zz", "sigma_xy"],
    )
    pyrucast.export.export_vtm(
        {"plaque": plaque, "bas": bas},
        [u, sigma],
        str(tmp_path / "essai.vtm"),
        binary=True,
    )
    plate = (tmp_path / "essai" / "plaque.vtu").read_bytes()
    assert b'Name="u" NumberOfComponents="3"' in plate
    assert b'Name="sigma" NumberOfComponents="6"' in plate
    assert b'<AppendedData encoding="raw">' in plate


def test_an_evolution_in_t_is_a_series(tmp_path):
    plaque, _bas = _plate()
    at_rest = pyrucast.NodeField(plaque, ["u_x", "u_y"])
    moved = pyrucast.NodeField(plaque, ["u_x", "u_y"])
    u = pyrucast.Evolution([(0.0, at_rest), (30.0, moved)], abscissa_type="t")
    index = tmp_path / "chauffe.vtm.series"
    written = pyrucast.export.export_vtm({"plaque": plaque}, [u], str(index))
    assert written[-1] == str(index)
    assert json.loads(index.read_text())["files"] == [
        {"name": "chauffe/chauffe_0000.vtm", "time": 0.0},
        {"name": "chauffe/chauffe_0001.vtm", "time": 30.0},
    ]


def test_refuses_what_is_neither_a_field_nor_a_mesh(tmp_path):
    plaque, _bas = _plate()
    path = str(tmp_path / "x.vtm")
    with pytest.raises(TypeError, match="NodeField, ElementField or Evolution"):
        pyrucast.export.export_vtm(plaque, [plaque], path)
    with pytest.raises(TypeError, match="a Mesh or a dict of Mesh"):
        pyrucast.export.export_vtm([plaque], [], path)
