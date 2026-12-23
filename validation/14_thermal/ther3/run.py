"""ther3 — a block of pyramids, prisms, tetrahedra and a cube: convection, flux, source.

Problem: the 3-D counterpart of ther1. A block 1 × 3 × 6 m (k = 100 W/m/K) has
its lower face held at 10 °C, its lateral faces insulated. Three loads act in
turn: a convection on the upper face (h = 15 W/m²/K, 200 °C), a flux of
20 W/m² entering it, a source of 2 W/m³ in the upper third. Reference: the
temperature of the upper face, analytical.

Mesh: the `.dgibi` file's — 18 PYRA5, 2 PENTA6, 12 TET4 and 1 HEX8. Where the
tetrahedra meet the faces of the pyramids, two triangles face a quadrangle: the
mesh is not conforming there.

Running::

    python validation/14_thermal/ther3/run.py
"""

import os

import pyrucast as pc

K, T_LOW = 100.0, 10.0
H, T_EXT = 15.0, 200.0
FLUX, SOURCE = 20.0, 2.0


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    n = {}
    for level, z in enumerate((0.0, 2.0, 4.0, 6.0), start=1):
        for name, x, y in (
            ("A", 0.0, 0.0),
            ("B", 1.0, 0.0),
            ("C", 1.0, 3.0),
            ("D", 0.0, 3.0),
            ("E", 1.0, 1.5),
            ("F", 0.0, 1.5),
        ):
            n[f"{name}{level}"] = coords.add_node([x, y, z])
    n["I1"] = coords.add_node([0.5, 0.75, 1.0])
    n["I3"] = coords.add_node([0.5, 0.75, 5.0])
    n["J2"] = coords.add_node([0.5, 2.25, 3.0])
    n["J3"] = coords.add_node([0.5, 2.25, 5.0])

    def zone(element_type, cells):
        mesh = pc.Mesh(coords, element_type)
        for cell in cells:
            mesh[0].add_cell([n[name] for name in cell.split()])
        return mesh

    low_pyramids = zone(
        "PYRA5",
        [
            "A1 B1 E1 F1 I1",
            "E1 F1 F2 E2 I1",
            "E2 F2 A2 B2 I1",
            "A2 B2 B1 A1 I1",
            "B1 E1 E2 B2 I1",
            "A1 F1 F2 A2 I1",
            "D2 C2 E2 F2 J2",
            "E2 F2 F3 E3 J2",
            "E3 F3 D3 C3 J2",
            "D3 C3 C2 D2 J2",
            "C2 E2 E3 C3 J2",
            "D2 F2 F3 D3 J2",
        ],
    )
    high_pyramids = zone(
        "PYRA5",
        [
            "A3 B3 E3 F3 I3",
            "E3 F3 F4 E4 I3",
            "E4 F4 A4 B4 I3",
            "A4 B4 B3 A3 I3",
            "B3 E3 E4 B4 I3",
            "A3 F3 F4 A4 I3",
        ],
    )
    prisms = zone("PENTA6", ["E1 D1 F1 E2 D2 F2", "E1 C1 D1 E2 C2 D2"])
    tetrahedra = zone(
        "TET4",
        [
            "E3 D3 F3 J3",
            "E3 D3 C3 J3",
            "C3 D4 D3 J3",
            "C3 D4 C4 J3",
            "C4 F4 E4 J3",
            "C4 F4 D4 J3",
            "E3 F4 E4 J3",
            "E3 F4 F3 J3",
            "E3 C4 C3 J3",
            "E3 C4 E4 J3",
            "F3 D4 D3 J3",
            "F3 D4 F4 J3",
        ],
    )
    cube = zone("HEX8", ["B2 E2 F2 A2 B3 E3 F3 A3"])
    # Zones 0 and 1 are the upper third, which the source heats.
    block = high_pyramids | tetrahedra | low_pyramids | prisms | cube
    upper_face = zone("QUA4", ["A4 B4 E4 F4", "F4 E4 C4 D4"])
    lower_face = pc.mesh.poi1_from_nodes(
        [n[name] for name in ("A1", "B1", "C1", "D1", "E1", "F1")]
    )

    fes = pc.FiniteElementSpace(block)
    side_fes = pc.FiniteElementSpace(upper_face)
    conduction = pc.model.heat_conduction(fes)
    held = pc.model.dirichlet(lower_face, conduction, "T")
    loads = {
        "convection": pc.model.boundary_transfer(side_fes, conduction, ["T"]),
        "flux": pc.model.flux(side_fes, conduction, "q"),
        "source": pc.model.flux(fes[0:2], conduction, "q"),
    }
    densities = {
        "convection": [("h_T", H), ("a_ext_T", T_EXT)],
        "flux": [("phi_q", FLUX)],
        "source": [("phi_q", SOURCE)],
    }
    imposed = pc.NodeField(held.multiplier_mesh(), ["imposed"]) + T_LOW

    values = {}
    for name, load in loads.items():
        model = conduction | held | load
        materials = pc.element_field.material_field(model, [("k", K), *densities[name]])
        rhs = pc.node_field.external_forces(model, materials) | imposed
        temperature = pc.solver.solve(pc.matrix.stiffness(model, materials), rhs)
        values[f"T_{name}"] = temperature.value(n["F4"], "T")
        if out:
            block.plot(
                title=f"ther3 — {name}, T (°C)",
                field=temperature,
                component="T",
                cmap="viridis",
                save=os.path.join(out, f"T_{name}.svg"),
            )
    return values


if __name__ == "__main__":
    print(main("."))
