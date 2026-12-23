"""ther1 — a wall of QUA4 and TRI3 under convection, an imposed flux and a source.

Problem: a wall 3 × 6 m (k = 100 W/m/K) has its lower side held at 10 °C, its
lateral sides insulated. Three loads act in turn: a convection on the upper
side (h = 15 W/m²/K, 200 °C), a flux of 20 W/m² entering it, a source of
10 W/m³ in the upper third. Reference: the temperature of the upper side,
analytical.

Mesh: the `.dgibi` file's — two rows of QUA4 around a row of TRI3, 8 cells.

Running::

    python validation/14_thermal/ther1/run.py
"""

import os

import pyrucast as pc

K, T_LOW = 100.0, 10.0
H, T_EXT = 15.0, 200.0
FLUX, SOURCE = 20.0, 10.0


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)
    a1, a2, a3 = (coords.add_node([x, 0.0]) for x in (0.0, 1.5, 3.0))
    b1, b2, b3 = (coords.add_node([x, 2.0]) for x in (0.0, 1.5, 3.0))
    c1, c2, c3 = (coords.add_node([x, 4.0]) for x in (0.0, 1.5, 3.0))
    d1, d2, d3 = (coords.add_node([x, 6.0]) for x in (0.0, 1.5, 3.0))

    def zone(element_type, *cells):
        mesh = pc.Mesh(coords, element_type)
        for cell in cells:
            mesh[0].add_cell(list(cell))
        return mesh

    low = zone("QUA4", (a1, a2, b2, b1), (a2, a3, b3, b2))
    middle = zone("TRI3", (b1, b2, c2), (b2, b3, c2), (b1, c2, c1), (b3, c3, c2))
    high = zone("QUA4", (c1, c2, d2, d1), (c2, c3, d3, d2))
    wall = low | middle | high
    upper_side = pc.mesh.line(d3, d2, 1) | pc.mesh.line(d2, d1, 1)
    lower_side = pc.mesh.poi1_from_nodes([a1, a2, a3])

    fes = pc.FiniteElementSpace(wall)
    side_fes = pc.FiniteElementSpace(upper_side)
    conduction = pc.model.heat_conduction(fes)
    held = pc.model.dirichlet(lower_side, conduction, "T")
    loads = {
        "convection": pc.model.boundary_transfer(side_fes, conduction, ["T"]),
        "flux": pc.model.flux(side_fes, conduction, "q"),
        "source": pc.model.flux(fes[2:3], conduction, "q"),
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
        values[f"T_{name}"] = temperature.value(d2, "T")
        if out:
            wall.plot(
                title=f"ther1 — {name}, T (°C)",
                field=temperature,
                component="T",
                cmap="viridis",
                save=os.path.join(out, f"T_{name}.svg"),
            )
    return values


if __name__ == "__main__":
    print(main("."))
