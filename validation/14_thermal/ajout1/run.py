"""ajout1 — temperature just after matter has been added to a body, HEX8.

Problem: a block at 1000 °C receives a layer of the same matter at 20 °C. The two
parts share the nodes of their interface, which must take one temperature, such that
the body holds the heat its two parts brought. The heat capacity varies with the
temperature: each part has its own, read at its temperature before the addition.

With C1 and C2 the capacity matrices of the two parts, C0 = C1 + C2 and
Q0 = C1·T1 + C2·T2 the heat brought to the nodes, the temperature is computed twice:

1. by solving C0·T = Q0;
2. by dividing Q0, node by node, by C0·1, the heat a temperature of 1 °C brings.

Compared: the gap between the heat of the body and the heat brought (the `.dgibi`
file's test); the heat brought, whose exact value is Σ ρ·c(T)·T·volume; the
temperature of the interface, the lowest and the highest one, whose exact values are
derived in `case.toml`.

Mesh: the `.dgibi` file's — 6 × 3 HEX8 across the section, 10 along the block and 5,
shorter, along the layer.

Running::

    python validation/14_thermal/ajout1/run.py
"""

import os

import pyrucast as pc

LENGTH_1, LENGTH_2 = 10e-3, 3e-3  # m, the block and the layer, along x
WIDTH, HEIGHT = 6e-3, 3e-3  # m
N_1, N_2 = 10, 5  # cells along x
N_WIDTH, N_HEIGHT = 6, 3
K, RHO = 20.0, 7600.0  # W/m/K, kg/m³
CAPACITY = [(0.0, 250.0), (1000.0, 500.0)]  # (°C, J/kg/K)
T_1, T_2 = 1000.0, 20.0  # °C, before the addition


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    corner = coords.add_node([LENGTH_1, 0.0, 0.0])
    side = pc.mesh.line(corner, coords.add_node([LENGTH_1, WIDTH, 0.0]), N_WIDTH)
    interface = pc.mesh.extrude(side, [0.0, 0.0, HEIGHT], N_HEIGHT)
    block = pc.mesh.extrude(interface, [-LENGTH_1, 0.0, 0.0], N_1)
    layer = pc.mesh.extrude(interface, [LENGTH_2, 0.0, 0.0], N_2)
    # Every node once: the fields of the two parts are added there.
    nodes = pc.mesh.consolidate(pc.mesh.to_poi1(block | layer))

    law = pc.Evolution(CAPACITY, abscissa_type="T", ordinate_type="cp")

    def capacity_and_heat(part, t_start):
        """The capacity matrix of ``part`` at ``t_start``, and the heat it brings."""
        fes = pc.FiniteElementSpace(part)
        conduction = pc.model.heat_conduction(fes)
        temperature = pc.NodeField(part, ["T"]) + t_start
        constants = pc.element_field.material_field(
            conduction, [("k", K), ("rho", RHO)]
        )
        cp = law.interpolate_element_field(
            pc.element_field.interp_to_gauss(temperature, fes)
        )
        materials = pc.element_field.consolidate(constants | cp)
        capacity = pc.matrix.mass(conduction, materials)
        return capacity, pc.node_field.restrict(capacity * temperature, nodes)

    capacity_1, heat_1 = capacity_and_heat(block, T_1)
    capacity_2, heat_2 = capacity_and_heat(layer, T_2)
    capacity = capacity_1 + capacity_2
    heat = heat_1 + heat_2

    # First method: solve C0·T = Q0.
    solved = pc.solver.solve(capacity, heat)

    # Second method: divide Q0 by the heat of a temperature of 1 °C.
    unit = pc.NodeField(nodes, ["T"]) + 1.0
    unit_heat = pc.node_field.restrict(capacity * unit, nodes)
    divided = (heat / unit_heat).rename_component("q", "T")

    brought = heat.sum("q")
    values = {"Q0": brought}
    for i, temperature in ((1, solved), (2, divided)):
        values[f"heat_gap_{i}"] = (capacity * temperature).sum("q") / brought - 1.0
        values[f"T_interface_{i}"] = temperature.value(corner, "T")
        values[f"T_min_{i}"] = temperature.min("T")
        values[f"T_max_{i}"] = temperature.max("T")

    if out:
        xs = [LENGTH_1 * i / N_1 for i in range(N_1)]
        xs += [LENGTH_1 + LENGTH_2 * i / N_2 for i in range(N_2 + 1)]
        axis = pc.mesh.poi1_from_nodes([nodes.nearest_node([x, 0.0, 0.0]) for x in xs])
        curves = solved.along(axis) | divided.along(axis)
        curves.plot(
            x_label="x (m)",
            y_label="T (°C)",
            title="ajout1 — T along x, solved (zone 0) and divided (zone 1)",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
