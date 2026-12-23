"""tran11 — tran9's cold shock on a two-layer cylinder, iterated at each step, QUA4.

Problem: a cylinder of inner radius 1994 mm, a coating of 7.5 mm on 200 mm of
base metal, is at 287 °C when a fluid that soon cools flows along its inner
skin. The conductivity and the heat capacity of each layer vary with the
temperature; the exchange coefficient and the temperature of the fluid vary with
time. The other faces are insulated. Reference: the profiles of T through the
wall computed by the code TRIO at t = 300 s and 700 s, given in the `.dgibi`
file at its 42 nodes.

Compared: T at the inner skin, at the interface between the layers and 30 mm
beyond it, and the mean over the nodes of the relative gap to TRIO's profile
(the `.dgibi` file's test).

Mesh and times: the `.dgibi` file's — one row of 41 QUA4 through the wall, in
axisymmetry, steps of 50 s up to 700 s, by the implicit scheme iterated at each
step to a relative precision of 1e-5.

Running::

    python validation/14_thermal/tran11/run.py
"""

import itertools
import os

import pyrucast as pc

R_IN, HEIGHT = 1994.0, 5.0  # mm
# (thickness in mm, number of cells) of the blocks of cells, from the inner skin.
COATING = [(1.5, 1), (6.0, 6)]
BASE = [(12.0, 12), (2.0, 1), (6.0, 2), (10.0, 2), (170.0, 17)]
DEEP = 37.5  # mm, the depth read in the base metal
T_START = 287.0  # °C
TIMES = [50.0 * i for i in range(15)]  # s
PRECISION = 1e-5  # of the iterations of a step, relative to the temperature

# The materials against the temperature (°C): k in W/mm/K, ρ·cp in J/mm³/K.
TEMPERATURES = [7.0, 21.1, 37.8, 93.3, 148.9, 204.4, 260.0, 287.8, 315.6, 600.0]
K_COATING = [1.438, 1.445, 1.454, 1.54, 1.618, 1.696, 1.77, 1.809, 1.852, 2.18]
K_BASE = [3.729, 3.773, 3.825, 3.963, 4.05, 4.05, 4.015, 3.963, 3.929, 3.3]
C_COATING = [3.713, 3.738, 3.768, 3.856, 3.94, 4.032, 4.136, 4.162, 4.204, 4.85]
C_BASE = [3.42, 3.48, 3.55, 3.76, 3.93, 4.1, 4.27, 4.36, 4.43, 5.41]
# The exchange against time (s): h in W/mm²/K, temperature of the fluid in °C.
INSTANTS = [0.0, 50.0, 100.0, 300.0, 525.0, 600.0, 800.0]
H = [146.645, 75.805, 36.25, 20.58, 4.31, 4.12, 3.64]
T_FLUID = [287.0, 292.0, 287.0, 274.0, 251.0, 229.5, 176.3]

# TRIO's temperatures at the nodes, from the inner skin (°C).
# fmt: off
TRIO = {
    300.0: [
        274.5491, 275.4791, 276.0812, 276.6695, 277.2443, 277.8061,
        278.3552, 278.8921, 279.1290, 279.3607, 279.5870, 279.8082,
        280.0242, 280.2351, 280.4411, 280.6423, 280.8386, 281.0301,
        281.2171, 281.3994, 281.7507, 282.2451, 282.7024, 283.3875,
        283.9840, 284.9444, 285.6469, 286.1470, 286.4922, 286.7221,
        286.8686, 286.9567, 287.0055, 287.0291, 287.0374, 287.0372,
        287.0329, 287.0274, 287.0221, 287.0180, 287.0154, 287.0146,
    ],
    700.0: [
        215.5469, 219.7726, 222.5154, 225.2008, 227.8309, 230.4074,
        232.9322, 235.4071, 236.4556, 237.4852, 238.4961, 239.4887,
        240.4631, 241.4197, 242.3587, 243.2803, 244.1848, 245.0725,
        245.9436, 246.7983, 248.4596, 250.8351, 253.0765, 256.5314,
        259.6598, 265.0473, 269.4352, 272.9922, 275.8645, 278.1761,
        280.0307, 281.5141, 282.6962, 283.6340, 284.3734, 284.9509,
        285.3960, 285.7315, 285.9752, 286.1401, 286.2354, 286.2666,
    ],
}
# fmt: on


def law(fes, component, values, unit):
    """The curve ``component(T)`` of one layer, its values in ``unit``."""
    return pc.Evolution(
        [(t, unit * y) for t, y in zip(TEMPERATURES, values, strict=True)],
        abscissa_type="T",
        ordinate_type=component,
        support=fes,
    )


def main(out: str | None = None) -> dict[str, float]:
    depths = [0.0]
    for thickness, n in COATING + BASE:
        top = depths[-1]
        depths += [top + thickness * (i + 1) / n for i in range(n)]
    interface = sum(n for _, n in COATING)
    deep = depths.index(DEEP)

    coords = pc.Coords.axisymmetric()
    nodes = [coords.add_node([R_IN + depth, 0.0]) for depth in depths]
    layers = []
    for zone_nodes in (nodes[: interface + 1], nodes[interface:]):
        layer = pc.Mesh(coords, "SEG2")
        for a, b in itertools.pairwise(zone_nodes):
            layer.unit().add_cell([a, b])
        layers.append(layer)
    wall = pc.mesh.extrude(layers[0] | layers[1], [0.0, HEIGHT], 1)
    skin = pc.mesh.line(nodes[0], wall.nearest_node([R_IN, HEIGHT]), 1)

    coating = pc.FiniteElementSpace(wall[:1])
    base = pc.FiniteElementSpace(wall[1:])
    conduction = pc.model.heat_conduction(coating | base)
    model = conduction | pc.model.boundary_transfer(
        pc.FiniteElementSpace(skin), conduction, ["T"]
    )
    # The part of the materials that varies with time; the curves of the capacity
    # give the product ρ·cp, so ρ is 1.
    exchange = [
        (
            t,
            pc.element_field.material_field(
                model, [("rho", 1.0), ("h_T", 1e-3 * h), ("a_ext_T", t_fluid)]
            ),
        )
        for t, h, t_fluid in zip(INSTANTS, H, T_FLUID, strict=True)
    ]
    data = {
        "model": model,
        "times": TIMES,
        "materials": pc.Evolution(exchange, abscissa_type="t"),
        "material_laws": law(coating, "k", K_COATING, 1e-2)
        | law(base, "k", K_BASE, 1e-2)
        | law(coating, "cp", C_COATING, 1e-3)
        | law(base, "cp", C_BASE, 1e-3),
        "initial": {"temperature": pc.NodeField(wall, ["T"]) + T_START},
        "heat_scheme": "nonlinear",
        "precision": PRECISION,
    }
    pc.stepping.step_by_step(data)

    values = {}
    curves = pc.Evolution.empty()
    for t, trio in TRIO.items():
        field = data["results"][TIMES.index(t)]["temperature"]
        profile = [field.value(node, "T") for node in nodes]
        gaps = [abs(a - b) / b for a, b in zip(profile, trio, strict=True)]
        values[f"T_skin_{t:.0f}"] = profile[0]
        values[f"T_interface_{t:.0f}"] = profile[interface]
        values[f"T_deep_{t:.0f}"] = profile[deep]
        values[f"gap_{t:.0f}"] = sum(gaps) / len(gaps)
        for temperatures in (profile, trio):
            curves = curves | pc.SubEvolution(list(zip(depths, temperatures)))

    if out:
        curves.plot(
            x_label="depth from the inner skin (mm)",
            y_label="T (°C)",
            title="tran11 — T at 300 s and 700 s (zones 0, 2: pyrucast; 1, 3: TRIO)",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
