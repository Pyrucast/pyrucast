"""test_vari_props — quenching of a cylinder, conductivity read in a table, QUA4.

Problem: a solid cylinder of radius 0.1 m, at 800 °C, is cooled on its lateral
surface by a fluid at 25 °C (h = 1515 W/m²/K). Its conductivity varies with the
temperature, k = 10 + T/100 (W/m/K). The two faces normal to the axis are
insulated. The temperature is computed twice up to t = 400 s: with a law k(T), then
with a table k(T, ETAT) of the temperature and of a second variable ETAT. ETAT is
prescribed at 2, between the two values 0 and 10 of the table, which give the same
conductivity.

Compared: the largest gap between the two computations over the saved instants, at
mid-radius and 5 mm under the surface (the `.dgibi` file's test); and the
temperatures at these two points at t = 50, 200 and 400 s, next to a converged
solution of the same equations.

Mesh and times: the `.dgibi` file's — one row of 20 QUA4 along the radius, 0.02 m
high, in axisymmetry, steps of 10 s, implicit scheme iterated at each step.

Running::

    python validation/14_thermal/test_vari_props/run.py
"""

import os

import pyrucast as pc

RADIUS, HEIGHT = 0.1, 0.02  # m
N = 20  # cells along the radius
RHO, CP = 7800.0, 400.0  # kg/m³, J/kg/K
CONDUCTIVITY = [(0.0, 10.0), (2000.0, 30.0)]  # (°C, W/m/K)
STATES = [0.0, 10.0]  # the values of ETAT in the table
STATE = 2.0  # the value of ETAT in the cylinder
H, T_FLUID = 1515.0, 25.0  # W/m²/K, °C
T_START = 800.0  # °C
TIMES = [10.0 * i for i in range(41)]  # s
SAVED = [0.0, 10.0, 20.0, 30.0, 40.0, *(50.0 * i for i in range(1, 9))]  # s
SHOWN = [50.0, 200.0, 400.0]  # s
R_MID, R_SKIN = 0.05, 0.095  # m, the two points read


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords.axisymmetric()
    centre = coords.add_node([0.0, 0.0])
    surface = coords.add_node([RADIUS, 0.0])
    cylinder = pc.mesh.extrude(pc.mesh.line(centre, surface, N), [0.0, HEIGHT], 1)
    side = pc.mesh.line(surface, cylinder.nearest_node([RADIUS, HEIGHT]), 1)
    mid = cylinder.nearest_node([R_MID, 0.0])
    skin = cylinder.nearest_node([R_SKIN, 0.0])

    fes = pc.FiniteElementSpace(cylinder)
    conduction = pc.model.heat_conduction(fes)
    model = conduction | pc.model.boundary_transfer(
        pc.FiniteElementSpace(side), conduction, ["T"]
    )
    settings = {
        "model": model,
        # All but the conductivity.
        "materials": pc.element_field.material_field(
            model, [("rho", RHO), ("cp", CP), ("h_T", H), ("a_ext_T", T_FLUID)]
        ),
        "times": TIMES,
        "save_times": SAVED,
        "initial": {"temperature": pc.NodeField(cylinder, ["T"]) + T_START},
        "heat_scheme": "nonlinear",
    }

    # First computation: k(T).
    law = pc.Evolution(CONDUCTIVITY, abscissa_type="T", ordinate_type="k", support=fes)
    curve = settings | {"material_laws": law}
    pc.stepping.step_by_step(curve)

    # Second computation: k(T, ETAT), the same conductivity at each value of ETAT.
    law = pc.Evolution(
        [((t, state), k) for state in STATES for t, k in CONDUCTIVITY],
        abscissa_type=("T", "ETAT"),
        ordinate_type="k",
        support=fes,
    )
    table = settings | {
        "material_laws": law,
        "variables": pc.ElementField(fes, [("ETAT", STATE)]),
    }
    pc.stepping.step_by_step(table)

    def history(data, node):
        """T at ``node`` at the saved instants."""
        return [record["temperature"].value(node, "T") for record in data["results"]]

    values = {}
    for name, node in (("mid", mid), ("skin", skin)):
        t_curve, t_table = history(curve, node), history(table, node)
        values[f"gap_{name}"] = max(
            abs(a - b) for a, b in zip(t_table, t_curve, strict=True)
        )
        for t in SHOWN:
            values[f"T_{name}_{t:.0f}"] = t_table[SAVED.index(t)]

    if out:
        curves = pc.Evolution.empty()
        for node in (centre, mid, skin, surface):
            curves = curves | pc.SubEvolution(list(zip(SAVED, history(table, node))))
        curves.plot(
            x_label="t (s)",
            y_label="T (°C)",
            title="test_vari_props — T at r = 0, 50, 95 and 100 mm (zones 0 to 3)",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
