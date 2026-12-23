"""th_non_boucle — heat through two bars and a layer whose conductivity grows with time, QUA8.

Problem: two bars in line, 1 m and 0.3 m long, are separated by a gap of 0.3 m filled
with a conducting layer. The left end is held at 300, the right end is brought to 1500 in
10 s, in steady conduction. The conductivity of the layer grows with time. The first bar
expands, but the two faces of the gap are held along x and the gap keeps its width. Each
step computes the heat, then the mechanics, with the conductivity the layer has at the
start of the step. A second computation reads it at the end of the step.
Reference: three resistances in series, 1/0.1 + 0.3/k + 0.3/0.1, where k is the
conductivity of the layer at the instant it is read.

Compared: the temperatures of the two faces of the gap at t = 4, 8 and 12 s; the largest
difference between those of the second computation and their own reference; two displacements
of the first bar.

Mesh and times: the `.dgibi` file's — 20, 7 and 7 QUA8 along x, 4 along y, three steps
of 4 s.

Running::

    python validation/15_thermo_mechanics/th_non_boucle/run.py
"""

import os

import pyrucast as pc

L_1, L_GAP, L_2, HEIGHT = 1.0, 0.3, 0.3, 1.0  # m
N_1, N_GAP, N_2, N_Y = 20, 7, 7, 4  # cells along x, then along y
K_BAR = 0.1  # W/m/K, both bars
K_LAYER = [(0.0, 0.1), (10.0, 0.3), (100.0, 0.3)]  # (s, W/m/K): 0.02 t + 0.1, then 0.3
E, NU = 1e10, 0.0  # Pa, -
ALPHA_1, ALPHA_2 = 1e-4, 0.0  # 1/K, first and second bar
T_COLD, T_HOT = 300.0, 1500.0  # K
HOT_FACTOR = [(0.0, 0.2), (10.0, 1.0), (100.0, 1.0)]  # (s, factor of T_HOT)
TIMES = [0.0, 4.0, 8.0, 12.0]  # s


def series(k, t_hot):
    """The temperatures of the two faces of the gap: three resistances in series."""
    flux = (t_hot - T_COLD) / (L_1 / K_BAR + L_GAP / k + L_2 / K_BAR)
    return T_COLD + flux * L_1 / K_BAR, t_hot - flux * L_2 / K_BAR


def main(out: str | None = None) -> dict[str, float]:
    # Three zones along x, each extruded from the end face of the one before.
    coords = pc.Coords(2)
    x_left, x_right, x_end = L_1, L_1 + L_GAP, L_1 + L_GAP + L_2

    def face(zone, x):
        """The side of ``zone`` on the vertical line at ``x``."""
        nodes = pc.mesh.points_on_line(zone, [x, 0.0], [x, HEIGHT])
        return pc.mesh.elements_on(pc.mesh.border(zone), nodes)

    origin = coords.add_node([0.0, 0.0])
    cold_end = pc.mesh.line(origin, coords.add_node([0.0, HEIGHT]), N_Y, "SEG3")
    bar_1 = pc.mesh.extrude(cold_end, [L_1, 0.0], N_1)
    left_face = face(bar_1, x_left)
    layer = pc.mesh.extrude(left_face, [L_GAP, 0.0], N_GAP)
    right_face = face(layer, x_right)
    bar_2 = pc.mesh.extrude(right_face, [L_2, 0.0], N_2)
    hot_end = face(bar_2, x_end)
    whole = bar_1 | layer | bar_2

    # The layer conducts heat and has no stiffness.
    space_1, space_layer, space_2 = (
        pc.FiniteElementSpace(zone) for zone in (bar_1, layer, bar_2)
    )
    heat_1, heat_layer, heat_2 = (
        pc.model.heat_conduction(space) for space in (space_1, space_layer, space_2)
    )
    solid_1 = pc.model.elasticity(space_1, "plane_strain")
    solid_2 = pc.model.elasticity(space_2, "plane_strain")
    cold = pc.model.dirichlet(cold_end, heat_1, "T")
    hot = pc.model.dirichlet(hot_end, heat_2, "T")
    model = heat_1 | heat_layer | heat_2 | solid_1 | solid_2 | cold | hot
    # Each bar: u_y = 0 on its lower side, u_x = 0 on its face of the gap and at the
    # lower corner of its other end.
    for bar, solid, gap_face, x_corner in (
        (bar_1, solid_1, left_face, 0.0),
        (bar_2, solid_2, right_face, x_end),
    ):
        corner = pc.mesh.poi1_from_nodes([bar.nearest_node([x_corner, 0.0])])
        lower_side = pc.mesh.points_on_line(bar, [0.0, 0.0], [x_end, 0.0])
        model = (
            model
            | pc.model.dirichlet(lower_side, solid, "u_y")
            | pc.model.dirichlet(gap_face, solid, "u_x")
            | pc.model.dirichlet(corner, solid, "u_x")
        )

    # All but the conductivity of the layer.
    materials = pc.element_field.material_field(
        heat_1 | solid_1, [("k", K_BAR), ("E", E), ("nu", NU), ("alpha", ALPHA_1)]
    ) | pc.element_field.material_field(
        heat_2 | solid_2, [("k", K_BAR), ("E", E), ("nu", NU), ("alpha", ALPHA_2)]
    )
    k_layer = pc.Evolution(
        K_LAYER, abscissa_type="t", ordinate_type="k", support=space_layer
    )
    cold_value = pc.NodeField(cold.multiplier_mesh(), ["imposed"]) + T_COLD
    hot_value = pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + T_HOT
    settings = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "material_laws": k_layer,
        "loads": pc.Evolution(
            [(t, cold_value | hot_value * factor) for t, factor in HOT_FACTOR],
            abscissa_type="t",
        ),
        "initial": {"temperature": pc.NodeField(whole, ["T"]) + T_COLD},
        "t_ref": T_COLD,
    }

    # The scheme "linear" reads the conductivity at the start of the step.
    before = settings | {"heat_scheme": "linear"}
    pc.stepping.step_by_step(before)
    # The scheme "nonlinear" reads it at the end of the step.
    now = settings | {"heat_scheme": "nonlinear", "coherence": True}
    pc.stepping.step_by_step(now)

    left, right = (whole.nearest_node([x, 0.0]) for x in (x_left, x_right))
    values, differences = {}, []
    for i, t in enumerate(TIMES[1:], start=1):
        temperature = before["results"][i]["temperature"]
        values[f"T_left_{t:.0f}"] = temperature.value(left, "T")
        values[f"T_right_{t:.0f}"] = temperature.value(right, "T")
        temperature = now["results"][i]["temperature"]
        (k,) = k_layer.interpolate_scalars([("t", t)])
        expected = series(k, temperature.max("T"))
        for node, exact in zip((left, right), expected, strict=True):
            differences.append(abs(temperature.value(node, "T") - exact))
    values["difference_now"] = max(differences)
    displacement = before["results"][-1]["displacement"]
    values["ux_12"] = displacement.value(whole.nearest_node([0.0, HEIGHT]), "u_x")
    values["uy_12"] = displacement.value(whole.nearest_node([x_left, HEIGHT]), "u_y")

    if out:
        lower_side = pc.mesh.points_on_line(whole, [0.0, 0.0], [x_end, 0.0])
        nodes = [node for zone in lower_side for cell in zone for node in cell]
        curves = pc.Evolution.empty()
        for record in before["results"][1:] + now["results"][1:2]:
            field = record["temperature"]
            # The zones share the nodes of the faces: one point per abscissa.
            profile = {n.position()[0]: field.value(n, "T") for n in nodes}
            curves = curves | pc.SubEvolution(sorted(profile.items()))
        curves.plot(
            x_label="x (m)",
            y_label="T (K)",
            title="th_non_boucle — T at t = 4, 8 and 12 s (zones 0 to 2); "
            "at t = 4 s with k read at the end of the step (3)",
            save=os.path.join(out, "T.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
