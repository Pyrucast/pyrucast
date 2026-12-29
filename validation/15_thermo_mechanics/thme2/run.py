"""thme2 — a gap closed by a transient heating, two bars in plane strain, QUA8.

Problem: two bars 0.1 m long, 0.2 mm apart, are at 20 °C. Their outer ends are
clamped and stay at 20 °C. The end of the first bar that faces the gap is brought
to 500 °C at t = 0: the bar expands and its end advances into the gap. Once it
has moved by more than 0.1 mm, the heat goes across: the facing end of the
second bar is at 500 °C too. The two bars do not touch mechanically.
Reference: the exact solution of the heat equation in a bar, and its integral
times α for the displacements.

Compared: the first computed instant at which the gap is closed; the displacement
of the hot end at t = 80 and 150 s; the temperature in the second bar, 20 mm
from its hot end, and the displacement of its end, at instants counted from the closing;
the `.dgibi` file's test, a mean relative gap to an analytical temperature.

Mesh and times: the `.dgibi` file's — 10 QUA8 per bar, steps of 5 s up to 80 s, of
0.5 s up to 100 s, of 1 s up to 150 s, by Dupont's scheme. A hook reads the
displacement at the end of each step: once the gap is closed, it adds the
temperature imposed on the facing end, from the next step on.

Running::

    python validation/15_thermo_mechanics/thme2/run.py
"""

import math
import os

import pyrucast as pc

LENGTH, HEIGHT, N = 0.1, 0.01, 10  # m, m, cells along each bar
GAP, CLOSED = 0.2e-3, 0.1e-3  # m: the gap, the displacement that closes it
K, C, RHO = 14.6, 460.0, 7800.0
E, NU, ALPHA = 2e11, 1e-5, 1e-5
T_START, T_HOT = 20.0, 500.0  # °C
X_READ = 0.12  # m, the temperature is read at the nearest node, x = 0.1202
TIMES = [5.0 * i for i in range(17)]
TIMES += [80.0 + 0.5 * i for i in range(1, 41)]
TIMES += [100.0 + i for i in range(1, 51)]


def file_solution(elapsed):
    """The `.dgibi` file's temperature at x = 0.12, ``elapsed`` s after the closing."""
    spread = 2.0 * math.sqrt(K / (RHO * C) * elapsed)
    ratio = math.erf((X_READ - LENGTH - GAP) / spread) / math.erf(LENGTH / spread)
    return T_HOT - (T_HOT - T_START) * ratio


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(2)

    def bar(x):
        """The row of cells whose left end is at ``x``."""
        a, b, c, d = (
            coords.add_node(p)
            for p in (
                [x, 0.0],
                [x + LENGTH, 0.0],
                [x + LENGTH, HEIGHT],
                [x, HEIGHT],
            )
        )
        bottom, top = pc.mesh.line(a, b, N, "SEG3"), pc.mesh.line(d, c, N, "SEG3")
        return pc.mesh.sweep(bottom, top, 1, "QUA8")

    def end(mesh, x):
        """The nodes of ``mesh`` on the vertical line at ``x``."""
        return pc.mesh.points_on_line(mesh, [x, 0.0], [x, HEIGHT])

    x_face = LENGTH + GAP
    first, second = bar(0.0), bar(x_face)
    bars = first | second
    outer_ends = end(first, 0.0) | end(second, x_face + LENGTH)
    every_node = pc.mesh.consolidate(pc.mesh.to_poi1(bars))
    hot_node = first.nearest_node([LENGTH, 0.0])
    face_node = second.nearest_node([x_face, 0.0])
    point = second.nearest_node([X_READ, 0.0])

    fes = pc.FiniteElementSpace(bars)
    conduction = pc.model.heat_conduction(fes)
    solid = pc.model.elasticity(fes, "plane_strain")
    cold = pc.model.dirichlet(outer_ends, conduction, "T")
    hot = pc.model.dirichlet(end(first, LENGTH), conduction, "T")
    face = pc.model.dirichlet(end(second, x_face), conduction, "T")
    model = (
        conduction
        | solid
        | cold
        | hot
        | pc.model.dirichlet(every_node, solid, "u_y")
        | pc.model.dirichlet(outer_ends, solid, "u_x")
    )
    materials = pc.element_field.material_field(
        model,
        [("k", K), ("cp", C), ("rho", RHO), ("E", E), ("nu", NU), ("alpha", ALPHA)],
    )
    cold_value = pc.NodeField(cold.multiplier_mesh(), ["imposed"]) + T_START
    hot_value = pc.NodeField(hot.multiplier_mesh(), ["imposed"]) + T_HOT
    face_value = pc.NodeField(face.multiplier_mesh(), ["imposed"]) + T_HOT

    def is_closed(displacement):
        return displacement.value(hot_node, "u_x") > CLOSED

    # Once the gap is closed, the facing end of the second bar is at 500 °C too.
    closed_gap = {
        "model": model | face,
        "loads": cold_value | hot_value | face_value,
    }

    def close_the_gap(_data, state):
        if is_closed(state.solution):
            return closed_gap

    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": cold_value | hot_value,
        "initial": {"temperature": pc.NodeField(bars, ["T"]) + T_START},
        "t_ref": T_START,
        "heat_scheme": "dupont",
        "hooks": {"after_step": close_the_gap},
    }
    pc.stepping.step_by_step(data)
    records = data["results"]
    t_closing = next(r["time"] for r in records if is_closed(r["displacement"]))

    def displacement(t, node):
        """u_x at ``node`` at the instant ``t``, in µm."""
        return records[TIMES.index(t)]["displacement"].value(node, "u_x") * 1e6

    temperatures = [record["temperature"].value(point, "T") for record in records]
    gaps = []
    for t, temperature in zip(TIMES, temperatures, strict=True):
        if t > t_closing:
            expected = file_solution(t - t_closing)
            gaps.append(100.0 * abs(expected - temperature) / expected)

    if out:
        computed = list(zip(TIMES, temperatures, strict=True))
        solution = [
            (t, T_START if t <= t_closing else file_solution(t - t_closing))
            for t in TIMES
        ]
        curves = pc.Evolution.empty()
        for points in (computed, solution):
            curves = curves | pc.SubEvolution(points)
        curves.plot(
            x_label="t (s)",
            y_label="T (°C)",
            title="thme2 — T in the second bar (zone 0: pyrucast; 1: the file's solution)",
            save=os.path.join(out, "T.svg"),
        )
    return {
        "t_closing": t_closing,
        "u_hot_80": displacement(80.0, hot_node),
        "u_hot_150": displacement(150.0, hot_node),
        "T_20": temperatures[TIMES.index(t_closing + 19.5)],
        "T_40": temperatures[TIMES.index(t_closing + 39.5)],
        "T_60": temperatures[TIMES.index(t_closing + 59.5)],
        "u_face_60": displacement(t_closing + 59.5, face_node),
        "mean_gap": sum(gaps) / len(gaps),
    }


if __name__ == "__main__":
    print(main("."))
