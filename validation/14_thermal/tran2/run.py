"""tran2 — a cylinder heated in its lower part and cooled by its side, TRI6.

Problem ("Valentin's problem"): a solid cylinder of radius 1 and height 10 is at
T = 1 when a volume source Q = 1 starts in its lower part, z < 4. Its side
exchanges heat with a medium at T = 1 (h = 10), its upper face is held at T = 1,
its lower face is insulated; k = ρ·c = 1. Reference: the exact solution (a series
of Bessel functions) for the highest temperature, reached at the bottom of the
axis, at t = 0.1, 0.6 and 1.3, and for T on the axis at the top of the heated part
and on the side at the bottom, at t = 0.6.

Mesh and times: the boundary lines of the `.dgibi` file, in axisymmetry — 4 TRI6
along the radius, 5 along the heated height and 8 above, the inside being a free
mesh; steps of 0.1 up to 1.3, by the implicit scheme (θ = 1).

Running::

    python validation/14_thermal/tran2/run.py
"""

import os

import pyrucast as pc

RADIUS, HEIGHT, HEATED = 1.0, 10.0, 4.0
K, RHO, C = 1.0, 1.0, 1.0
H, T_EXT = 10.0, 1.0
T_TOP = 1.0
SOURCE = 1.0
T_START = 1.0
N_RADIUS, N_HEATED, N_ABOVE = 4, 5, 8
TIMES = [i / 10 for i in range(14)]
READ_AT = (0.1, 0.6, 1.3)

# The highest temperature at the times 0.1, 0.2, ... 1.3: the exact solution, and
# the values given in the `.dgibi` file.
# fmt: off
EXACT = [
    1.097748, 1.172609, 1.220650, 1.250644, 1.269306, 1.280910, 1.288124,
    1.292608, 1.295393, 1.297123, 1.298196, 1.298862, 1.299275,
]
DGIBI = [
    1.076, 1.135, 1.179, 1.212, 1.236, 1.253, 1.266,
    1.276, 1.282, 1.287, 1.290, 1.293, 1.295,
]
# fmt: on


def main(out: str | None = None) -> dict[str, float]:
    # The corners, named as in the `.dgibi` file.
    coords = pc.Coords.axisymmetric()
    a = coords.add_node([0.0, HEIGHT])
    b = coords.add_node([RADIUS, HEIGHT])
    c = coords.add_node([RADIUS, 0.0])
    d = coords.add_node([0.0, 0.0])
    e = coords.add_node([RADIUS, HEATED])
    f = coords.add_node([0.0, HEATED])
    middle = pc.mesh.line(e, f, N_RADIUS)
    heated_contour = pc.mesh.consolidate(
        pc.mesh.line(d, c, N_RADIUS)
        | pc.mesh.line(c, e, N_HEATED)
        | middle
        | pc.mesh.line(f, d, N_HEATED)
    )
    upper_contour = pc.mesh.consolidate(
        pc.mesh.invert(middle)
        | pc.mesh.line(e, b, N_ABOVE)
        | pc.mesh.line(b, a, N_RADIUS)
        | pc.mesh.line(a, f, N_ABOVE)
    )
    # Zone 0 is the heated part.
    cylinder = pc.mesh.to_quadratic(
        pc.mesh.triangulate_surface(heated_contour, "TRI3")
        | pc.mesh.triangulate_surface(upper_contour, "TRI3")
    )
    side = pc.mesh.elements_on(
        pc.mesh.border(cylinder),
        pc.mesh.points_on_cylinder(cylinder, [0.0, 0.0], [0.0, HEIGHT], RADIUS),
    )
    top = pc.mesh.points_on_plane(cylinder, [0.0, HEIGHT], [0.0, 1.0])

    fes = pc.FiniteElementSpace(cylinder)
    conduction = pc.model.heat_conduction(fes)
    held = pc.model.dirichlet(top, conduction, "T")
    model = (
        conduction
        | held
        | pc.model.boundary_transfer(pc.FiniteElementSpace(side), conduction, ["T"])
        | pc.model.flux(fes[:1], conduction, "q")
    )
    materials = pc.element_field.material_field(
        model,
        [
            ("k", K),
            ("rho", RHO),
            ("cp", C),
            ("h_T", H),
            ("a_ext_T", T_EXT),
            ("phi_q", SOURCE),
        ],
    )
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "loads": pc.NodeField(held.multiplier_mesh(), ["imposed"]) + T_TOP,
        "initial": {"temperature": pc.NodeField(cylinder, ["T"]) + T_START},
        "heat_scheme": "linear",
    }
    pc.stepping.step_by_step(data)
    temperatures = [record["temperature"] for record in data["results"]]
    highest = [field.max("T") for field in temperatures]

    if out:
        curves = pc.Evolution.empty()
        for values in (highest[1:], EXACT, DGIBI):
            curves = curves | pc.SubEvolution(list(zip(TIMES[1:], values, strict=True)))
        curves.plot(
            x_label="t",
            y_label="highest T",
            title="tran2 — zone 0: pyrucast; 1: exact; 2: values of the .dgibi file",
            save=os.path.join(out, "T.svg"),
        )
    middle_time = temperatures[TIMES.index(0.6)]
    return {
        **{f"T_max_{t}": highest[TIMES.index(t)] for t in READ_AT},
        "T_F_0.6": middle_time.value(f, "T"),
        "T_C_0.6": middle_time.value(c, "T"),
    }


if __name__ == "__main__":
    print(main("."))
