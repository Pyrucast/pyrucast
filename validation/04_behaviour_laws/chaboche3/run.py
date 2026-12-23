"""chaboche3 — blocked thermal expansion of a Chaboche viscoplastic cube ("Satoh" test), HEX8.

Problem: a unit cube held by u_z = 0 on z = 0 and z = 1, by u_x = 0 on x = 0
and by u_y = 0 on y = 0, is heated from 20 to 600 °C in 5.8 s, then cooled to
20 °C in 58 s. It can only expand sideways: the blocked expansion along z
becomes a stress σ_zz, compression then tension, limited by the viscoplastic
flow. The law is Chaboche's, with one Armstrong-Frederick back stress and a
saturating isotropic hardening, and all its constants vary with the
temperature. Reference: σ_zz at the 175 computed instants, by SiDoLo, a
program that integrates the law at one material point.

The Cast3M data map to pyrucast's as SIGY → k, K → K, N → n, A·C → C_1,
C → gamma_1, B → b, Q → Q. Everything is uniform in the cube: the stress is
read at the first Gauss point.

Mesh: the `.dgibi` file's — one HEX8.

Running::

    python validation/04_behaviour_laws/chaboche3/run.py
"""

import os

import pyrucast as pc

NU, ALPHA = 0.3, 20e-6
T_COLD, T_HOT = 20.0, 600.0  # °C
# Linear in T between the values at T_COLD and T_HOT.
LINEAR_LAWS = {
    "E": (190e9, 140e9),
    "k": (82e6, 6e6),  # SIGY
    "K": (151e6, 150e6),
    "n": (24.0, 12.0),
    "gamma_1": (2800.0, 300.0),  # C
    "b": (8.0, 10.0),
    "Q": (60e6, 80e6),
}
A = (58e6, 82.7e6)  # C_1 = A·C, a product of two linear laws
T_STEP = 5.0  # °C, C_1 is tabulated at every temperature the computation meets

HEATING_END = 5.8  # s
COOLING_RATE = 10.0  # °C/s
# 58 steps of 0.1 s, then 116 steps of 0.5 s.
TIMES = [0.1 * i for i in range(59)] + [HEATING_END + 0.5 * i for i in range(1, 117)]

# σ_zz (MPa) at each of TIMES, by SiDoLo: the file `chaboche3.txt` of Cast3M.
# fmt: off
REFERENCE = [
    0.0, -37.828, -75.31, -112.45, -149.24, -184.41, -201.41, -213.17, -222.06, -228.34,
    -232.45, -234.88, -236.1, -236.48, -236.29, -235.74, -234.93, -233.97, -232.91, -231.77,
    -230.58, -229.35, -228.09, -226.81, -225.49, -224.17, -222.8, -221.45, -220.04, -218.64,
    -217.19, -215.74, -214.24, -212.73, -211.17, -209.59, -207.97, -206.3, -204.6, -202.84,
    -201.04, -199.17, -197.25, -195.26, -193.19, -191.03, -188.79, -186.44, -183.97, -181.37,
    -178.63, -175.73, -172.64, -169.34, -165.8, -161.98, -157.85, -153.35, -148.42, -120.57,
    -106.68, -92.877, -78.988, -65.013, -50.951, -36.804, -22.57, -8.2552, 5.9841, 17.675,
    23.708, 28.324, 33.01, 37.864, 42.879, 48.037, 53.322, 58.717, 64.206, 69.774,
    75.407, 81.09, 86.809, 92.548, 98.295, 104.04, 109.76, 115.44, 121.08, 126.66,
    132.16, 137.57, 142.88, 148.08, 153.15, 158.08, 162.86, 167.48, 171.93, 176.2,
    180.29, 184.18, 187.87, 191.35, 194.64, 197.72, 200.6, 203.29, 205.78, 208.09,
    210.22, 212.18, 213.99, 215.64, 217.17, 218.57, 219.85, 221.04, 222.13, 223.15,
    224.09, 224.97, 225.8, 226.58, 227.31, 228.01, 228.7, 229.36, 229.99, 230.62,
    231.23, 231.82, 232.41, 232.99, 233.57, 234.14, 234.71, 235.28, 235.84, 236.41,
    236.97, 237.54, 238.1, 238.67, 239.23, 239.8, 240.36, 240.93, 241.5, 242.07,
    242.64, 243.21, 243.78, 244.35, 244.92, 245.5, 246.07, 246.64, 247.22, 247.79,
    248.36, 248.94, 249.51, 250.08, 250.66, 251.23, 251.81, 252.38, 252.96, 253.53,
    254.11, 254.68, 255.26, 255.82, 256.4,
]
# fmt: on
READ_AT = {
    "szz_heating_420": 4.0,
    "szz_hot_600": 5.8,
    "szz_cooling_555": 10.3,
    "szz_cooling_340": 31.8,
    "szz_end": 63.8,
}


def temperature_at(t: float) -> float:
    if t < HEATING_END:
        return T_COLD + (T_HOT - T_COLD) * t / HEATING_END
    return T_HOT - COOLING_RATE * (t - HEATING_END)


def main(out: str | None = None) -> dict[str, float]:
    coords = pc.Coords(3)
    a = coords.add_node([0.0, 0.0, 0.0])
    b = coords.add_node([1.0, 0.0, 0.0])
    square = pc.mesh.extrude(pc.mesh.line(a, b, 1), [0.0, 1.0, 0.0], 1)
    cube = pc.mesh.extrude(square, [0.0, 0.0, 1.0], 1)
    x0 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    y0 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    z0 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    z1 = pc.mesh.points_on_plane(cube, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0])

    fes = pc.FiniteElementSpace(cube)
    law = pc.model.viscoplasticity_chaboche(fes, "full_3d")
    model = (
        law
        | pc.model.dirichlet(x0, law, "u_x")
        | pc.model.dirichlet(y0, law, "u_y")
        | pc.model.dirichlet(z0, law, "u_z")
        | pc.model.dirichlet(z1, law, "u_z")
    )
    materials = pc.element_field.material_field(model, [("nu", NU), ("alpha", ALPHA)])

    c = LINEAR_LAWS["gamma_1"]
    c_1 = []
    for i in range(int((T_HOT - T_COLD) / T_STEP) + 1):
        temperature = T_COLD + T_STEP * i
        s = (temperature - T_COLD) / (T_HOT - T_COLD)
        c_1.append(
            (temperature, (A[0] + s * (A[1] - A[0])) * (c[0] + s * (c[1] - c[0])))
        )
    laws = pc.Evolution(
        c_1, abscissa_type="T", ordinate_type="C_1", out_of_range="clamp"
    )
    for name, (cold, hot) in LINEAR_LAWS.items():
        laws = laws | pc.Evolution(
            [(T_COLD, cold), (T_HOT, hot)],
            abscissa_type="T",
            ordinate_type=name,
            out_of_range="clamp",
        )

    temperatures = [temperature_at(t) for t in TIMES]
    heating = pc.Evolution(
        [
            (t, pc.ElementField(law.fespace(), [("T", temperature)]))
            for t, temperature in zip(TIMES, temperatures)
        ],
        abscissa_type="t",
    )
    data = {
        "model": model,
        "times": TIMES,
        "materials": materials,
        "material_laws": laws,
        "variables": heating,
        "t_ref": T_COLD,
    }
    pc.stepping.step_by_step(data)

    stresses = [
        record["behaviour"][0].value(0, 0, "sigma_zz") / 1e6
        for record in data["results"]
    ]
    gaps = [
        abs(stress - expected)
        for stress, expected in zip(stresses, REFERENCE, strict=True)
    ]
    values = {"gap_max": max(gaps) / max(abs(expected) for expected in REFERENCE)}
    for key, instant in READ_AT.items():
        for t, stress in zip(TIMES, stresses):
            if abs(t - instant) < 1e-9:
                values[key] = stress
    values["p_end"] = data["results"][-1]["behaviour"][0].value(0, 0, "p")

    if out:
        (
            pc.SubEvolution(list(zip(TIMES, REFERENCE)))
            | pc.SubEvolution(list(zip(TIMES, stresses)))
        ).plot(
            x_label="t (s)",
            y_label="σ_zz (MPa)",
            title="chaboche3 — reference (zone 0) and pyrucast (zone 1)",
            save=os.path.join(out, "sigma_zz.svg"),
        )
    return values


if __name__ == "__main__":
    print(main("."))
