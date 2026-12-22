"""The acceleration of the iterations, on residuals written by hand."""

import math

import pyrucast as pc
import pytest
from pyrucast.stepping.anderson import anderson_correction


def test_a_direction_the_others_contain_is_left_out():
    """Four residuals at one node, in the plane: two directions span it, the
    third is only round-off. The correction is the one that cancels the last
    residual with two directions — solved here on its own —, and moving a
    residual by a few units in the last place does not change it."""
    c = pc.Coords(2)
    node = c.add_node([0.0, 0.0])
    support = pc.mesh.poi1_from_nodes([node])

    def force(x, y):
        field = pc.NodeField(support, ["f_x", "f_y"])
        field[0].set_value(node, "f_x", x)
        field[0].set_value(node, "f_y", y)
        return field

    oldest, f2, f1, f0 = (
        (0.84379, 0.41226),
        (0.86128, 0.41892),
        (0.87540, 0.42382),
        (0.88509, 0.42645),
    )
    # x₁ (F₁ − F₀) + x₂ (F₂ − F₀) = −F₀, by Cramer's rule.
    (ax, ay), (bx, by) = ((g[0] - f0[0], g[1] - f0[1]) for g in (f1, f2))
    det = ax * by - ay * bx
    x1 = (-f0[0] * by + f0[1] * bx) / det
    x2 = (-ax * f0[1] + ay * f0[0]) / det
    expected = [(x1 + x2) * f0[k] + x2 * f1[k] for k in range(2)]

    for shift in range(-50, 51):
        moved = (f0[0] + shift * math.ulp(f0[0]), f0[1])
        residuals = [force(*f) for f in (oldest, f2, f1, moved)]
        correction = anderson_correction(residuals[1:], residuals)
        for name, value in zip(("f_x", "f_y"), expected, strict=True):
            assert correction.value(node, name) == pytest.approx(value, rel=1e-6)
