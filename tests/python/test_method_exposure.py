"""Guard for the rule "the verb also exposed as a method".

`CONVENTIONS.md` § "The verb also exposed as a method": a free function is
**also** a method of its subject if (1) its first argument is the subject,
(2) it returns a container, (3) it makes sense for every instance of the type.
This test reads the stub — hence no list of functions to keep by hand — and
checks that the projection is complete: every function meeting (1) and (2)
carries a method, unless it appears below with its reason.

Adding a function here demands a written reason. That is the price of the
exception, and it is deliberate.
"""

import pathlib
import re

import pyrucast

CONTAINERS = {
    "Mesh",
    "SubMesh",
    "FiniteElementSpace",
    "SubFiniteElementSpace",
    "Model",
    "SubModel",
    "Matrix",
    "SubMatrix",
    "NodeField",
    "SubNodeField",
    "ElementField",
    "SubElementField",
    "Evolution",
    "SubEvolution",
}

# The four field flavours, for the polymorphic operators (`typing.Any`).
FIELDS = ["NodeField", "SubNodeField", "ElementField", "SubElementField"]

# Methods that do not carry **their free function's** documentation — each
# with the reason that forces it.
OWN_DOC = {
    "select": (
        "polymorphic operator: the method is born of one function per flavour, "
        "documented for that receiver alone, not of the free function returning `Any`"
    ),
    "mask": "same — the product is determined by the receiver's flavour",
    "project": "same — a nodal field is interpolated, a field at the Gauss points is fitted cell by cell",
}

# The "See …" pointers the stub is still allowed to carry: **none**. A pointer is
# dead text in the `.pyi` the IDEs read, so a method written by hand — even
# `merge_nodes`, whose `Py<Self>` receiver keeps it out of `#[py_op]` — copies
# its free function's documentation instead of pointing at it.
POINTERS_IN_THE_STUB = []

# The binding's sources, for checking the pointers' targets.
OPS_RS = pathlib.Path(__file__).resolve().parents[2] / "src" / "py" / "ops"

# Free function -> method name, when the name changes because the method must
# carry the qualifier the module supplied to the function.
RENAMED = {
    "stiffness": "stiffness_matrix",
    "mass": "mass_matrix",
    "geometric": "geometric_matrix",
    "tangent": "tangent_matrix",
    "sub_material_field": "material_field",
    "consolidate_mesh": "consolidate",
    "consolidate_node": "consolidate",
    "consolidate_element": "consolidate",
    # Flat names of the extension: `_pyrucast` being flat, `node_field.mask` and
    # `element_field.mask` register there under distinct names.
    "mask_node": "mask",
    "mask_element": "mask",
    "restrict_fespace": "restrict",
    "restrict_model": "restrict",
    "restrict_node": "restrict",
    "restrict_like_node": "restrict_like",
    "restrict_element": "restrict",
    "restrict_like_element": "restrict_like",
}

# Whole Python modules without a method, with the reason. The waiver holds by
# **construction** — it holds for every function of the module, those to come
# included — and that is what sets it apart from a name-by-name exclusion.
NO_METHOD_MODULES = {
    "model": (
        "condition (1): the first argument is the **support** the model covers "
        "(the FE space, or the meshes a constraint relates), not a subject being "
        "transformed. `fes.heat_conduction()` would have every FE space promise "
        "the catalogue's 28 physics."
    ),
}

# Without a method, with the reason. Condition (3) unless stated otherwise.
NO_METHOD = {
    "deformation": "requires displacement components u_x/u_y/u_z",
    "beam_deformation": "requires displacements and rotations",
    "shell_deformation": "requires the six shell DOFs, and the formulation",
    "thermal_strain": "requires a temperature, and alpha in the material",
    "von_mises": "requires the stress components sigma_* of its model's dimension",
    "stress_measure": "requires a stress named after its measure (sigma_*, tau_*, P_*, "
    "S_* or T_*) and a deformation gradient F_*",
    "rotate_frame": "turns the material axes V1*/V2* of a material field, and requires a "
    "deformation gradient F_*",
    "merge": "symmetric — `a | b` is already its form",
    "psca": "symmetric — order does not matter",
    "tensor_dot": "two tensors, neither the subject of the other — like xty",
    "tensor_ddot": "symmetric — order does not matter",
    "project_on_basis_matrix": "requires the unknowns the modes' pairs name (u_x, f_x…)",
    "project_on_basis_node": "requires the duals the modes' pairs name (f_x…)",
    "recombine": "requires the modal coordinate alpha",
}

PYI = pathlib.Path(pyrucast.__file__).parent / "_pyrucast" / "__init__.pyi"


def free_functions():
    """(name, subject type, return type) of the stub's free functions."""
    for name, args, ret in re.findall(
        r"^def (\w+)\((.*?)\) -> ([^:]+):", PYI.read_text(), re.MULTILINE
    ):
        parts = [a.strip() for a in args.split(",") if a.strip()]
        if not parts:
            continue
        m = re.match(r"\w+:\s*(?:typing\.Any|([\w.]+))", parts[0])
        if not m:
            continue
        first = m.group(1) or "Any"
        ret = ret.strip()
        if first not in CONTAINERS and first != "Any":
            continue
        if ret not in CONTAINERS and ret != "typing.Any":
            continue
        yield name, first, ret


def subjects(first):
    """A subject's concrete types — four for a polymorphic operator."""
    return FIELDS if first == "Any" else [first]


def excluded_by_module():
    """The names covered by a whole-module waiver."""
    return {
        name
        for module in NO_METHOD_MODULES
        for name in getattr(pyrucast, module).__all__
    }


def test_every_eligible_operator_is_also_a_method():
    by_module = excluded_by_module()
    missing = []
    for name, first, _ret in free_functions():
        if name in NO_METHOD or name in by_module:
            continue
        method = RENAMED.get(name, name)
        for cls in subjects(first):
            if not hasattr(getattr(pyrucast, cls), method):
                missing.append(f"{cls}.{method}  (← {name})")
    assert not missing, "eligible operators without a method:\n  " + "\n  ".join(
        missing
    )


def test_exclusions_are_documented_and_real():
    """Every exclusion must carry a reason and target an existing function."""
    names = {name for name, _, _ in free_functions()}
    for fn, reason in NO_METHOD.items():
        assert reason.strip(), f"{fn}: exclusion without a written reason"
        assert fn in names, f"{fn}: stale exclusion, the function no longer exists"


def test_module_exclusions_are_documented_and_real():
    """A module waiver must target a living module that needs it.

    "Needs it" = at least one of its functions would be eligible under
    conditions (1) and (2) without it. A module where no function is eligible
    any more would see its waiver become noise, and this test reports it.
    """
    eligible = {name for name, _, _ in free_functions()}
    for module, reason in NO_METHOD_MODULES.items():
        assert reason.strip(), f"{module}: waiver without a written reason"
        names = set(getattr(pyrucast, module).__all__)
        assert names, f"{module}: waiver on an empty module"
        assert names & eligible, (
            f"{module}: stale waiver, none of its functions is eligible "
            "for the projection into a method any more"
        )


def test_renames_point_to_existing_functions():
    names = {name for name, _, _ in free_functions()}
    stale = [fn for fn in RENAMED if fn not in names]
    assert not stale, f"stale renames: {stale}"


def test_methods_carry_the_doc_of_their_function():
    """A derived method displays its free function's documentation.

    That is what `#[py_op]` and `impl_field_transform_pymethod!` won: the text
    is written once, on the function, and **copied** onto the method — so
    `help()` and the IDEs' stub show it in full. A "See …" pointer coming back
    here would be a regression of the displayed help, invisible otherwise since
    the code would compile all the same.

    The test starts from the stub, hence from no hand-kept list: it confronts
    every free function with the method of the same, or renamed, name.
    """
    missing = []
    for name, first, _ret in free_functions():
        method = RENAMED.get(name, name)
        if method in OWN_DOC:
            continue
        expected = getattr(pyrucast._pyrucast, name).__doc__
        if not expected:
            continue
        for cls in subjects(first):
            carried = getattr(getattr(pyrucast, cls), method, None)
            if carried is None or carried.__doc__ == expected:
                continue
            missing.append(f"{cls}.{method}  (← {name}): {carried.__doc__!r:.60}")
    assert not missing, (
        "methods that do not display their function's doc:\n  " + "\n  ".join(missing)
    )


def test_no_pointer_survives_in_the_stub():
    """No docstring of the stub boils down to "See …".

    That is what Pylance and PyCharm read: a pointer there is dead text, for
    want of a link mechanism. The count is bounded by the hand-written methods
    alone, and it can only shrink.
    """
    left = re.findall(r"See `pyrucast\.[\w.]+`", PYI.read_text())
    assert len(left) <= len(POINTERS_IN_THE_STUB), (
        f"{len(left)} pointers in the stub, {len(POINTERS_IN_THE_STUB)} "
        f"expected at most: {sorted(set(left))}"
    )


def test_every_pointer_aims_at_a_living_target():
    """A pointer "See `pyrucast.X.Y`" must target something that exists.

    Nothing checked it, and twelve pointers pointed into the void for months:
    `field.mask` after the verb moved to `node_field` and `element_field`,
    `field.filter_components` and `field.rename_component`, which never had a
    free function at all. The code compiled, the tests passed, and the user read
    the name of a non-existent function on hover.
    """
    dead = []
    for source in sorted(OPS_RS.glob("*.rs")):
        for line, text in enumerate(source.read_text().split("\n"), 1):
            m = re.search(r"/// See `pyrucast\.(\w+)\.(\w+)`\.", text)
            if not m:
                continue
            module, verb = m.groups()
            if getattr(getattr(pyrucast, module, None), verb, None) is None:
                dead.append(f"{source.name}:{line} → pyrucast.{module}.{verb}")
    assert not dead, "pointers to a target that does not exist:\n  " + "\n  ".join(dead)


def test_chaining_actually_works():
    """A concrete case from end to end: what the rule is for."""
    c = pyrucast.Coords(dim=2)
    a = c.add_node([0.0, 0.0])
    b = c.add_node([1.0, 0.0])
    d = c.add_node([0.0, 1.0])
    e = c.add_node([1.0, 1.0])
    quad = pyrucast.mesh.sweep(
        pyrucast.mesh.line(a, b, 1), pyrucast.mesh.line(d, e, 1), 1
    )
    # Method after method: the free form would nest three
    # calls to read from the inside out.
    contour = quad.border().consolidate()
    assert contour.cell_count == 4

    xs = quad.positions(["X"])
    right = xs.select(ge=1.0)  # nodal field → Mesh: the module follows the output
    assert right.cell_count == 2  # two POI1, the nodes at x = 1

    # Renaming and filtering components chain too.
    assert xs.rename_component("X", "abscissa").components() == ["abscissa"]
