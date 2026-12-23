"""The validation cases of `validation/`: each computed case meets its tolerance.

Every folder of `validation/` holding a `run.py` reproduces a case of Cast3M's
"Annotated Testing Files" or another of its test files (`.dgibi`). This test runs
each script and compares its values with the case's references and tolerances,
with the very check that writes the verdicts of `validation/README.md`
(`validation/make_document.py`).

A case known to miss its tolerance is listed in `EXPECTED_FAILURES`, with the
reason: the improvement point of pyrucast it waits for. It must keep failing —
once it passes, it leaves the list.
"""

import importlib.util
import pathlib
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2] / "validation"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DOCUMENT = _load(ROOT / "make_document.py", "validation_make_document")
CASES = sorted(p.parent for p in ROOT.glob("*/*/run.py"))

EXPECTED_FAILURES = {
    "elas2": "on the `.dgibi` file's mesh, pyrucast's DKT is 3.2e-4 from Cast3M's "
    "(issue #26); the criterion (6e-4) leaves Cast3M itself 1e-4 of margin",
    "elas14": "the thick shell on TRI3 locks in shear when the plate is thin",
    "nafems-le3": "the QUA4 shells are far too stiff on a coarse doubly curved mesh",
    "nafems-le3-ortho": "the same as nafems-le3",
    "grot1": "Hooke's law reads a total strain, not Truesdell's stress rate as in "
    "Cast3M: 13 % apart at 10 % of elastic stretch",
    "plas5": "the two-surface Drucker-Prager stays on its initial surface",
    "plas7": "a stress read at a node in one cell shows the locked QUA4's "
    "oscillation (no nodal averaging, no B-bar)",
    "plas9": "the two-surface Drucker-Prager does not soften with K_L = K",
    "chaboche2": "no sub-stepping at the Gauss points: 1 % off with 10 s steps",
    "solvmec_03": "no sub-stepping at the Gauss points: with 10 s steps the force is 2 to "
    "6 % off in relaxation, and the gap is proportional to the step",
    "thgdep1": "`coherence` computes the heat of every pass on the shape of the start "
    "of the step: the temperature is one step late on the deformed square",
    "gdef2": "the plastic strain is subtracted from the Hencky strain ½ ln C, whose "
    "axes turn in shear: the stress is 20 % too low at a shear of 2 and falls beyond 2.8",
    "chaboche3": "the Chaboche laws keep the stresses X and R when the temperature "
    "changes, instead of computing them again: 16 % off, and smaller steps do not help",
    "dynacontact": "the time scheme does not correct the velocities after a shock on a "
    "unilateral support: the energy grows, and smaller steps do not help",
}


def test_expected_failures_are_computed_cases():
    names = {folder.name for folder in CASES}
    assert set(EXPECTED_FAILURES) <= names


@pytest.mark.parametrize("folder", CASES, ids=lambda p: p.name)
def test_case_meets_its_tolerance(folder):
    case = tomllib.loads((folder / "case.toml").read_text(encoding="utf-8"))
    script = _load(folder / "run.py", f"validation_{folder.name.replace('-', '_')}")
    values = script.main(None)
    refs = DOCUMENT.references(case, folder)
    checked, failures = DOCUMENT.check(case, values, refs)
    assert checked, f"{folder.name}: no quantity carries a tolerance"
    if folder.name in EXPECTED_FAILURES:
        assert failures, (
            f"{folder.name} now meets its tolerance: remove it from EXPECTED_FAILURES"
        )
    else:
        assert not failures, failures
