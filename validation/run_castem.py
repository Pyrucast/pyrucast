"""Run the Cast3M 2026 `.dgibi` file of every validation case and store the probed values.

The `.dgibi` file named by `dgibi` in `case.toml` is copied from the Cast3M installation
into a temporary folder. Before its first line holding `FIN;` (or `'FIN';`)
alone, where Cast3M stops, or before the first line matching `castem_anchor`
(a regular expression, given for the case or for one quantity), one line per
quantity prints the Gibiane expression `castem_probe` with 16 digits, and
`reference_probe` when the reference is a formula the `.dgibi` file evaluates. A
line placed in a loop of the file prints at every pass: `castem_pass` tells which
one to keep, the last by default. `castem_replace` lists pairs [old, new] of texts
replaced in the file first, for a file that computes only its first steps unless
told otherwise (`["complet = faux", "complet = vrai"]`). `castem_before` lists the
files to run first, as they are, in the same folder, for a file that restores what
another one saves. The printed values are stored in `castem2026.json` (`values`
and `references`).

Needs Cast3M 2026: the launcher is `$CASTEM26`, or
`/opt/CASTEM2026/bin/castem26` by default.

Running::

    python validation/run_castem.py            # every case with a `.dgibi` file
    python validation/run_castem.py elas8 ...  # only these cases
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent
CASTEM = pathlib.Path(os.environ.get("CASTEM26", "/opt/CASTEM2026/bin/castem26"))
DGIBI = CASTEM.parent.parent / "dgibi"
TIMEOUT = 3600
PROBE = re.compile(r"^@@PROBE (\S+)=\s*(\S+)\s*$", re.MULTILINE)
# Prefix of the probes of `reference_probe`: a reference the `.dgibi` file computes.
REF = "ref:"


def probed_dgibi(case):
    """The `.dgibi` file's text with the probe lines inserted."""
    text = (DGIBI / case["dgibi"]).read_bytes().decode("latin-1")
    for old, new in case.get("castem_replace", []):
        if old not in text:
            raise ValueError(f"{case['dgibi']}: no text {old!r} to replace")
        text = text.replace(old, new)
    # Not `splitlines`: it would also cut at the byte 0x85 (U+0085 in latin-1).
    lines = text.split("\n")
    default = case.get("castem_anchor", r"\s*'?FIN'?\s*;\s*")
    probes = {}  # line number -> the lines inserted before it
    for q in case["quantity"]:
        pattern = re.compile(q.get("castem_anchor", default), re.IGNORECASE)
        at = next((i for i, line in enumerate(lines) if pattern.fullmatch(line)), None)
        if at is None:
            raise ValueError(f"{case['dgibi']}: no line matches {pattern.pattern}")
        for field, key in (
            ("castem_probe", q["key"]),
            ("reference_probe", REF + q["key"]),
        ):
            if field in q:
                probes.setdefault(at, []).append(
                    f"MESS (CHAI 'FORMAT' '(1PE23.15)' '@@PROBE {key}=' ({q[field]}));"
                )
    probed = []
    for i, line in enumerate(lines):
        probed += probes.get(i, []) + [line]
    return "\n".join(probed) + "\n"


def launch(name, folder):
    """What Cast3M prints when it runs the file `name` of `folder`."""
    proc = subprocess.run(
        [str(CASTEM), name],
        cwd=folder,
        # After an error Cast3M reads its next data from the terminal: an
        # empty input ends the run instead of waiting.
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=TIMEOUT,
        check=False,
    )
    return proc.stdout.decode("latin-1")


def run(case):
    """Run the probed `.dgibi` file; returns the record stored in `castem2026.json`."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        try:
            for name in case.get("castem_before", []):
                shutil.copy(DGIBI / name, folder)
                launch(name, folder)
            (folder / case["dgibi"]).write_bytes(probed_dgibi(case).encode("latin-1"))
            out = launch(case["dgibi"], folder)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "message": f"over {TIMEOUT} s", "values": {}}
    printed = {}
    for key, value in PROBE.findall(out):
        try:
            number = float(value.replace("D", "E"))
        except ValueError:
            # An undefined Gibiane name prints as a word: no value.
            continue
        printed.setdefault(key, []).append(number)
    values = {}
    references = {}
    for q in case["quantity"]:
        for store, key in ((values, q["key"]), (references, REF + q["key"])):
            passes = printed.get(key, [])
            kept = q.get("castem_pass", len(passes))
            if 0 < kept <= len(passes):
                store[q["key"]] = passes[kept - 1]
    expected = [q["key"] for q in case["quantity"] if "castem_probe" in q]
    expected += [REF + q["key"] for q in case["quantity"] if "reference_probe" in q]
    found = set(values) | {REF + key for key in references}
    missing = [key for key in expected if key not in found]
    record = {"status": "ok", "message": "", "values": values}
    if references:
        record["references"] = references
    if missing:
        errors = sorted(set(re.findall(r"\*+ +ERREUR +\d+ .*", out)))
        record["status"] = "incomplete"
        record["message"] = f"no value for {', '.join(missing)}; " + " / ".join(
            e.strip() for e in errors if "ERREUR 0 " not in e
        )
    return record


def main():
    wanted = set(sys.argv[1:])
    for path in sorted(ROOT.glob("*/*/case.toml")):
        case = tomllib.loads(path.read_text(encoding="utf-8"))
        if wanted and case["name"] not in wanted:
            continue
        if not case.get("dgibi"):
            continue
        if not any("castem_probe" in q for q in case.get("quantity", [])):
            continue
        record = run(case)
        text = json.dumps(record, indent=2) + "\n"
        (path.parent / "castem2026.json").write_text(text, encoding="utf-8")
        print(
            f"{case['name']}: {record['status']} {record['values']} {record['message']}"
        )


if __name__ == "__main__":
    main()
