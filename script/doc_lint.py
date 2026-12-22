#!/usr/bin/env python3
"""Documentation guards — nine checks, no compilation.

Called by `script/check_doc.{sh,ps1}`, after `cargo doc` and `mdbook build`
(whose outputs it reads). The rules it enforces are written in `CONVENTIONS.md`, part
"Documentation et tests", and told in
`book/src/developper/documentation-et-tests.md`.

1. `includes`   — every `{{#include}}` of the book resolves: file, anchor, and
                  a non-empty text. This is the most important guard, because
                  nothing else guards the carrying mechanism: a missing anchor
                  yields an **empty** block, exit code 0, without a word.

2. `fences`     — no page owns code: every `rust`/`python` block contains an
                  include, without exception.
3. `symboles`   — the prose cites no vanished symbol. Nothing else covers a
                  paragraph, and that is where three of the nine errors found
                  in August 2026 were.
4. `doctests`   — Rust coverage ratchet: a new public item carries its
                  example, and the existing debt can only shrink. No doctest
                  of `src/` or `macros/src/` is marked `ignore`, which the
                  ratchet would count as an example.
5. `api-python` — the Python counterpart, at a looser granularity: every
                  public entry is **cited** by an executed example of the book
                  (`tests/python/test_doc_*.py`). Python docstrings being
                  written in the `///` of `src/py/`, one doctest per item
                  would cost a home-made collector; citation gives the same
                  non-regression guarantee for twenty lines.
6. `equations`  — every equation reaches MathJax as written. mdBook runs
                  Markdown first, which eats a `\\{`, reads a line `=` as a
                  heading, turns a prime into a curly quote — 99 equations
                  out of 1181 were damaged in October 2026, without a word.

7. `reference`  — the generated operator reference is whole: every public
                  function is rendered once and listed once in the thematic
                  summary, and every name a directive or an example anchor
                  writes designates a function that exists
                  (`script/book_pyapi.py`). The built table of contents
                  carries the version declared in `Cargo.toml`.
8. `stub`       — the committed `.pyi` says what the installed module says:
                  names, parameters, docstrings. The reference is read from
                  the stub, so a stale stub is a stale book.
9. `docstrings` — the writing rule of a docstring (CONVENTIONS.md): a first
                  line that fits a row of the summary, known sections in
                  order, every parameter cited. Ratchet, like `api-python`.

Every waiver ledger carries a **reason** and its hygiene test, which fails on
a stale entry — the pattern of
`tests/python/test_mirror_completeness.py`, reused rather than reinvented.

    python script/doc_lint.py            # everything
    python script/doc_lint.py includes   # a single check
    python script/doc_lint.py --ratchet         # rewrites doc_coverage.txt
    python script/doc_lint.py --ratchet-python  # rewrites python_coverage.txt
    python script/doc_lint.py --ratchet-docstrings  # rewrites docstring_debt.txt
"""

from __future__ import annotations

import ast
import html
import inspect
import re
import string
import subprocess
import sys
from pathlib import Path

import book_pyapi

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "book" / "src"
BOOK_HTML = ROOT / "book" / "book"
LEDGER = ROOT / "script" / "doc_coverage.txt"
LEDGER_PY = ROOT / "script" / "python_coverage.txt"
LEDGER_DOCSTRINGS = ROOT / "script" / "docstring_debt.txt"
STUB = ROOT / "python" / "pyrucast" / "_pyrucast" / "__init__.pyi"
EXEMPLES_PY = ROOT / "tests" / "python"

# ── Registres ───────────────────────────────────────────────────────────────


# Migration debt: pages that still own copied code. **This ledger can only
# shrink** — hygiene refuses a page exceeding its count, and demands that a
# page down to zero be removed. Nothing is ever added to it.
DETTE_MIGRATION = {}

# Symbols cited in prose that the audit must not try to resolve.
SYMBOLES_TOLERES = {
    "T::union_subs": "T is a type parameter, not a concrete type",
    "SubMesh::connectivity": "pub(crate): the Parallelism page describes the internal machinery",
    "SubMatrix::add_entry_with": "pub(crate): same page, the zero-copy twin of a public method",
    "SubNodeField::nodes_with": "pub(crate): same page, the zero-copy twin of a public method",
    "Relations::new": "pub(crate): the guide to adding a constraint describes what its builder calls",
    "Relations::blocks": "pub(crate): the constraint pages say where every relation's blocks come from",
    "Relations::internal_forces": "pub(crate): the guide to adding a constraint says what applies the relations to the solution",
    "Type::membre": "metavariable of the Documentation et tests page",
    "module::verbe": "metavariable: the marker of delegation methods",
}

# Roots that do not come from the crate: the right-hand side is not checked.
CRATES_EXTERNES = {
    "std",
    "core",
    "alloc",
    "nalgebra",
    "nalgebra_sparse",
    "serde",
    "bincode",
    "faer",
    "rayon",
    "parking_lot",
    "paste",
    "pyo3",
    "pyo3_stub_gen",
    "ctrlc",
    "plotters",
    "winit",
    "softbuffer",
    "criterion",
}
TYPES_EXTERNES = {
    "Vec",
    "String",
    "Option",
    "Result",
    "Box",
    "Arc",
    "Rc",
    "HashMap",
    "HashSet",
    "BTreeMap",
    "Path",
    "PathBuf",
    "Duration",
    "Instant",
    "AtomicBool",
    "AtomicUsize",
    "RwLock",
    "Mutex",
    "Python",
    "PyResult",
    "DMatrix",
    "CsrMatrix",
    "CscMatrix",
    "CooMatrix",
    # The primitive types: `f64::powf` is a path of the language, not a module
    # of the crate.
    "f64",
    "f32",
    "i32",
    "i64",
    "u32",
    "u64",
    "usize",
    "isize",
    "bool",
    "char",
    "str",
}

# ── Utilitaires ─────────────────────────────────────────────────────────────


def pages():
    """The book's pages, path relative to book/src, sorted."""
    return sorted(p for p in BOOK.rglob("*.md"))


def rel(p: Path) -> str:
    return str(p.relative_to(BOOK)).replace("\\", "/")


def fences(text: str):
    """The fenced blocks: (language, lines, opening line number)."""
    out, opened, buf, start = [], None, [], 0
    for i, line in enumerate(text.split("\n"), 1):
        if opened is None:
            m = re.match(r"^```(\w[\w,-]*)\s*$", line)
            if m:
                opened, buf, start = m.group(1), [], i
        elif line.startswith("```"):
            out.append((opened, buf, start))
            opened = None
        else:
            buf.append(line)
    return out


def inline_codes(text: str):
    """The `inline code` spans, outside fenced blocks.

    Restricting the symbol audit to these spans is what rules out the false
    positives — file names (`pyrucast.pth`), domains (`pyrucast.github.io`)
    and everyday sentences that contain a `::` by accident.
    """
    without_blocks = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.findall(r"`([^`\n]+)`", without_blocks)


# ── 1. Include resolution ───────────────────────────────────────────────────


def check_includes():
    erreurs = []
    for p in pages():
        text = p.read_text()
        for m in re.finditer(
            r"\{\{#(?:rustdoc_)?include\s+([^}:]+?)(?::([^}]+))?\}\}", text
        ):
            chemin, ancre = m.group(1).strip(), (m.group(2) or "").strip()
            ligne = text[: m.start()].count("\n") + 1
            cible = (p.parent / chemin).resolve()
            ou = f"{rel(p)}:{ligne}"
            if not cible.exists():
                erreurs.append(f"{ou}: file not found — {chemin}")
                continue
            source = cible.read_text(errors="ignore")
            if not ancre:
                if not source.strip():
                    erreurs.append(f"{ou}: the included file is empty — {chemin}")
                continue
            debut = re.search(
                rf"ANCHOR:\s*{re.escape(ancre)}\s*$", source, re.MULTILINE
            )
            fin = re.search(
                rf"ANCHOR_END:\s*{re.escape(ancre)}\s*$", source, re.MULTILINE
            )
            if not debut or not fin:
                manque = "ANCHOR" if not debut else "ANCHOR_END"
                erreurs.append(f'{ou}: {manque} "{ancre}" missing from {chemin}')
                continue
            corps = source[debut.end() : fin.start()]
            if not corps.strip():
                erreurs.append(f'{ou}: anchor "{ancre}" of {chemin} is empty')
    return erreurs


# ── 2. Lint de clôtures ─────────────────────────────────────────────────────


def blocs_ecrits_a_la_main(text: str) -> int:
    return sum(
        1
        for langue, corps, _ in fences(text)
        if langue.startswith(("rust", "python"))
        and not any("{{#include" in ligne for ligne in corps)
    )


def check_fences():
    erreurs, vus = [], {}
    for p in pages():
        nom = rel(p)
        n = blocs_ecrits_a_la_main(p.read_text())
        vus[nom] = n
        if not n:
            continue
        budget = DETTE_MIGRATION.get(nom)
        if budget is None:
            erreurs.append(
                f"{nom}: {n} hand-written code block(s). "
                "No page owns code: write a test or an example, "
                "l'encadrer d'ANCHOR, et l'inclure (CONVENTIONS.md, règle 1)."
            )
        elif n > budget:
            erreurs.append(
                f"{nom}: {n} hand-written blocks, the debt allows only "
                f"{budget}. This ledger can only shrink."
            )
    # Hygiene: no stale entry in the ledger.
    for nom, budget in DETTE_MIGRATION.items():
        if nom not in vus:
            erreurs.append(f'DETTE_MIGRATION: "{nom}" no longer exists, remove it')
        elif vus[nom] == 0:
            erreurs.append(
                f'DETTE_MIGRATION: "{nom}" is migrated (0 block), remove it from the ledger'
            )
        elif vus[nom] < budget:
            erreurs.append(
                f'DETTE_MIGRATION: "{nom}" went down to {vus[nom]} blocks, '
                f"the ledger announces {budget} — update it."
            )
    return erreurs


# ── 3. Symboles cités en prose ──────────────────────────────────────────────


def variantes_denum(source: str):
    """The variants of every `enum` of the file, by brace counting.

    Serves as a **fallback** for the types rustdoc does not document
    (`pub(crate)`): exact membership itself comes from
    [`membres_par_type`], which reads the rustdoc.
    """
    noms = set()
    for m in re.finditer(r"\benum\s+[A-Z][A-Za-z0-9_]*[^{]*\{", source):
        profondeur, i = 1, m.end()
        while i < len(source) and profondeur:
            profondeur += (source[i] == "{") - (source[i] == "}")
            i += 1
        for ligne in source[m.end() : i].split("\n"):
            v = re.match(r"\s*([A-Z][A-Za-z0-9_]*)", ligne)
            if v:
                noms.add(v.group(1))
    return noms


def membres_par_type():
    """For every public type, the exact set of its members.

    Read from the rustdoc (`id="method.*"`, `variant.*`, `associatedconstant.*`),
    the only source that truly knows membership — a home-made parser would say
    a name exists *somewhere*, which would let a `Physics::Gauss` through.
    Trait methods count: `mesh.clone()` is a
    citation légitime.
    """
    carte = {}
    for p in DOC.rglob("*.html"):
        m = re.match(r"(?:struct|enum|trait)\.([A-Za-z0-9_]+)\.html$", p.name)
        if not m:
            continue
        h = p.read_text(errors="ignore")
        carte.setdefault(m.group(1), set()).update(
            re.findall(
                r'id="(?:method|tymethod|variant|associatedconstant)\.([A-Za-z0-9_]+)"',
                h,
            )
        )
    return carte


def symboles_du_crate():
    """Names of modules, functions, types and members defined in src/."""
    modules, fonctions, types, membres = set(), set(), set(), set()
    for p in (ROOT / "src").rglob("*.rs"):
        s = p.read_text(errors="ignore")
        modules |= set(re.findall(r"pub mod\s+([a-z_0-9]+)", s))
        fonctions |= set(re.findall(r"\bfn\s+([a-z_][a-z0-9_]*)", s))
        types |= set(
            re.findall(r"\b(?:struct|enum|trait|type)\s+([A-Z][A-Za-z0-9_]*)", s)
        )
        membres |= variantes_denum(s)
        membres |= set(re.findall(r"\bconst\s+([A-Z][A-Z0-9_]*)", s))
    return modules, fonctions, types, membres


def check_symboles():
    erreurs = []
    if not (DOC / "all.html").exists():
        return ["target/doc absent — lancer `cargo doc --no-deps --lib` d'abord"]
    modules, fonctions, types, membres = symboles_du_crate()
    modules.add("pyrucast")  # the crate root, as written in Rust
    modules.add("crate")  # the same root, as written inside the crate
    par_type = membres_par_type()
    try:
        import pyrucast
    except ImportError:
        return ["pyrucast is not importable — run script/check_python.sh first"]

    utilises = set()
    for p in pages():
        for extrait in inline_codes(p.read_text()):
            # The whole path, not two segments: `ops::matrix::stiffness` cut
            # into pairs would leave the **last** segment unchecked — that is,
            # the name that moves most often.
            for m in re.finditer(
                r"\b(?:[A-Za-z_][A-Za-z0-9_]*::)+[A-Za-z_][A-Za-z0-9_]*\b", extrait
            ):
                chemin = m.group(0)
                if chemin in SYMBOLES_TOLERES:
                    utilises.add(chemin)
                    continue
                segments = chemin.split("::")
                if segments[0] in CRATES_EXTERNES or segments[0] in TYPES_EXTERNES:
                    continue
                if any(s.endswith("_") for s in segments):
                    continue  # truncated citation of the `points_…` kind
                faute = None
                for i, s in enumerate(segments):
                    dernier = i == len(segments) - 1
                    if s in TYPES_EXTERNES or s in CRATES_EXTERNES:
                        break
                    if s in par_type and not dernier:
                        # Public type: rustdoc gives the exact list of its
                        # members, no need to settle for a "this name
                        # existe quelque part ».
                        suivant = segments[i + 1]
                        if suivant not in par_type[s]:
                            faute = f"{s} n'a pas de membre « {suivant} »"
                        break
                    if s[0].isupper():
                        connu = s in types or (i > 0 and s in membres)
                        if not connu:
                            faute = f"nom inconnu ({s})"
                    elif dernier:
                        if s not in fonctions and s not in modules:
                            faute = f"fonction inconnue ({s})"
                    elif s not in modules:
                        # The exact shape of the August bug:
                        # `assemble::stiffness` survived the renaming
                        faute = f"module inconnu ({s})"
                    if faute:
                        break
                if faute:
                    erreurs.append(f'{rel(p)}: {faute} in "{chemin}"')
            for m in re.finditer(
                r"\bpyrucast\.([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b", extrait
            ):
                module, verbe = m.group(1), m.group(2)
                cle = f"pyrucast.{module}.{verbe}"
                if cle in SYMBOLES_TOLERES:
                    utilises.add(cle)
                    continue
                if verbe.endswith("_"):
                    continue  # truncated citation of the `points_…` kind
                objet = getattr(pyrucast, module, None)
                if objet is None:
                    erreurs.append(f"{rel(p)} : module Python inconnu — {cle}")
                elif not hasattr(objet, verbe):
                    erreurs.append(f"{rel(p)} : verbe Python inconnu — {cle}")
    for cle, raison in SYMBOLES_TOLERES.items():
        if not raison.strip():
            erreurs.append(f'SYMBOLES_TOLERES: "{cle}" without a written reason')
        elif cle not in utilises:
            erreurs.append(f'SYMBOLES_TOLERES: "{cle}" is no longer cited, remove it')
    return erreurs


# ── 4. Doctest coverage ratchet ─────────────────────────────────────────────

DOC = ROOT / "target" / "doc" / "pyrucast"


def delegations():
    """The **pure delegation** methods — those whose whole documentation is
    `See [the free function]` (or `Absolute value, see […]`).

    They hold no logic: they call the operator, receiver included. The free
    function is the canonical form and carries the documentation
    (`CONVENTIONS.md`, "The verb also exposed as a method"): demanding an
    example of them would duplicate its own, and give a second text to let
    age.

    The criterion is that **intentional marker**, not the location: these
    blocks live in `src/ops/**/methods.rs` but also at the bottom of
    `src/ops/matrix.rs`, and some are macro-produced on `impl $T`. Searching
    by location let half of them through.
    """
    noms = set()
    for p in (ROOT / "src").rglob("*.rs"):
        lignes = p.read_text(errors="ignore").split("\n")
        for i, ligne in enumerate(lignes):
            m = re.match(r"\s+pub fn ([a-z_0-9]+)", ligne)
            if not m:
                continue
            doc, k = [], i - 1
            while k >= 0 and lignes[k].strip().startswith("///"):
                doc.insert(0, lignes[k].strip())
                k -= 1
            if (
                len(doc) == 1
                and re.search(r"\b[Ss]ee \[", doc[0])
                and "fn@crate::ops::" in doc[0]
            ):
                noms.add(m.group(1))
    return noms


def api_publique():
    """The public set in rustdoc's sense: free items + methods.

    Free items come from `all.html`, which does not list methods; those are
    read on each type's page, in the `implementations` section alone — trait
    impls (`Debug`, `Clone`…) have no
    porter d'exemple.

    Everything is named by **full path**: thirteen types of the crate are
    homonyms (`Facet`, `Grid`, `Interpolation`…), and a short key would
    confondrait.
    """
    tous = (DOC / "all.html").read_text(errors="ignore")
    # `all.html` also lists what is **re-exported from another crate**: the
    # `pub use rayon::prelude::*` of `parallel` puts thirteen traits there
    # that are not ours. Their rustdoc page has no "source" link to
    # `src/pyrucast/` — that is what sets them apart from ours. Demanding an
    # example on `rayon::ParallelIterator` would amount to documenting rayon.
    libres = set()
    for href, nom in re.findall(r'<li><a href="([^"]+)">([^<]+)</a></li>', tous):
        page = DOC / href
        # The "source" link is relative: its `../` depth depends on the
        # page's. So we look for the segment, not the whole path.
        if page.is_file() and "/src/pyrucast/" not in page.read_text(errors="ignore"):
            continue
        libres.add(nom)
    methodes = set()
    for p in DOC.rglob("*.html"):
        m = re.match(r"(?:struct|enum|trait)\.([A-Za-z0-9_]+)\.html$", p.name)
        if not m:
            continue
        chemin = "::".join([*p.relative_to(DOC).parts[:-1], m.group(1)])
        h = p.read_text(errors="ignore")
        i = h.find('id="implementations"')
        if i < 0:
            continue
        # Stop at the first block that is no longer ours: trait impls, but
        # also the **methods inherited through `Deref`** (`Objects`
        # dereferences to `BTreeMap`). Demanding an example on
        # serait réclamer de documenter la bibliothèque standard.
        #
        # **Generic** and **synthetic** impls count just the same: a type
        # without a single hand-written trait impl has no
        # `trait-implementations` section, and without them the bound was
        # missing — hence the `from_subset`, `into_either` and `vzip` of
        # nalgebra and either that sat in the ledger as if they were ours.
        bornes = [
            x
            for x in (
                h.find('id="trait-implementations"'),
                h.find('id="deref-methods'),
                h.find('id="blanket-implementations"'),
                h.find('id="synthetic-implementations"'),
            )
            if x > i
        ]
        segment = h[i : min(bornes)] if bornes else h[i:]
        for nom in set(
            re.findall(r'id="(?:method|associatedconstant)\.([A-Za-z0-9_]+)"', segment)
        ):
            methodes.add(f"{chemin}::{nom}")
    # Delegations are documented by their target, not by themselves.
    deleguees = delegations()
    methodes = {m for m in methodes if m.split("::")[-1] not in deleguees}
    return libres, methodes


def items_documentes(publics):
    """The items carrying an example, per `cargo test --doc -- --list`.

    The path rustdoc gives a doctest is that of the module where the `impl`
    lives, not that of the type: `ops::matrix::Matrix::assemble` designates a
    method of `containers::matrix::Matrix`. Hence the fallback on the
    `Type::method` suffix, accepted only if it designates a single candidate.
    """
    sortie = subprocess.run(
        ["cargo", "test", "--doc", "--", "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    par_suffixe = {}
    for item in publics:
        par_suffixe.setdefault("::".join(item.split("::")[-2:]), []).append(item)
    # A **re-export** only removes segments: `ops::mesh::triangulation`
    # réexporte `…::triangulation::cdt::delaunay_2d` sous
    # `…::triangulation::delaunay_2d`. The public path is therefore a
    # subsequence of the path rustdoc gives the doctest. That is narrower
    # than comparing the last segment alone, which would confuse the `new`s.
    par_dernier = {}
    for item in publics:
        par_dernier.setdefault(item.split("::")[-1], []).append(item)

    def sous_suite(court, long):
        it = iter(long)
        return all(seg in it for seg in court)

    documentes, ambigus = set(), []
    for m in re.finditer(r"^\S+ - (\S+) \(line \d+\): test$", sortie, re.MULTILINE):
        # rustdoc names the doctest of a parameterized `impl` with its
        # parameters — `CellGeom<'a>::det_j_w` — where the type's page is
        # called `CellGeom`. Without this normalization, a documented item
        chemin = re.sub(r"<[^>]*>", "", m.group(1))
        if chemin in publics:
            documentes.add(chemin)
            continue
        candidats = par_suffixe.get("::".join(chemin.split("::")[-2:]), [])
        if not candidats:
            segments = chemin.split("::")
            candidats = [
                item
                for item in par_dernier.get(segments[-1], [])
                if sous_suite(item.split("::"), segments)
            ]
        if len(candidats) == 1:
            documentes.add(candidats[0])
        elif len(candidats) > 1:
            ambigus.append(f"{chemin} → {', '.join(sorted(candidats))}")
    return documentes, ambigus


CLOTURE_RUST = re.compile(r"^\s*//[/!]\s?\s*(?:`{3,}|~{3,})\s*([^`~]*?)\s*$")
SOURCES_RUST = (ROOT / "src", ROOT / "macros" / "src")


def doctests_ignores() -> list[str]:
    """The doctest fences marked `ignore` in the Rust sources, as `path:line`.

    `ignore-<target>` counts as well: on its target, it checks nothing either.
    """
    trouves = []
    for racine in SOURCES_RUST:
        for p in sorted(racine.rglob("*.rs")):
            for i, ligne in enumerate(p.read_text().splitlines(), 1):
                m = CLOTURE_RUST.match(ligne)
                if m and any(
                    a == "ignore" or a.startswith("ignore-")
                    for a in re.split(r"[\s,]+", m.group(1))
                ):
                    trouves.append(f"{p.relative_to(ROOT)}:{i}")
    return trouves


def check_doctests(ratchet=False):
    # The ratchet below counts an `ignore` doctest as an example: refused first,
    # from the source alone, so that it runs even without `target/doc`.
    ignores = (
        []
        if ratchet
        else [
            f"{t}: doctest marked `ignore` — it checks nothing (CONVENTIONS.md, "
            "rule 2): make it run, `no_run`, or move it to a test."
            for t in doctests_ignores()
        ]
    )
    if not (DOC / "all.html").exists():
        return ignores + [
            "target/doc absent — lancer `cargo doc --no-deps --lib` d'abord"
        ]
    libres, methodes = api_publique()
    publics = libres | methodes
    documentes, ambigus = items_documentes(publics)
    if ambigus:
        return ignores + [
            f"doctest impossible à rattacher, plusieurs items candidats : {a}"
            for a in ambigus
        ]
    sans_exemple = publics - documentes

    if ratchet:
        LEDGER.write_text(
            "# Public items without an executable example — ratchet ledger.\n"
            "# It can only SHRINK: a new public item carries its example\n"
            "# (CONVENTIONS.md, règle 2), et un item documenté sort d'ici.\n"
            "# Régénérer : python script/doc_lint.py --ratchet\n"
            + "".join(f"{n}\n" for n in sorted(sans_exemple))
        )
        print(
            f"ledger rewritten: {len(sans_exemple)} items without an example, out of {len(publics)}"
        )
        return []

    if not LEDGER.exists():
        return ignores + [
            f"{LEDGER.name} missing — create it with `python script/doc_lint.py --ratchet`"
        ]
    connus = {
        l.strip()
        for l in LEDGER.read_text().splitlines()
        if l.strip() and not l.startswith("#")
    }
    erreurs = ignores
    for item in sorted(sans_exemple - connus):
        erreurs.append(
            f"{item}: public item without an executable example in its documentation "
            "(CONVENTIONS.md, rule 2). Add a doctest — `ignore` is forbidden."
        )
    for item in sorted(connus & documentes):
        erreurs.append(
            f"{item} : porte désormais un exemple — le retirer de "
            f"script/{LEDGER.name} (the ledger must keep only the real debt)."
        )
    for item in sorted(connus - publics):
        erreurs.append(
            f"{item}: no longer a public item — remove it from script/{LEDGER.name}."
        )
    return erreurs


# ── 5. Is the Python API cited by an executed example? ──────────────────────


def api_python():
    """The installed module's public surface, in three families.

    A class's entries are its methods **and its properties**: `mesh.cell_count`
    is read, not called, but it is an entry all the same — leaving properties
    out would let an accessor drop off the ledger by losing its parentheses.
    Deduplicated by **identity**: a class is reachable as `pyrucast.Coords`
    and as `pyrucast.coords.Coords`. Methods that **take an operator's name**
    are ruled out — they are the delegations (`mesh.skin()` for
    `pyrucast.mesh.skin(mesh)`), exempted on the Rust side for the same
    reason: the target carries the example. So is a class with neither a
    constructor nor a public method — the context manager `Coords.in_config`
    returns: a user never writes its name nor calls anything on it, and the
    method returning it carries the example.
    """
    import pyrucast

    classes, libres = {}, {}
    modules = [pyrucast] + [
        getattr(pyrucast, n)
        for n in dir(pyrucast)
        if inspect.ismodule(getattr(pyrucast, n, None))
    ]
    for mod in modules:
        court = mod.__name__.split(".")[-1]
        prefixe = "pyrucast" if mod is pyrucast else f"pyrucast.{court}"
        for nom in dir(mod):
            if nom.startswith("_"):
                continue
            obj = getattr(mod, nom)
            if inspect.isclass(obj):
                if not entree(obj):
                    continue
                classes.setdefault(id(obj), (nom, obj))
            # Prefer the façade module to the compiled extension module.
            elif callable(obj) and (id(obj) not in libres or court != "_pyrucast"):
                libres[id(obj)] = f"{prefixe}.{nom}"

    verbes = {n.split(".")[-1] for n in libres.values()}
    methodes = {}
    for nom_classe, classe in classes.values():
        for m in dir(classe):
            attribut = getattr(classe, m, None)
            if m.startswith("_") or not (
                callable(attribut) or inspect.isdatadescriptor(attribut)
            ):
                continue
            if m not in verbes:  # une délégation : sa cible porte l'exemple
                methodes.setdefault(m, set()).add(nom_classe)
    return set(libres.values()), {n for n, _ in classes.values()}, methodes


def entree(classe):
    """Whether a user can reach into `classe`: build it, or call one of its
    public methods."""
    construit = "__new__" in vars(classe) or "__init__" in vars(classe)
    methodes = [
        m
        for m in dir(classe)
        if not m.startswith("_") and callable(getattr(classe, m, None))
    ]
    return construit or bool(methodes)


def noms_cites():
    """Every identifier and attribute the book's examples write.

    Read by AST rather than by regular expression: a name in a comment or in
    a string does not count. Nor does a name reached through **another
    module**: `math.log` or `from math import log` cites the standard
    library, not `pyrucast.field.log`.
    """
    vus = set()
    for fichier in sorted(EXEMPLES_PY.glob("test_doc_*.py")):
        arbre = ast.parse(fichier.read_text(encoding="utf-8"))
        modules_etrangers, noms_etrangers = imports_etrangers(arbre)
        for noeud in ast.walk(arbre):
            if (
                isinstance(noeud, ast.Attribute)
                and racine(noeud) not in modules_etrangers
            ):
                vus.add(noeud.attr)
            elif isinstance(noeud, ast.Name) and noeud.id not in noms_etrangers:
                vus.add(noeud.id)
    return vus


def imports_etrangers(arbre):
    """The names a file binds to modules other than `pyrucast`, and the names
    it imports from them: `import math`, `import numpy as np` → `{math, np}`;
    `from math import log` → `{log}`."""
    modules, noms = set(), set()
    for noeud in ast.walk(arbre):
        if isinstance(noeud, ast.Import):
            for alias in noeud.names:
                if alias.name.split(".")[0] != "pyrucast":
                    modules.add(alias.asname or alias.name.split(".")[0])
        elif (
            isinstance(noeud, ast.ImportFrom)
            and noeud.level == 0
            and (noeud.module or "").split(".")[0] != "pyrucast"
        ):
            lies = {alias.asname or alias.name for alias in noeud.names}
            # `from os import path`: `path` may itself be a module.
            noms |= lies
            modules |= lies
    return modules, noms


def racine(noeud):
    """The name an attribute chain starts from — `os` for `os.path.join` —
    or `None` when it starts from an expression (`f().x`)."""
    while isinstance(noeud, ast.Attribute):
        noeud = noeud.value
    return noeud.id if isinstance(noeud, ast.Name) else None


def check_api_python(ratchet=False):
    """Citation ratchet: every public Python entry appears in an executed
    example of the book.

    **What this proves, and what it does not.** The granularity is the
    *name*, not the call: `.get(` cited once holds for the `get` of every
    container. That is assumed — those methods are the common grammar of the
    aggregates, and one citation does cover the notion. What the guard
    guarantees is narrower than the Rust ratchet and enough for what is asked
    of it: **no public entry is missing from the examples**, and a new entry
    cannot get in without being shown.

    A class counts as cited as soon as one of its methods is: the Python of a
    idiomatique écrit `mesh.unit()`, jamais `SubMesh(...)`, et exiger le nom
    `Sub*` would amount to demanding a turn of phrase nobody writes.
    """
    try:
        fonctions, classes, methodes = api_python()
    except ImportError:
        return ["module `pyrucast` non installé — lancer `maturin develop` d'abord"]

    vus = noms_cites()
    absents = {f for f in fonctions if f.split(".")[-1] not in vus}
    absents |= {m for m in methodes if m not in vus}
    absents |= {
        c for c in classes if c not in vus and not (methodes_de(c, methodes) & vus)
    }

    if ratchet:
        LEDGER_PY.write_text(
            "# Public Python entries no example of the book cites.\n"
            "# Ratchet ledger: it can only SHRINK.\n"
            "# Régénérer : python script/doc_lint.py --ratchet-python\n"
            + "".join(f"{n}\n" for n in sorted(absents)),
            encoding="utf-8",
        )
        return []

    connus = set()
    if LEDGER_PY.exists():
        connus = {
            l.strip()
            for l in LEDGER_PY.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        }

    erreurs = []
    for nom in sorted(absents - connus):
        erreurs.append(
            f"{nom}: public Python entry no example of the book cites "
            f"(CONVENTIONS.md, rule 2). Add it to a `tests/python/test_doc_*.py`, "
            f"from which the page presenting it will pull it."
        )
    for nom in sorted(connus - absents):
        erreurs.append(
            f"{nom} : désormais cité — le retirer de script/python_coverage.txt "
            f"(the ledger must keep only the real debt)."
        )
    return erreurs


def methodes_de(nom_classe, methodes):
    """The method names proper to `nom_classe`."""
    return {m for m, classes in methodes.items() if nom_classe in classes}


# ── 6. Equations reach MathJax intact ───────────────────────────────────────

# The book's TeX goes through Markdown before MathJax, so it is written with
# Markdown escapes: `\\[ … \\]` and `\\( … \\)` around it, `\\,` for `\,`,
# `\\\\` for a row break, `\_` and `\'` to keep emphasis and smart quotes away.
MATH_SOURCE = re.compile(r"\\\\\[(.*?)\\\\\]|\\\\\((.*?)\\\\\)", re.DOTALL)
MATH_SIMPLE = re.compile(r"(?<!\\)\\[\[\(]")
MATH_HTML = re.compile(r"\\\[(.*?)\\\]|\\\((.*?)\\\)", re.DOTALL)
# `\` + ASCII punctuation: what Markdown reads as an escape.
ECHAPPEMENT = re.compile(r"\\([" + re.escape(string.punctuation) + "])")
# A `_` that may open emphasis: after whitespace or punctuation.
SOULIGNE_OUVRANT = re.compile(
    r"(?<!\\)(?:^|(?<=[\s" + re.escape(string.punctuation) + "]))_"
)
# Escapes meant for Markdown alone, which MathJax must not see.
ECHAPPEMENTS_MARKDOWN = {"_", "*", "'"}
# A line Markdown reads as a block — heading, list item, quote, definition —
# and not as the continuation of the equation. Checked on the source, because
# the Markdown flavour depends on the mdBook version: definition lists exist
# from 0.5 on, so a 0.4 build would not show the damage.
LIGNE_BLOC = re.compile(
    r"^ {0,3}([-+*:](\s|$)|=+\s*$|#{1,6}(\s|$)|>|\d{1,9}[.)](\s|$))"
)


def masque_code(text: str):
    """True for each character inside a fenced block or an inline code span."""
    masque, pos, cloture = [False] * len(text), 0, None
    for ligne in text.splitlines(keepends=True):
        m = re.match(r"^ {0,3}(`{3,}|~{3,})", ligne)
        dedans = cloture is not None or m is not None
        if cloture:
            if m and m.group(1)[0] == cloture[0] and len(m.group(1)) >= len(cloture):
                cloture = None
        elif m:
            cloture = m.group(1)
        spans = (
            [(0, len(ligne))]
            if dedans
            else [s.span() for s in re.finditer(r"(`+)(?!`).*?(?<!`)\1(?!`)", ligne)]
        )
        for debut, fin in spans:
            masque[pos + debut : pos + fin] = [True] * (fin - debut)
        pos += len(ligne)
    return masque


def sans_echappements(tex: str) -> str:
    """What Markdown leaves of `tex`: `\\` + ASCII punctuation → the punctuation."""
    return ECHAPPEMENT.sub(r"\1", tex)


def tex_html(page: str):
    """The (kind, TeX) MathJax finds in a built page, outside code."""
    m = re.search(r"<main>(.*)</main>", page, re.DOTALL)
    corps = m.group(1) if m else page
    corps = re.sub(r"<(pre|code)\b.*?</\1>", " ", corps, flags=re.DOTALL)
    texte = html.unescape(re.sub(r"<[^>]+>", "", corps))
    return [
        (
            "display" if m.group(1) is not None else "inline",
            " ".join((m.group(1) or m.group(2)).split()),
        )
        for m in MATH_HTML.finditer(texte)
    ]


def defauts_lexicaux(tex: str):
    """The TeX commands Markdown eats without changing the page's structure."""
    for m in re.finditer(r"(\\+)(\s|.)?", tex):
        n, suivant = len(m.group(1)), m.group(2) or ""
        if (
            n % 2
            and suivant in string.punctuation
            and suivant not in ECHAPPEMENTS_MARKDOWN
        ):
            yield f"`\\{suivant}` becomes `{suivant}`: write `\\\\{suivant}`"
        elif n == 2 and (not suivant or suivant.isspace()):
            yield "row break `\\\\` becomes a control space: write `\\\\\\\\`"


def lignes_bloc(tex: str):
    """The continuation lines of an equation that Markdown reads as a block."""
    for ligne in tex.split("\n")[1:]:
        if LIGNE_BLOC.match(ligne):
            yield (
                f"the line `{ligne.strip()}` reads as a Markdown block: "
                "move its operator to the end of the previous line"
            )


def cause_probable(tex: str):
    """Why Markdown reshaped an equation, as far as the source tells."""
    if re.search(r"(?<!\\)'", tex):
        return "smart punctuation turns a prime into a curly quote: write `\\'`"
    if "`" in tex:
        return "a backtick opens inline code inside the equation: write `\\texttt{…}`"
    if SOULIGNE_OUVRANT.search(tex):
        return "a `_` after a punctuation opens emphasis: write `\\_`"
    return "Markdown reshaped it (a `|` in a table cell? a `<`?)"


def check_equations():
    erreurs = []
    for p in pages():
        nom = rel(p)
        if nom == "SUMMARY.md":
            continue
        text = p.read_text(encoding="utf-8")
        masque = masque_code(text)
        source = [m for m in MATH_SOURCE.finditer(text) if not masque[m.start()]]
        for m in source:
            masque[m.start() : m.end()] = [True] * (m.end() - m.start())
        for m in MATH_SIMPLE.finditer(text):
            if not masque[m.start()]:
                ligne = text.count("\n", 0, m.start()) + 1
                erreurs.append(
                    f"{nom}:{ligne}: `{m.group(0)}` becomes `{m.group(0)[1]}`, "
                    f"the equation is plain text: write `\\{m.group(0)}`"
                )
        if not source:
            continue
        construite = (BOOK_HTML / nom).with_suffix(".html")
        if not construite.exists() or construite.stat().st_mtime < p.stat().st_mtime:
            erreurs.append(
                f"{nom}: HTML missing or older than the page — run `mdbook build book`"
            )
            continue
        recues = tex_html(construite.read_text(encoding="utf-8"))
        for m in source:
            kind = "display" if m.group(1) is not None else "inline"
            tex = m.group(1) if kind == "display" else m.group(2)
            ligne = text.count("\n", 0, m.start()) + 1
            lignes = list(lignes_bloc(tex))
            defauts = lignes + list(defauts_lexicaux(tex))
            attendue = (kind, " ".join(sans_echappements(tex).split()))
            if attendue in recues:
                recues.remove(attendue)
            elif not lignes:
                defauts.insert(0, cause_probable(tex))
            erreurs.extend(f"{nom}:{ligne}: {d}" for d in defauts)
    return erreurs


# ── 7. The generated operator reference is whole ────────────────────────────


def check_reference():
    """What `script/book_pyapi.py` cannot see while expanding one page: a
    function no page renders, one the thematic summary forgot or lists twice,
    an example anchor named after a function that is gone.

    And what nothing else reports: mdBook *skips* a preprocessor whose
    `supports` call fails — a `python` older than 3.11, say — and builds
    the book with its directives left as text, exit code 0. So the built
    pages are read back: each one holds the entries of its module, and the
    table of contents the version of pyrucast."""
    erreurs = book_pyapi.audit(ROOT)
    api = book_pyapi.load_api(ROOT)
    layout = book_pyapi.read_layout(book_pyapi.pages_on_disk(ROOT))
    for module, (_, names) in api.modules.items():
        for page in layout.homes.get(module, []):
            construite = (BOOK_HTML / page).with_suffix(".html")
            if not construite.exists():
                erreurs.append(f"{page}: HTML missing — run `mdbook build book`")
                continue
            recu = construite.read_text(encoding="utf-8")
            ancres = [f"{module}-{n}" for n in names]
            absentes = [a for a in ancres if f'id="{a}"' not in recu]
            if absentes:
                erreurs.append(
                    f"{page}: the built page lacks {len(absentes)} of its "
                    f"{len(ancres)} entries (`{absentes[0]}`…) — `mdbook build "
                    "book` skipped the `pyapi` preprocessor (is `python` at "
                    "least 3.11?) or the book is stale"
                )
    sommaire = BOOK_HTML / "toc.html"
    version = book_pyapi.version_title()
    if not sommaire.exists() or f">{version}<" not in sommaire.read_text(
        encoding="utf-8"
    ):
        erreurs.append(
            f"toc.html: the built table of contents lacks `{version}` — run "
            "`mdbook build book`"
        )
    return erreurs


# ── 8. The committed stub says what the installed module says ───────────────


def parameter_names(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    return [n for n in names if n not in ("self", "cls")]


def check_stub():
    """The stub is generated (`cargo run --bin stub_gen --features stub-gen`)
    and committed; the book's reference is read from it. Nothing else notices
    a binding whose `///` changed without the stub being regenerated.

    Compared, entry by entry: that it exists on both sides, its parameter
    names in order, its docstring. Left out: the dunder methods, whose
    docstring Python supplies itself, and the property setters, whose
    docstring no runtime object carries.
    """
    try:
        import pyrucast._pyrucast as live
    except ImportError:
        return ["module `pyrucast` not installed — run `maturin develop` first"]

    errors = []

    def compare(path, node, obj, with_parameters=True):
        if (ast.get_docstring(node) or "") != (inspect.getdoc(obj) or ""):
            errors.append(f"{path}: docstring differs between stub and module")
        if not with_parameters:
            return
        try:
            names = [
                n for n in inspect.signature(obj).parameters if n not in ("self", "cls")
            ]
        except (TypeError, ValueError):
            errors.append(f"{path}: the installed module exposes no signature")
            return
        if names != parameter_names(node):
            errors.append(
                f"{path}: parameters differ — stub ({', '.join(parameter_names(node))}), "
                f"module ({', '.join(names)})"
            )

    tree = ast.parse(STUB.read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    public = [n for n in dir(live) if not n.startswith("_")]
    live_classes = {n for n in public if inspect.isclass(getattr(live, n))}
    live_functions = {
        n for n in public if n not in live_classes and callable(getattr(live, n))
    }
    for name in sorted(set(functions) ^ live_functions):
        side = "stub" if name in functions else "module"
        errors.append(f"{name}: function present in the {side} only")
    for name in sorted(set(classes) ^ live_classes):
        side = "stub" if name in classes else "module"
        errors.append(f"{name}: class present in the {side} only")

    for name in sorted(set(functions) & live_functions):
        compare(name, functions[name], getattr(live, name))
    for name in sorted(set(classes) & live_classes):
        cls = getattr(live, name)
        members = {}
        for node in classes[name].body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            decorators = [ast.unparse(d) for d in node.decorator_list]
            if any(d.endswith(".setter") for d in decorators):
                continue
            members[node.name] = (node, "property" in decorators)
        live_members = {
            n
            for n in dir(cls)
            if not n.startswith("_")
            and (
                callable(getattr(cls, n, None))
                or inspect.isdatadescriptor(inspect.getattr_static(cls, n))
            )
        }
        for member in sorted(set(members) ^ live_members):
            side = "stub" if member in members else "module"
            errors.append(f"{name}.{member}: present in the {side} only")
        for member in sorted(set(members) & live_members):
            node, is_property = members[member]
            compare(
                f"{name}.{member}",
                node,
                inspect.getattr_static(cls, member)
                if is_property
                else getattr(cls, member),
                with_parameters=not is_property,
            )
    if errors:
        # Carried by the last error rather than counted as one more.
        errors[-1] += (
            "\n    → regenerate the stub (`cargo run --bin stub_gen --features "
            "stub-gen`) or rebuild the module (`script/dev.sh`), whichever is stale"
        )
    return errors


# ── 9. The writing rule of a docstring ──────────────────────────────────────

HEADING = re.compile(r"^(#+)\s*(.*?)\s*$")
INLINE_CODE = re.compile(r"`+([^`\n]+)`+")


def docstring_defects(entry):
    """Where the docstring of `entry` departs from the rule of CONVENTIONS.md,
    part "Docstrings of the Python API". The first line is a row of the
    summary table, hence its length; the sections are the ones the reference
    knows how to lay out, hence the closed list."""
    if not entry.doc:
        return ["no docstring"]
    defects = []
    first = entry.doc.partition("\n\n")[0]
    if "\n" in first:
        defects.append("first paragraph spans several lines — one sentence, alone")
    elif len(first) > book_pyapi.SUMMARY_WIDTH:
        defects.append(
            f"first line is {len(first)} characters long "
            f"(at most {book_pyapi.SUMMARY_WIDTH})"
        )
    if not first.rstrip().endswith("."):
        defects.append("first paragraph does not end with a period")

    sections, fenced, prose = [], False, []
    for line in entry.doc.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        prose.append(line)
        heading = HEADING.match(line)
        if heading:
            level, title = heading.groups()
            if level != "#" or title not in book_pyapi.SECTIONS:
                defects.append(
                    f"heading `{line.strip()}` — only "
                    + ", ".join(f"`# {s}`" for s in book_pyapi.SECTIONS)
                )
            else:
                sections.append(title)
    order = [s for s in book_pyapi.SECTIONS if s in sections]
    if sections != order:
        defects.append(
            f"sections out of order or repeated: {', '.join(sections)} "
            f"— expected {', '.join(order)}"
        )

    text = "\n".join(prose)
    cited = " ".join(INLINE_CODE.findall(text))
    missing = [
        p for p in entry.params if not re.search(rf"(?<![\w.]){re.escape(p)}\b", cited)
    ]
    if missing:
        defects.append(
            "parameter(s) never cited between backticks: " + ", ".join(missing)
        )
    if "$" in text or re.search(r"\\[(\[]", text):
        defects.append("TeX — write the formula in Unicode, between backticks")
    if "![" in text:
        defects.append("figure — a docstring is read in a terminal")
    return defects


def check_docstrings(ratchet=False):
    """Ratchet on the writing rule: a function off the ledger obeys it, and a
    function on the ledger that now obeys it must leave the ledger."""
    api = book_pyapi.load_api(ROOT)
    defects = {key: docstring_defects(e) for key, e in api.entries.items()}
    debtors = {key for key, found in defects.items() if found}

    if ratchet:
        LEDGER_DOCSTRINGS.write_text(
            "# Public functions whose docstring does not follow the writing rule.\n"
            "# Ratchet ledger: it can only SHRINK.\n"
            "# Regenerate: python script/doc_lint.py --ratchet-docstrings\n"
            + "".join(f"{n}\n" for n in sorted(debtors)),
            encoding="utf-8",
        )
        return []

    known = set()
    if LEDGER_DOCSTRINGS.exists():
        known = {
            line.strip()
            for line in LEDGER_DOCSTRINGS.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }

    errors = []
    for key in sorted(debtors - known):
        errors.extend(f"{key}: {d}" for d in defects[key])
    for key in sorted(known - debtors):
        what = "follows the rule" if key in defects else "is no public function"
        errors.append(
            f"{key}: {what} — remove it from script/{LEDGER_DOCSTRINGS.name} "
            "(the ledger must keep only the real debt)."
        )
    return errors


# ── Point d'entrée ──────────────────────────────────────────────────────────

VERIFICATIONS = {
    "includes": ("resolution of the book's includes", check_includes),
    "fences": ("no page owns code", check_fences),
    "symboles": ("symbols cited in prose", check_symboles),
    "doctests": ("doctest coverage ratchet", check_doctests),
    "api-python": ("Python API citation ratchet", check_api_python),
    "equations": ("equations reach MathJax intact", check_equations),
    "reference": ("generated operator reference is whole", check_reference),
    "stub": ("committed stub matches the installed module", check_stub),
    "docstrings": ("docstring writing rule ratchet", check_docstrings),
}

RATCHETS = {
    "--ratchet": check_doctests,
    "--ratchet-python": check_api_python,
    "--ratchet-docstrings": check_docstrings,
}


def main(argv):
    for drapeau, fonction in RATCHETS.items():
        if drapeau in argv:
            erreurs = fonction(ratchet=True)
            for e in erreurs:
                print(f"    {e}", file=sys.stderr)
            return 1 if erreurs else 0
    demandees = [a for a in argv if not a.startswith("-")] or list(VERIFICATIONS)
    inconnues = [d for d in demandees if d not in VERIFICATIONS]
    if inconnues:
        print(f"vérification inconnue : {', '.join(inconnues)}", file=sys.stderr)
        print(f"disponibles : {', '.join(VERIFICATIONS)}", file=sys.stderr)
        return 2

    total = 0
    for nom in demandees:
        libelle, fonction = VERIFICATIONS[nom]
        erreurs = fonction()
        if erreurs:
            total += len(erreurs)
            print(f"\n✗ {nom} — {libelle}", file=sys.stderr)
            for e in erreurs:
                print(f"    {e}", file=sys.stderr)
        else:
            print(f"✓ {nom} — {libelle}")
    if total:
        print(f"\n{total} problème(s) de documentation.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
