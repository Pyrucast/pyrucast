# pyrucast

Rust finite-element library with Python bindings (maturin, mixed layout, abi3-py311).
`pyo3` is optional. Do not use `--all-features`.

## Workflow
- After a code change (Rust or Python in `src/` or `python/`), run `cargo fmt` and `.venv/bin/ruff format .`, then `script/check.sh` (never piped: `| head` swallows the exit code).
- No code change: run `script/check_doc.sh` if `book/` changed, nothing otherwise. Doc comments in `src/` count as code.
- Tests: `cargo test --workspace --features viz`, never `--all-features`.
- Fix every warning you meet, even a pre-existing one.
- In a file you change, also fix what breaks a rule of this file or of `CONVENTIONS.md`, even if it was there before.
- Long background jobs: wait for the notification, no polling loop.
- A suite is run ONCE, output to a file, then analysed.

## Git
Process: `process/README.md`.
- Every change goes on a dedicated branch, created before the first edit.
- One commit per major step. Never amend.
- Never push to `master`: push your branch and open a pull request linked to its issue (two lines in the description for a small fix).
- Never merge a pull request unless you are its reviewer.

## Language and docs
- Code, docstrings, comments and `.md` files: English. `book/` only: French.
- Comments describe the present state; history belongs in the commit.
- Book prose: plain vocabulary, no jargon, describe the effect. Tutorial scripts are linear and simple.
- No comparison with another code, anywhere: code, comments, docstrings, tests, examples, `book/`, `.md` files. Exceptions: `CONVENTIONS.md`, "No comparison with another code".
- Never copy a figure from memory or from an older doc: measure it.

## Conventions
Read `CONVENTIONS.md` before touching the public API, the documentation, the tests, or anything that modifies or locks a shared object: method vs free function, `ops` module filing, Rust → Python mirror, aggregates, macros, display levels, where an example lives, docstrings, equations, waivers, shared objects and locks. It is the reference; do not restate it here.

`script/check_doc.sh` also checks what `CONVENTIONS.md` does not state: `cargo doc` without warnings, no vanished symbol in the book prose, a committed `.pyi` stub matching the module. Its ratchet files (`script/*_coverage.txt`, `script/docstring_debt.txt`) are only regenerated with `doc_lint.py --ratchet*`, and only to shrink.

No guard catches these:
- Adding or changing an operator: also update `book/src/operateurs.md` and every book list that mentions it.
- A doctest or example must prove something.
- Temporary files use `TempDir` (Rust) or `tmp_path` (Python), never a hand-made name under `/tmp`.

## Code rules
- Simpler is better: add generality only if it pays off. Never write the same function twice.
- Keep call chains shallow: avoid layers of functions that only forward to another function.
- `Result` = a real error. `Option` = another behaviour. An `Option<>` argument only if `None` changes behaviour.
- Declare, don't compensate: a correct flag rather than an exception inside the rule.
- A false positive in a lint means fixing the lint rule, not working around it.
- Reuse the existing mechanism (seal, cache, guard) rather than a second implementation.
- Indices are `usize`, with no `as` and never a hard-coded `u32`.
- Geometry uses fixed-size types (`Point3`/`Vector3`), with stack buffers. 2-D means z = 0.
- Hot loops and Gauss points: no tests, no allocations, no copies. Initialise beforehand.
- Parallelism: `rayon` with `with_min_len(MIN_PARALLEL_LEN)`. Drivers live in `models::kernel`. Zero-copy: hold read-guards and borrow in place.
- Locks: an operator takes its guards when it starts and keeps them until its work is done, except on the `Coords`, locked as briefly as possible. The functions below borrow a plain `&T`. Never write an object while holding a guard on it. The rules and their usual exceptions are in `CONVENTIONS.md`, part "Shared objects and locks".
- A changed archived member means bumping the archive `FORMAT` (bincode).
- Naming: a component carries the name of its content. Check for collisions with grep over code and book. "Field" means FE field; a struct member is a "member".
- Python stepping code uses explicit forms (no `reduce`, no `:=`).
- Wherever a model author could forget a step, add a guard.
- `Handle<T>` wraps a shared `Arc<RwLock<T>>`.

## Tests
- A test proves what no other test proves.
- A computed property is measured independently, then compared.
- Benchmarks: a measurement of at least 3 s, iteration around 0.5 s, two worktrees.
- A one-off measurement leaves nothing in the repo: return the numbers.

## Collaboration
- A spec means implement everything, with no extra initiative. Ask if blocked.
- "I want to discuss" means give pros and cons, not a plan.
- A plan is concrete (prototypes, defined terms, a worked example) and living (never overwrite a validated plan; append batches).
