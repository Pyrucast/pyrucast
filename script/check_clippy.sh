#!/usr/bin/env bash
# Clippy — le même code relu sous quatre jeux de features.

. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

# Quatre passes, parce qu'un avertissement peut n'exister que dans l'un des
# jeux : le code derrière un `cfg` n'est compilé que s'il est demandé. La
# 0.3.1 l'a montré — `cargo clippy --fix` lancé sur le jeu par défaut avait
# laissé intacts les `if` imbriqués de `src/viz/`, que la quatrième passe a
# rattrapés.
#
# This block is not part of `check_all`: it costs too much for the daily loop,
# which keeps only the first pass (`check_rust.sh`). It is run when a version
# is prepared: by `check_new_version.sh` locally, and by the `check-release`
# job of `release.yml`.
step "cargo clippy (défaut) -D warnings" \
    cargo clippy --workspace --all-targets -- -D warnings
step "cargo clippy --features viz -D warnings" \
    cargo clippy --workspace --all-targets --features viz -- -D warnings
step "cargo clippy --features extension-module,viz -D warnings" \
    cargo clippy --workspace --all-targets --features extension-module,viz -- -D warnings
step "cargo clippy --features extension-module,viz,viz-interactive,abi3 -D warnings" \
    cargo clippy --workspace --all-targets --features extension-module,viz,viz-interactive,abi3 -- -D warnings

echo "OK : clippy."
