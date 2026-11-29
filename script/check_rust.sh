#!/usr/bin/env bash
# Cœur Rust — tests unitaires, d'intégration et doctests, toutes couches
# optionnelles compilées, plus un contrôle du build sans feature.

. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

# Un rôle par pas, et le choix du jeu de features n'est pas neutre.
#
# `cargo test` exécute déjà les doctests : les relancer par un `--doc` explicite
# serait une pure répétition, de 20 s mesurées le 2026-11-29 pour 1036 doctests.
#
# Les doctests tournent sous `viz`, **pas** sous `viz-interactive`. L'édition
# 2024 les fusionne en un seul binaire, compilé d'un bloc : le graphe de
# dépendances ne pèse presque plus sur eux. Mesuré le 2026-11-29, 20,3 s sous
# `viz` (131 crates) contre 20,5 s sous `viz-interactive` (193 crates — winit,
# Wayland, X11, tiny-skia).
#
# La couche interactive est **compilée sans être testée** : elle ne porte
# aucun test (960 lignes de fenêtre winit, que rien ne peut exercer sans écran),
# et un `build` suffit à garantir qu'elle compile encore. Il coûte 6 s quand les
# deux jeux sont en cache, 30 s au premier basculement.
#
# Les doctests de la surface Python — `impl_aggregate_pymethods!`, les macros de
# `src/py/field_macros.rs` — ne se compilent que sous `python-api` : sans un pas
# à eux, ils ne tourneraient nulle part. Ce pas relance les doctests sous
# `viz,python-api`, tous et pas ceux-là seuls : l'édition 2024 compile les
# doctests fusionnés d'un bloc, avant d'appliquer le filtre — mesuré, 16,8 s avec
# un filtre qui n'en retenait que six. Filtrer ne gagnerait rien et oublierait le
# prochain doctest `python-api` écrit ailleurs. Coût mesuré : 37 s après un
# `touch src/lib.rs` (15,7 s de compilation, 18,9 s de doctests), ~98 s à froid.
# Il lie libpython, comme tout binaire pyo3 sans `extension-module`.
#
# Le `clippy` par défaut, enfin : la bibliothèque se veut du **Rust pur** sans
# feature, et sans lui plus rien ne compilerait cette configuration-là. C'est un
# `clippy` et non un `check` : il compile la même chose, pour 1 s de plus
# mesurée, et refuse en prime ce que les lints du workspace refusent — un
# `Result` qui ne peut pas échouer, par exemple (`Cargo.toml`, `clippy.toml`).
# Les trois autres jeux de features ne passent sous clippy qu'à la release
# (`check_clippy.sh`).
#
# `--workspace` : le dépôt tient deux paquets depuis que `macros/` existe, et
# cargo, dans un workspace à paquet racine, ne construit que la racine par
# défaut. Sans ce drapeau la crate de macros ne serait ni compilée ni testée
# ici — elle passerait sous tous les garde-fous.
step "cargo clippy (features par défaut) -D warnings" \
    cargo clippy --workspace --all-targets -- -D warnings
step "cargo test --features viz"               cargo test --workspace --features viz
step "cargo test --features viz,python-api --doc" \
    cargo test --features viz,python-api --doc
step "cargo build --features viz-interactive"  cargo build --features viz-interactive
# L'allocateur `spill` est global au processus : ses tests pilotent `solve_peak`
# dans des processus fils, et ce binaire n'a l'allocateur que sous la feature.
step "cargo test --features spill --test spill" cargo test --features spill --test spill

echo "OK : Rust."
