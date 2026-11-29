# Coeur Rust - tests unitaires, d'integration et doctests, toutes couches
# optionnelles compilees, plus un controle du build sans feature.
#
# Lancer :   .\script\check_rust.ps1

. "$PSScriptRoot\_common.ps1"

# Un role par pas, et le choix du jeu de features n'est pas neutre.
#
# `cargo test` execute deja les doctests : les relancer par un `--doc` explicite
# serait une pure repetition, de 20 s mesurees le 2026-11-29 pour 1036 doctests.
#
# Les doctests tournent sous `viz`, PAS sous `viz-interactive`. L'edition 2024
# les fusionne en un seul binaire, compile d'un bloc : le graphe de dependances
# ne pese presque plus sur eux. Mesure le 2026-11-29, 20,3 s sous `viz` (131
# crates) contre 20,5 s sous `viz-interactive` (193 crates).
#
# La couche interactive est compilee sans etre testee : elle ne porte aucun
# test (960 lignes de fenetre winit, que rien ne peut exercer sans ecran), et un
# `build` suffit a garantir qu'elle compile encore.
#
# Les doctests de la surface Python - `impl_aggregate_pymethods!`, les macros de
# `src/py/field_macros.rs` - ne se compilent que sous `python-api` : sans un pas
# a eux, ils ne tourneraient nulle part. Ce pas relance les doctests sous
# `viz,python-api`, tous et pas ceux-la seuls : l'edition 2024 compile les
# doctests fusionnes d'un bloc, avant d'appliquer le filtre - mesure, 16,8 s avec
# un filtre qui n'en retenait que six. Filtrer ne gagnerait rien et oublierait le
# prochain doctest `python-api` ecrit ailleurs. Cout mesure : 37 s apres un
# `touch src/lib.rs` (15,7 s de compilation, 18,9 s de doctests), ~98 s a froid.
# Il lie libpython, comme tout binaire pyo3 sans `extension-module`.
#
# Le `clippy` par defaut, enfin : la bibliotheque se veut du Rust pur sans
# feature, et sans lui plus rien ne compilerait cette configuration-la. C'est un
# `clippy` et non un `check` : il compile la meme chose, pour 1 s de plus
# mesuree, et refuse en prime ce que les lints du workspace refusent - un
# `Result` qui ne peut pas echouer, par exemple (`Cargo.toml`, `clippy.toml`).
# Les trois autres jeux de features ne passent sous clippy qu'a la release
# (`check_clippy.ps1`).
#
# `--workspace` : depuis que `macros/` existe, le depot tient deux paquets, et
# cargo ne construit que la racine par defaut. Sans ce drapeau la crate de
# macros passerait sous tous les garde-fous.
Step "cargo clippy (features par defaut) -D warnings" `
    { cargo clippy --workspace --all-targets -- -D warnings }
Step "cargo test --features viz"               { cargo test --workspace --features viz }
Step "cargo test --features viz,python-api --doc" `
    { cargo test --features viz,python-api --doc }
Step "cargo build --features viz-interactive"  { cargo build --features viz-interactive }

Write-Host "OK : Rust."
