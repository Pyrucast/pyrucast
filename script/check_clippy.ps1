# Clippy - le meme code relu sous quatre jeux de features.
#
# Lancer :   .\script\check_clippy.ps1

. "$PSScriptRoot\_common.ps1"

# Quatre passes, parce qu'un avertissement peut n'exister que dans l'un des
# jeux : le code derriere un `cfg` n'est compile que s'il est demande. La 0.3.1
# l'a montre - `cargo clippy --fix` lance sur le jeu par defaut avait laisse
# intacts les `if` imbriques de `src/viz/`, que la quatrieme passe a rattrapes.
#
# This block is not part of `check_all`: it costs too much for the daily loop,
# which keeps only the first pass (`check_rust.ps1`). It is run when a version
# is prepared: by `check_new_version.sh` locally, and by the `check-release`
# job of `release.yml`.
Step "cargo clippy (defaut) -D warnings" `
    { cargo clippy --workspace --all-targets -- -D warnings }
Step "cargo clippy --features viz -D warnings" `
    { cargo clippy --workspace --all-targets --features viz -- -D warnings }
Step "cargo clippy --features extension-module,viz -D warnings" `
    { cargo clippy --workspace --all-targets --features extension-module,viz -- -D warnings }
Step "cargo clippy --features extension-module,viz,viz-interactive,abi3 -D warnings" `
    { cargo clippy --workspace --all-targets --features extension-module,viz,viz-interactive,abi3 -- -D warnings }

Write-Host "OK : clippy."
