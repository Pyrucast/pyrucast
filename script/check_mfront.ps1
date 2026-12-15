# Lois MFront - les tests qui compilent une loi avec `mfront`.
#
# Lancer :   .\script\check_mfront.ps1
#
# Ce bloc n'appartient pas a `check_all` : un developpeur qui ne touche pas a
# cette interface n'a pas a installer TFEL. Il est appele quand on y touche,
# et par le job `check` de `ci.yml` sur une PR de release.
#
# `mfront` et les bibliotheques de TFEL doivent etre dans le PATH.
#
# Il ne recompile pas l'extension : `check_python.ps1` s'en charge.

. "$PSScriptRoot\_common.ps1"

Require-Module-Pyrucast

# Sans cette garde, `pytest -m mfront` ne trouverait que des tests *skippes* et
# rendrait 0 : la verification passerait au vert sans rien avoir verifie.
if (-not (Get-Command mfront -ErrorAction SilentlyContinue)) {
    Write-Error "mfront manque - installer TFEL 5.1.0 ou plus recent et l'ajouter au PATH."
    exit 2
}

Step "pytest -m mfront" { python -m pytest -m mfront }

Write-Host "OK : mfront."
