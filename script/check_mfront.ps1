# Lois MFront - les tests qui compilent une loi avec `mfront`.
#
# Lancer :   .\script\check_mfront.ps1
#
# This block is not part of `check_all`: a developer who does not touch this
# interface does not have to install TFEL. It is run when the interface is
# touched, and by the `check-release` job of `release.yml`.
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
