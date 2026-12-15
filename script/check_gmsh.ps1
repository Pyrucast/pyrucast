# Interface gmsh - les tests qui exigent le module gmsh installe.
#
# Lancer :   .\script\check_gmsh.ps1
#
# This block is not part of `check_all`: a developer who does not touch this
# interface does not have to install gmsh. It is run when the interface is
# touched, and by the `check-release` job of `release.yml`.
#
# Il ne recompile pas l'extension : `check_python.ps1` s'en charge.

. "$PSScriptRoot\_common.ps1"

Require-Module-Pyrucast

# Sans cette garde, `pytest -m gmsh` ne trouverait que des tests *skippes* et
# rendrait 0 : la verification passerait au vert sans rien avoir verifie.
python -c "import gmsh"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Le module gmsh manque - 'pip install gmsh' dans le venv."
    exit 2
}

Step "pytest -m gmsh" { python -m pytest -m gmsh }

Write-Host "OK : gmsh."
