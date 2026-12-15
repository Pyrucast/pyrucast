#!/usr/bin/env bash
# Interface gmsh — les tests qui exigent le module gmsh installé.
#
# This block is not part of `check_all`: a developer who does not touch this
# interface does not have to install gmsh. It is run when the interface is
# touched, and by the `check-release` job of `release.yml`.
#
# Il ne recompile pas l'extension : `check_python.sh` s'en charge.

. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

require_module

# Sans cette garde, `pytest -m gmsh` ne trouverait que des tests *skippés* et
# rendrait 0 : la vérification passerait au vert sans rien avoir vérifié.
python -c "import gmsh" 2>/dev/null || {
    echo "ERREUR : le module gmsh manque — 'pip install gmsh' dans le venv." >&2
    echo "         Linux : la roue gmsh embarque un libgmsh lié à OpenGL, donc" >&2
    echo "         les paquets système 'libglu1-mesa' et 'libopengl0' aussi." >&2
    exit 2
}

step "pytest -m gmsh" python -m pytest -m gmsh

echo "OK : gmsh."
