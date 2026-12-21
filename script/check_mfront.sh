#!/usr/bin/env bash
# Lois MFront — les tests qui compilent une loi avec `mfront`.
#
# This block is not part of `check_all`: a developer who does not touch this
# interface does not have to install TFEL. It is run when the interface is
# touched, and by the `check-release` job of `release.yml`.
#
# `mfront` doit être dans le PATH et ses bibliothèques trouvables (sous Linux,
# LD_LIBRARY_PATH si TFEL n'est pas installé dans un répertoire du système).
#
# Il ne recompile pas l'extension : `check_python.sh` s'en charge.

. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

require_module

# Sans cette garde, `pytest -m mfront` ne trouverait que des tests *skippés* et
# rendrait 0 : la vérification passerait au vert sans rien avoir vérifié.
mfront --version >/dev/null 2>&1 || {
    echo "ERREUR : 'mfront' manque ou ne démarre pas — installer TFEL 5.2.0 ou plus" >&2
    echo "         récent, l'ajouter au PATH et ses bibliothèques à LD_LIBRARY_PATH." >&2
    exit 2
}

step "pytest -m mfront" python -m pytest -m mfront

echo "OK : mfront."
