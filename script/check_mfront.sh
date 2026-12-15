#!/usr/bin/env bash
# Lois MFront — les tests qui compilent une loi avec `mfront`.
#
# Ce bloc n'appartient pas à `check_all` : un développeur qui ne touche pas à
# cette interface n'a pas à installer TFEL. Il est appelé quand on y touche,
# et par le job `check` de `ci.yml` sur une PR de release.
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
    echo "ERREUR : 'mfront' manque ou ne démarre pas — installer TFEL 5.1.0 ou plus" >&2
    echo "         récent, l'ajouter au PATH et ses bibliothèques à LD_LIBRARY_PATH." >&2
    exit 2
}

step "pytest -m mfront" python -m pytest -m mfront

echo "OK : mfront."
