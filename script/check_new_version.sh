#!/usr/bin/env bash
# pyrucast — every check a release pull request runs, locally, before
# `set_new_version.sh`: the CI runs them anyway, this script only fails faster.
#
# The five blocks of `check_all.sh`, then the blocks it leaves out because they
# need gmsh, medcoupling or TFEL (`mfront`), then clippy and `cargo package`.
# The blocks are **called**, not copied: a copy would drift from them.

set -euo pipefail
cd "$(dirname "$0")/.."

bash script/check_all.sh
for c in gmsh medcoupling mfront clippy; do
    printf '\n═══ check_%s ═══\n' "$c"
    bash "script/check_$c.sh"
done

# A green repository says nothing about the **package**. `cargo package`
# unpacks the .crate into target/package and compiles it: it is the only pass
# that sees what `exclude` took along.
printf '\n═══ cargo package ═══\n'
# shellcheck source=/dev/null
. script/_common.sh
cargo package --quiet

echo
echo "OK: everything a release pull request checks passes."
