#!/usr/bin/env bash
# pyrucast — opens the release pull request of a new version.
#
#   bash script/set_new_version.sh            # release pull request
#   bash script/set_new_version.sh --draft    # dry run: checks and packages only
#
# 1. requires master, clean and up to date with origin/master;
# 2. asks for the new version number;
# 3. creates the branch release/X.Y.Z and writes the number into Cargo.toml,
#    the project's only version declaration (`pyproject.toml` reads it through
#    `dynamic = ["version"]`);
# 4. commits, pushes the branch and opens the pull request.
#
# Checks nothing: the release pull request runs every check in the CI, and
# `check_new_version.sh` runs them locally beforehand. From the maintainer's
# account, the CI then merges, tags and publishes (process/README.md).
#
# A draft is closed after the dry run, never turned into a ready pull request:
# the CI does not run again on that change. Delete the branch of a closed release
# pull request, here and on GitHub, before opening the same version again.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

draft=()
case "${1:-}" in
    "") ;;
    --draft) draft=(--draft) ;;
    *) echo "usage: $0 [--draft]" >&2; exit 2 ;;
esac

bold=$(tput bold 2>/dev/null || true)
reset=$(tput sgr0 2>/dev/null || true)
step() { printf '\n%s>>> %s%s\n' "$bold" "$1" "$reset"; }
die()  { printf '\nERROR: %s\n' "$1" >&2; exit 1; }

# ── 1. Git preconditions ─────────────────────────────────────────────────────
branch="$(git rev-parse --abbrev-ref HEAD)"
[ "$branch" = "master" ] || die "must be on master (currently: $branch)"
[ -z "$(git status --porcelain)" ] || die "working tree not clean — commit/stash first:
$(git status --porcelain)"
git fetch --quiet origin master
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/master)" ] \
    || die "master differs from origin/master — pull first"

# shellcheck source=/dev/null
. ./.venv/bin/activate

# ── 2. New version number ────────────────────────────────────────────────────
current="$(sed -nE 's/^version = "(.*)"/\1/p' Cargo.toml | head -1)"

echo "Current version: $current"
read -rp "New version: " new_version

[ -n "$new_version" ] || die "empty version"
[[ "$new_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.]+)?$ ]] \
    || die "invalid version format (expected: X.Y.Z): $new_version"
git rev-parse -q --verify "refs/tags/v$new_version" >/dev/null \
    && die "tag v$new_version already exists"

release="release/$new_version"
read -rp "Open the release pull request $release${draft:+ (draft)}? [y/N] " confirm
[[ "$confirm" =~ ^[yY]$ ]] || die "cancelled"

# ── 3. Branch and files ──────────────────────────────────────────────────────
step "Branch $release"
git switch -c "$release"

step "Updating Cargo.toml"
sed -i -E "s/^version = \".*\"/version = \"$new_version\"/" Cargo.toml
# A sed that matches nothing says nothing: the file is read back.
written="$(sed -nE 's/^version = "(.*)"/\1/p' Cargo.toml | head -1)"
[ "$written" = "$new_version" ] \
    || die "Cargo.toml declares $written after the update (expected $new_version)"

step "cargo check (regenerates Cargo.lock)"
RUST_FONTCONFIG_DLOPEN=1 cargo check --quiet

# ── 4. Commit, push, pull request ────────────────────────────────────────────
step "Commit, push and pull request"
git add Cargo.toml
git commit -m "chore: version $new_version"
git push --set-upstream origin "$release"
gh pr create "${draft[@]}" --base master --head "$release" \
    --title "chore: version $new_version" \
    --body "Release pull request of v$new_version (process/README.md)."
