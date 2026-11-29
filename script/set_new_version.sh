#!/usr/bin/env bash
# pyrucast — moves the project to a new version.
#
# 1. checks that everything is green and WITH NO WARNING: all of
#    `check_all.sh`, plus `check_clippy.sh`, the four passes no block covers;
# 2. asks for the new version number;
# 3. writes it into Cargo.toml — the project's only version declaration,
#    `pyproject.toml` reading it from there through `dynamic = ["version"]`;
# 4. commit + annotated tag `vX.Y.Z` on master.
#
# Pushes nothing: `git push && git push origin vX.Y.Z` stays a manual step.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

bold=$(tput bold 2>/dev/null || true)
reset=$(tput sgr0 2>/dev/null || true)
step() { printf '\n%s>>> %s%s\n' "$bold" "$1" "$reset"; }
die()  { printf '\nERROR: %s\n' "$1" >&2; exit 1; }

# ── 0. Git preconditions ─────────────────────────────────────────────────────
branch="$(git rev-parse --abbrev-ref HEAD)"
[ "$branch" = "master" ] || die "must be on master (currently: $branch)"
[ -z "$(git status --porcelain)" ] || die "working tree not clean — commit/stash first:
$(git status --porcelain)"

# shellcheck source=/dev/null
. ./.venv/bin/activate

# ── 1. Full checks, with no warning ──────────────────────────────────────────
# The checks **call** the blocks instead of copying them: a copy drifts from
# the blocks, in what it runs and not only in how long it takes — repeated
# doctests, skipped documentation guards or end-to-end examples — at the very
# moment a tag is set.
step "check_all (formatting, Rust, Python, examples, documentation)"
bash script/check_all.sh

# Clippy, on the other hand, belongs to no block of `check_all`: its four
# passes cost too much for the daily loop. They live in their own block,
# **called** here as it is by the CI `verify` job — copying the four lines on
# both sides would make them diverge at the very moment a tag is set.
step "check_clippy (four feature sets)"
bash script/check_clippy.sh

# A green repository says nothing about the **package**. `cargo package`
# unpacks the .crate into target/package and compiles it: it is the only pass
# that sees what `exclude` took along. An unanchored `archive/` pattern, for
# instance, takes `src/archive/` along, a module `lib.rs` declares, and
# `cargo publish` then refuses a version already tagged.
step "cargo package (the unpacked package compiles)"
cargo package --quiet

echo
echo "OK: everything is green, with no warning, package included."

# ── 2. New version number ────────────────────────────────────────────────────
current="$(sed -nE 's/^version = "(.*)"/\1/p' Cargo.toml | head -1)"

echo
echo "Current version: $current"
read -rp "New version: " new_version

[ -n "$new_version" ] || die "empty version"
[[ "$new_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.]+)?$ ]] \
    || die "invalid version format (expected: X.Y.Z): $new_version"
git rev-parse -q --verify "refs/tags/v$new_version" >/dev/null \
    && die "tag v$new_version already exists"

read -rp "Move from $current to $new_version on master? [y/N] " confirm
[[ "$confirm" =~ ^[yY]$ ]] || die "cancelled"

# ── 3. Updating the files ────────────────────────────────────────────────────
step "Updating Cargo.toml"
sed -i -E "s/^version = \".*\"/version = \"$new_version\"/" Cargo.toml
# A sed that matches nothing says nothing: without reading the file back, the
# gap would show only in CI, when the tag is pushed.
written="$(sed -nE 's/^version = "(.*)"/\1/p' Cargo.toml | head -1)"
[ "$written" = "$new_version" ] \
    || die "Cargo.toml declares $written after the update (expected $new_version)"

step "cargo check (regenerates Cargo.lock)"
cargo check --quiet

# ── 4. Commit + tag ──────────────────────────────────────────────────────────
step "git commit + tag v$new_version"
git add Cargo.toml
git commit -m "chore: version $new_version"
git tag -a "v$new_version" -m "pyrucast v$new_version"

echo
echo "Done: commit + tag v$new_version created on master (local only)."
echo "To publish: git push && git push origin v$new_version"
