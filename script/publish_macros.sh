#!/usr/bin/env bash
# pyrucast — checks, then publishes `pyrucast-macros` on crates.io.
#
# A **manual** step, and a rare one: the macro tooling moves far more slowly
# than the library, and `release.yml` publishes only the root package. As long
# as the version declared in `Cargo.toml` does not exist on crates.io,
# `cargo package` / `cargo publish` of `pyrucast` fail — the dependency has a
# `path` **and** a version, so cargo looks it up in the index.
#
#   bash script/publish_macros.sh            # publishes the current version
#   bash script/publish_macros.sh 0.1.1      # moves it to 0.1.1, then publishes
#
# Given a number, the script updates `macros/Cargo.toml`, the version of the
# dependency in `Cargo.toml`, and commits — the two cannot diverge, or the
# publication would unblock nothing.
#
# Pushes nothing, and leaves the `pyrucast` tag alone: once the crate is
# published, `script/set_new_version.sh` takes over.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CRATE=pyrucast-macros
MANIFEST=macros/Cargo.toml

bold=$(tput bold 2>/dev/null || true)
reset=$(tput sgr0 2>/dev/null || true)
step() { printf '\n%s>>> %s%s\n' "$bold" "$1" "$reset"; }
die()  { printf '\nERROR: %s\n' "$1" >&2; exit 1; }

version_of() { sed -nE 's/^version = "(.*)"/\1/p' "$1" | head -1; }

# The version `pyrucast` requires of its dependency. Publishing another number
# would not unblock its `cargo package`: this is the one cargo looks up.
required_version() {
    sed -nE "s/^$CRATE = \{.*version = \"([^\"]+)\".*/\1/p" Cargo.toml | head -1
}

# 200 = already published, 404 = free number. Anything else — proxy, outage,
# dropped connection — is an **unknown answer**, not a permission: reading it
# as "free" would publish a number already taken, or tag on a publication that
# never went out. A number already taken cannot be reused, even with identical
# content.
#
# The `User-Agent` is not decorative: crates.io answers **403** to a request
# that does not name itself, and curl's default agent is one. `cargo` gets
# through because it sends its own.
UA="pyrucast publish_macros.sh (https://github.com/Pyrucast/pyrucast)"
http_status() {
    curl -sS -A "$UA" -o /dev/null -w '%{http_code}' \
        "https://crates.io/api/v1/crates/$CRATE/$1" 2>/dev/null || echo 000
}
published() {
    local code
    code="$(http_status "$1")"
    case "$code" in
        200) return 0 ;;
        404) return 1 ;;
        *) die "crates.io answers $code for $CRATE $1 — cannot tell whether \
the number is free" ;;
    esac
}

# ── 0. Preconditions ─────────────────────────────────────────────────────────
branch="$(git rev-parse --abbrev-ref HEAD)"
[ "$branch" = master ] || die "must be on master (currently: $branch)"
[ -z "$(git status --porcelain)" ] || die "working tree not clean — commit/stash first:
$(git status --porcelain)"

[ -n "${CARGO_REGISTRY_TOKEN:-}" ] || [ -f "${CARGO_HOME:-$HOME/.cargo}/credentials.toml" ] \
    || die "no crates.io token — 'cargo login', or CARGO_REGISTRY_TOKEN in the environment"

current="$(version_of "$MANIFEST")"
new_version="${1:-$current}"
[[ "$new_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.]+)?$ ]] \
    || die "invalid version format (expected: X.Y.Z): $new_version"

step "Does crates.io already know $CRATE $new_version?"
if published "$new_version"; then
    die "$CRATE $new_version is already published — give a higher number:
    bash script/publish_macros.sh <X.Y.Z>"
fi
echo "no — the number is free."

# ── 1. The number, on both sides ─────────────────────────────────────────────
if [ "$new_version" != "$current" ]; then
    step "Updating $MANIFEST and the dependency ($current → $new_version)"
    sed -i -E "0,/^version = \".*\"/s//version = \"$new_version\"/" "$MANIFEST"
    sed -i -E "s/^($CRATE = \{.*version = )\"[^\"]+\"/\1\"$new_version\"/" Cargo.toml
    # A sed that matches nothing says nothing: without reading the file back,
    # the gap would show only at publication, with the number already burnt.
    [ "$(version_of "$MANIFEST")" = "$new_version" ] \
        || die "$MANIFEST declares $(version_of "$MANIFEST") after the update"
fi

required="$(required_version)"
[ "$required" = "$new_version" ] || die "Cargo.toml requires $CRATE $required, and $new_version \
would be published — publishing one would not unblock the other"

# ── 2. Checks ────────────────────────────────────────────────────────────────
# The crate alone first, then its consumer: a procedural macro proves nothing
# until a caller has expanded it, and `pyrucast` compiles it only under
# `python-api`.
step "cargo fmt --check"
cargo fmt -p "$CRATE" -- --check

step "cargo clippy -D warnings"
cargo clippy -p "$CRATE" --all-targets -- -D warnings

step "cargo test"
cargo test -p "$CRATE"

# `-D warnings`: `check_doc.sh` documents only the root lib, so nothing else
# rereads the rustdoc of this crate.
step "cargo doc --no-deps -D warnings"
RUSTDOCFLAGS="-D warnings" cargo doc -p "$CRATE" --no-deps

step "cargo check --features python-api (the consumer expands the macro)"
cargo check --features python-api --all-targets

# `cargo package` unpacks the .crate and compiles it: the only pass that sees
# what packaging took along, and what it left behind.
step "cargo package (the unpacked package compiles)"
cargo package -p "$CRATE"

step "cargo publish --dry-run"
cargo publish -p "$CRATE" --dry-run

# ── 3. Publishing ────────────────────────────────────────────────────────────
echo
echo "OK: $CRATE $new_version is green, with no warning, package included."
echo "crates.io is a one-way door: a published number cannot be taken back."
read -rp "Publish $CRATE $new_version on crates.io? [y/N] " confirm
[[ "$confirm" =~ ^[yY]$ ]] || die "cancelled"

if [ "$new_version" != "$current" ]; then
    step "git commit (version $new_version)"
    # No `Cargo.lock`: the repository ignores it (a library), and `git add` of
    # an ignored file fails.
    git add "$MANIFEST" Cargo.toml
    git commit -m "chore(macros): version $new_version"
fi

step "cargo publish"
cargo publish -p "$CRATE"

# ── 4. Waiting for the index ─────────────────────────────────────────────────
# `cargo publish` returns before the index serves the version. Until it does,
# `cargo package` of `pyrucast` fails exactly as it did before the publication
# — waiting for it here avoids believing the publication failed.
step "Waiting for the crates.io index"
served=false
for _ in $(seq 1 60); do
    if [ "$(http_status "$new_version")" = 200 ]; then
        served=true
        echo "crates.io serves $CRATE $new_version."
        break
    fi
    sleep 5
done
[ "$served" = true ] || die "crates.io still does not serve $new_version after 5 minutes \
— check https://crates.io/crates/$CRATE before tagging pyrucast"

echo
echo "Done: $CRATE $new_version published."
if [ "$new_version" != "$current" ]; then
    echo "Local commit created, not pushed: git push"
fi
echo "Next: bash script/set_new_version.sh"
