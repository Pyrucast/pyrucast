#!/usr/bin/env bash
# pyrucast — checks, then publishes `pyrucast-macros` on crates.io.
#
# A **manual** step, and a rare one: the macro tooling moves far more slowly
# than the library, and `release.yml` publishes only the root package. As long
# as the version declared in `Cargo.toml` does not exist on crates.io,
# `cargo package` / `cargo publish` of `pyrucast` fail — the dependency has a
# `path` **and** a version, so cargo looks it up in the index.
#
#   bash script/publish_macros.sh
#
# Publishes the version `master` declares and changes no file. A new number
# first goes through a regular pull request, which writes it into
# `macros/Cargo.toml` and into the dependency in `Cargo.toml`: the two cannot
# diverge, or the publication would unblock nothing.
#
# Once the crate is published, `script/set_new_version.sh` takes over.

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
[ $# -eq 0 ] || die "no argument expected: the number changes through a pull request"
branch="$(git rev-parse --abbrev-ref HEAD)"
[ "$branch" = master ] || die "must be on master (currently: $branch)"
[ -z "$(git status --porcelain)" ] || die "working tree not clean — commit/stash first:
$(git status --porcelain)"
git fetch --quiet origin master
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/master)" ] \
    || die "master differs from origin/master — only a merged version is published"

[ -n "${CARGO_REGISTRY_TOKEN:-}" ] || [ -f "${CARGO_HOME:-$HOME/.cargo}/credentials.toml" ] \
    || die "no crates.io token — 'cargo login', or CARGO_REGISTRY_TOKEN in the environment"

version="$(version_of "$MANIFEST")"
required="$(required_version)"
[ "$required" = "$version" ] || die "Cargo.toml requires $CRATE $required, and $version \
would be published — publishing one would not unblock the other"

step "Does crates.io already know $CRATE $version?"
if published "$version"; then
    die "$CRATE $version is already published — raise the number in $MANIFEST and
in Cargo.toml through a pull request"
fi
echo "no — the number is free."

# ── 1. Checks ────────────────────────────────────────────────────────────────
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

# ── 2. Publishing ────────────────────────────────────────────────────────────
echo
echo "OK: $CRATE $version is green, with no warning, package included."
echo "crates.io is a one-way door: a published number cannot be taken back."
read -rp "Publish $CRATE $version on crates.io? [y/N] " confirm
[[ "$confirm" =~ ^[yY]$ ]] || die "cancelled"

step "cargo publish"
cargo publish -p "$CRATE"

# ── 3. Waiting for the index ─────────────────────────────────────────────────
# `cargo publish` returns before the index serves the version. Until it does,
# `cargo package` of `pyrucast` fails exactly as it did before the publication
# — waiting for it here avoids believing the publication failed.
step "Waiting for the crates.io index"
served=false
for _ in $(seq 1 60); do
    if [ "$(http_status "$version")" = 200 ]; then
        served=true
        echo "crates.io serves $CRATE $version."
        break
    fi
    sleep 5
done
[ "$served" = true ] || die "crates.io still does not serve $version after 5 minutes \
— check https://crates.io/crates/$CRATE before releasing pyrucast"

echo
echo "Done: $CRATE $version published."
echo "Next: bash script/set_new_version.sh"
