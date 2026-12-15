# Pull request and release process

Nothing enters `master` without a green CI. A regular pull request is reviewed by a fresh Opus session. A release pull request is fully checked by the CI, then merged and published with no further step when it comes from the maintainer's account.

Actors:
- **Developer**: the maintainer, a contributor, Qwen or Opus.
- **Opus reviewer**: a fresh Opus session that only knows the issue and the diff.
- **Maintainer**: owner of the repository. A pull request opened from the maintainer's account comes from the maintainer or one of the maintainer's agents; any other account is a contributor.

## Regular pull request

![Regular pull request](pull-request.svg)

Only the first push and each pushed fix start the CI by themselves. Starting the reviewer, fixing and merging are a matter of discipline.

The reviewer merges: right away for a pull request from the maintainer's account, after the maintainer's approval for any other account.

Merging always means merging the pull request on GitHub, with the merge button or `gh pr merge`. Nobody merges locally to push to `master`. When `master` has moved, the branch is updated on GitHub and the CI runs again before merging.

An issue is required for a feature. For a small fix, two lines in the pull request description are enough.

## Release pull request

![Release pull request](release.svg)

From the maintainer's account, a release needs no step after `set_new_version.sh`. The reviewer does not take part: the diff holds only the version number.

## On failure

- Red CI on a regular pull request: the developer fixes it on the same branch, and the CI starts again by itself.
- Red CI on the release pull request: nothing is merged. The fix goes through a regular pull request, then `set_new_version.sh` runs again.
- Publication fails before crates.io: nothing is published, the publication is started again by hand.
- Publication fails after crates.io: a published version is never replaced, a fix release follows.
