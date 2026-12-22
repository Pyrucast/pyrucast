# Pull request and release process

Nothing enters `master` without a pull request and a green CI.

- **Developer**: makes the change and carries the pull request to the end. Anyone can be the developer, the maintainer included.
- **Reviewer**: reviews the pull request and merges it. The reviewer never reviews their own work, and starts from the issue and the diff only.
- **Maintainer**: settles disagreements, approves the pull requests of other developers, and is the only one to release.

## Regular pull request

![Regular pull request](pull-request.svg)

1. The **developer** opens a pull request linked to an issue, with the code, the tests and the documentation together. For a small fix, two lines of description replace the issue.
2. The CI checks it. If it is red, the **developer** fixes it; nobody reviews before it is green.
3. The **reviewer** accepts it, or sends back one list of changes. There are as many rounds as needed. If the **developer** and the **reviewer** disagree, the **maintainer** decides.
4. Once accepted, the **reviewer** merges it on GitHub. If it does not come from the maintainer, the **maintainer** approves it first.

## Release pull request

![Release pull request](release.svg)

1. The **maintainer** runs all the checks, then opens the release pull request, which changes only the version number. Another developer who needs a release asks the maintainer.
2. The CI runs the full checks and builds the packages. If everything is green, it merges, tags and publishes by itself.

The **reviewer** does not take part. Nobody merges a release pull request by hand: GitHub blocks it until everything is green, then the CI merges it.

For a dry run, the **maintainer** opens the pull request as a draft: the CI checks and builds, without merging or publishing. The draft is then closed.

## On failure

- Regular pull request: the **developer** fixes it on the same branch.
- Release pull request, before the merge: the **maintainer** closes it, has the problem fixed through a regular pull request, then opens a new one.
- Publication, before anything is published: the **maintainer** starts it again.
- Publication, once a package is published: a published version is never replaced. The **maintainer** releases a fix version.
