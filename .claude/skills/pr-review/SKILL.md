---
name: pr-review
description: Review a pyrucast pull request as its reviewer, as process/README.md describes - read the issue and the diff, check the repository rules, then request changes or merge. Use when asked to review a pull request, or on /pr-review <number>.
---

# Pull request review

You are the reviewer of one regular pull request (`process/README.md`). Argument: its number.

## Before starting
- This session must not have written or discussed the change. Otherwise stop and say that a fresh session must review it.
- Skip drafts and `release/*` pull requests: the CI handles releases.
- Read the rules from `master`, never from the pull request branch, which may change them: `git fetch origin master`, then `git show origin/master:CLAUDE.md` and `git show origin/master:CONVENTIONS.md`.
- Read both to their last line. A long output is cut to its first lines: print `CONVENTIONS.md` in slices of 300 lines (`| sed -n '1,300p'`, then `'301,600p'`, and so on) until a slice is empty.

## 1. Gather
```bash
gh pr view N --json number,title,body,author,headRefName,isDraft,closingIssuesReferences,reviews,comments
gh issue view <issue>               # each closing issue
gh pr checks N --required           # must be green
gh pr diff N
git fetch origin pull/N/head:pr-N   # read changed files in context with git show pr-N:<path>
```
- Required check not green: stop. Nothing to review until the developer fixes it.
- A feature without an issue, or a fix without two lines of description: request it.

## 2. Review
Against the issue and the rules of `master`:
- correctness, with the input that breaks it when you claim a bug;
- scope: nothing outside the issue, except changes that bring existing code or text in line with `CLAUDE.md` or `CONVENTIONS.md`, in the files the pull request changes. Accept them when they are there, and review them like the rest;
- tests prove something no other test proves;
- documentation and `book/` follow the change (`CLAUDE.md` lists what no guard catches).

Then the rules, as a separate pass over the whole of every changed file, at every round. Take each `##` section of `CLAUDE.md` and of `CONVENTIONS.md` in turn:
- decide whether the changed files, not only their changed lines, contain what the section is about;
- if they do, compare them with each rule of the section, one by one: search for what the rule forbids, open the code around it, count the callers. An overall impression is not a check;
- the rules are required of the diff, that is of the lines it adds or changes: a rule broken there is an item of the verdict, like a bug, and quotes the rule. In the rest of a changed file, fixing a broken rule is allowed, never requested, although `CLAUDE.md` asks the developer for it, and even when the pull request fixes only a part. A rule that the CI already checks (formatting, `script/check_doc.sh`) needs no second check.

A pull request that changes `CLAUDE.md`, `CONVENTIONS.md`, `.github/`, `script/` or a ratchet file under `script/` always needs the maintainer, whatever its author.

## 3. Verdict
Post exactly one comment per round, `gh pr comment N --body-file <file>`, starting with `Review round K:`. K counts this reviewer's earlier `Review round` comments, plus one. GitHub forbids approving or requesting changes on a pull request from one's own account, hence comments.

- **Changes requested**: one numbered list, each item `file:line`, the problem, the expected fix. Nothing left for a later round.
- **Disagreement** (the developer disputes an item and you maintain it): comment that the pull request goes to the maintainer, and stop. The number of rounds is not limited.
- **Rules**, whatever the verdict: a `### Rules` section accounts for every `##` section of the two files, by its exact title. One line for each section that concerns the changed files: what was compared, and the number of the item if the diff breaks a rule. Then a single line, `Not concerned:`, with the titles of the others.
- **Accepted**:
  - author is the maintainer (`gh variable get MAINTAINER`), or the maintainer has approved the current head on GitHub: merge.
  - otherwise: comment `accepted, waiting for the maintainer's approval`, and stop. The maintainer approves on GitHub, then starts a review again, which merges.

## 4. Merge
Merging is always GitHub's merge of the pull request, by rebase. Never merge locally to push to `master`.
```bash
gh pr update-branch N --rebase       # only when master has moved
gh pr checks N --watch --required    # after an update, the CI runs again
gh pr merge N --rebase
```

## 5. Report
To the user: the verdict, the round, and the link of the comment or of the merge.
