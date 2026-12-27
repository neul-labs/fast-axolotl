# Contributing

Thanks for your interest in contributing. This project is part of an active development portfolio; APIs and behavior may change between releases. Issues and PRs are welcome.

## Claiming an issue

1. Pick an open issue labelled [`good first issue`](https://github.com/neul-labs/fast-axolotl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/neul-labs/fast-axolotl/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22). Each one has a **Where**, a **What to do** and a **Done when** section.
2. Comment **"I'd like to take this"** on the issue. If nobody else has claimed it, it is yours; no need to wait for a reply.
3. If there is no pull request or update from you within **7 days**, the issue is released and someone else may take it. Comment again if you need more time.
4. One issue per pull request. Link it with `Fixes #N`, meet every "Done when" item, and run the same checks CI runs. Small, focused pull requests are reviewed and merged quickly.
5. Want more? Each merged pull request is credited in the release notes, and contributors with merged work can list it on their [Neul Labs talent profile](https://github.com/neul-labs/talent). After a few merged pull requests we invite regular contributors to the organization's Contributors team.

## Reporting issues

When opening an issue, please include:

- The version (or commit) you're on
- Your platform / language runtime version
- A minimal reproduction
- What you expected vs. what happened

If you have a fix or workaround, mention it — even partial information helps.

## Pull requests

1. **Fork** the repository and create a feature branch from `main`.
2. **Make focused changes**: keep each PR scoped to one logical change.
3. **Add tests** for new behavior or bug fixes when there's a reasonable place to put them.
4. **Run existing tests** locally and ensure they pass.
5. **Write a clear commit message** that explains *why* the change is needed, not just *what* changed.
6. **Open a PR** with a description that covers motivation, approach, and any tradeoffs.

Smaller, well-described PRs are merged faster than large multi-purpose ones.

## Code style

- Match the existing style in the file you're editing.
- If the repo has a formatter or linter configured (`rustfmt`, `black`, `prettier`, etc.), run it before pushing.
- Add type annotations where the language supports them.
- Avoid drive-by reformatting unrelated code in the same PR.

## Tests

- Add tests for new behavior when there's a reasonable place to put them.
- Update tests that the change breaks rather than deleting them; if behavior is genuinely deprecated, document why in the PR.

## Documentation

- Update the README or docs site (`documentation/`) when public behavior changes.
- New features that are reachable from the public API need at least a one-paragraph note.

## Areas that need help

- Documentation polish and missing examples
- Test coverage on edge cases
- Platform-specific bug reports
- Real-world usage notes

## Releasing

Maintainers only. Add the release's entries under a new `## [X.Y.Z] - YYYY-MM-DD` heading in `CHANGELOG.md`, bump the version in `Cargo.toml`, and merge that to `main`.
Then tag the merge commit `vX.Y.Z` and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`).
The release workflow creates a **draft** GitHub Release with that `CHANGELOG.md` section as its notes (it fails if the section is missing). Publishing the draft starts the PyPI publish workflow.

## Code of conduct

- Be respectful and constructive.
- Focus on technical merit.
- Help others learn and improve.
- Don't tolerate harassment.

## Questions

Open an issue tagged `question` if you're unsure about:

- Whether a contribution is in scope
- How to set up the development environment
- Architecture or design decisions
- Whether a feature is planned

For security matters, report privately through [Report a vulnerability](https://github.com/neul-labs/fast-axolotl/security/advisories/new). For everything else, open an issue or start a discussion.

## Finding work and getting help

- All open work is on the Neul Labs roadmap board: https://github.com/orgs/neul-labs/projects/1. Each item has a priority (P0 is most urgent) and a size (S is under two hours, M about a day, L several days).
- `good first issue` marks small, self-contained work. `help wanted` means the maintainers would welcome a contribution. `agent-ready` issues name the files involved and have "Done when" criteria, so they suit a coding agent.
- Comment on an issue to claim it before you start, and link it from your pull request.
- Build, test and lint commands for this repository are in `AGENTS.md`.
- Ask questions in the Q&A category of this repository's [Discussions](https://github.com/neul-labs/fast-axolotl/discussions).
- The organization-wide [contributing guide](https://github.com/neul-labs/.github/blob/main/CONTRIBUTING.md) and [code of conduct](https://github.com/neul-labs/.github/blob/main/CODE_OF_CONDUCT.md) also apply.
- If you'd like ongoing guidance while you contribute, see the [Open Source Mentorship Programme](https://github.com/orgs/neul-labs/discussions/1).


Build the documentation locally with `uvx --with mkdocs-material mkdocs build --strict -f documentation/mkdocs.yml`.
