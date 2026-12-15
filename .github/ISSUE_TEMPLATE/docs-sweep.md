---
name: Documentation sweep
about: A release's check that every document matches the library it ships. For the maintainer.
title: "Bring every document up to date for X.Y.Z"
labels: []
---

Part of the release of X.Y.Z. Replace X.Y.Z with the version and P.Q.R with the previous one, put this issue in the version's milestone, and add it to the release's issue as a sub-issue. It covers what changed since `vP.Q.R` (`git diff vP.Q.R..dev`) and what the previous release's documentation sweep deferred. It goes last among the sweeps, after every change it describes.

## Pages against the code

- [ ] The user's pages that `cmake/EmrysFilterUserPages.cmake` lists, the README, `AGENTS.md`, the skills in `skills/`, and the reference's main page, `docs/reference/mainpage.md`: each name, signature, and statement of what a form, filter, or model takes or refuses matches the headers on `dev`, for each header the diff changes.
- [ ] No page says that something is planned or missing when it exists, or describes something removed or renamed.

## Issues the documents cite

- [ ] Each `#N` in the documents and in code comments that cites planned work points at an open issue. A closed one is replaced by the decision or page that settled it, or removed.

## Design reviews and the roadmap

- [ ] Each review in `docs/guide/` has its answered questions recorded as decisions in `docs/design/decisions.md`, and no question it lists as open has been answered elsewhere.
- [ ] `docs/design/roadmap.md` has no finished item, and no item specific enough to be an issue.

## The changelog

- [ ] The Unreleased section of `CHANGELOG.md` reads as the release notes of X.Y.Z: each change a user can see is in it, and each breaking one carries **Breaking:** and says what to write instead.

## Deferred

What this sweep leaves for the next one, each with its reason.
