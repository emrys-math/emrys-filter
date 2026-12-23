---
name: Release
about: The steps of a release, for the maintainer. Title it with the version.
title: "Release X.Y.Z"
labels: []
---

The steps of release X.Y.Z, in order. Replace X.Y.Z with the version and P.Q.R with the previous one, and put this issue in the version's milestone. Publishing the GitHub release is the one step that can't be undone, so every step that can fail comes before it, and the steps after it can be retried. A step that turns out wrong is fixed in `.github/ISSUE_TEMPLATE/release.md` as well as here, so the next release starts from the fix.

## Before the version commit

- [ ] Open the three sweeps from their templates, put each in the milestone, and add each to this issue as a sub-issue: documentation, efficiency, and benchmarks. Each covers what changed since `vP.Q.R` (`git diff vP.Q.R..dev`) and what the previous release's sweep deferred.
- [ ] **The `ci` stage** on `dev`'s head, as the sweeps open: `gh workflow run CI --ref dev -f all=true`. It runs what no pull request runs, among them clang-tidy, the Release builds, the build without exceptions, and macOS, so a failure there is found while the sweeps run, not after the version commit, and is fixed by a pull request of its own.
- [ ] **Every test file under the memory limit.** A pull request holds to the limit `ci.yml` sets only the test files it adds or edits, so a header change can push another one over it. `python tools/compile_cost.py build/clang --match tests` compiles each test file without ccache and gives its peak memory; a file over the limit is split by what it instantiates, unless `EXEMPT` in `tools/compile_memory.py` names it with the issue that gives the reason.
- [ ] Every other issue in the milestone is closed, or moved to a later one by the user.
- [ ] The three sweeps are closed, in this order: efficiency, so that the benchmarks measure the library at its best; benchmarks, whose results may need documenting; and documentation last, after every change it describes.

## The release

- [ ] **The version commit.** X.Y.Z in `project()` in `CMakeLists.txt`, in `CITATION.cff` with the date, in the vcpkg port, and in the Conan recipe and its CI job; `CHANGELOG.md`'s Unreleased becomes X.Y.Z with the date; and the placeholder in `.github/ISSUE_TEMPLATE/bug-report.yml`. Search for P.Q.R and for P.Q alone, which finds the requests for a version, such as `find_package(EmrysFilter P.Q ...)` and `FIND_PACKAGE_ARGS P.Q`, that a new major or minor version no longer satisfies. The `GIT_TAG` lines in the README, `docs/install.md`, and `examples/consumer/` fetch `dev` and stay as they are. It reaches `dev` by pull request.
- [ ] **The `ci` stage again**, on the version commit: `gh workflow run CI --ref next -f all=true`, which ends in `Release CI passed`, the check a ruleset on `main` requires. A failure here is fixed in a commit after the version commit, and the steps below take `dev`'s head in its place.
- [ ] **Tag `vX.Y.Z` locally** on the version commit, without pushing it.
- [ ] **Write the GitHub release as a draft**, from `CHANGELOG.md`'s section.
- [ ] **Push the tag alone**, and build `examples/consumer` unmodified, with its `FIND_PACKAGE_ARGS` and with `-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER`, as a user's build fetches it. The test `example.consumer` overrides the fetch with the checkout, so nothing else checks the fetch.
- [ ] **Fast-forward `main`** along `dev` to the tagged commit, and **publish the draft**, which Zenodo archives. This is the step that can't be undone.

## After the release

- [ ] **A commit after the tag** with what the tagged commit can't hold: the Conan recipe's `sha256` and the vcpkg port's `SHA512`, which are hashes of the tag's archive; and the DOI in the README and `CITATION.cff`, if Zenodo's DOI for X.Y.Z replaces the one there.
- [ ] **Dispatch `Pages`** from `dev`, which publishes the reference.
- [ ] **The organization's profile**, `profile/README.md` in `emrys-math/.github`, which github.com/emrys-math shows: check it against `CHANGELOG.md`'s section for X.Y.Z, and change what X.Y.Z makes out of date, such as a feature it lists or leaves out, or a claim about the library.
- [ ] Close the milestone.
