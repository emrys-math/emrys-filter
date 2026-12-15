---
name: Benchmark sweep
about: A release's rerun of every benchmark, and a check of each claim it backs. For the maintainer.
title: "Run the benchmarks again for X.Y.Z"
labels: []
---

Part of the release of X.Y.Z. Replace X.Y.Z with the version and P.Q.R with the previous one, put this issue in the version's milestone, and add it to the release's issue as a sub-issue. Unlike the other sweeps, it runs every benchmark, not only those of what changed since `vP.Q.R`, since a change anywhere can move a number. It runs after the efficiency sweep, whose fixes it measures.

`docs/design/benchmarks.md` lists the claims and the benchmark behind each, and says how the numbers are measured. `docs/benchmarks.md` publishes them, and its section "Running them yourself" gives the commands.

## Run

- [ ] Instructions per step, by Callgrind on Linux, for every pair under `benchmarks/`.
- [ ] Time per step on Linux and on Windows, with Clang and with MSVC.
- [ ] Cycles per step and footprint on the Cortex-M boards and under QEMU.
- [ ] The comparisons with the other libraries.
- [ ] Compile time, by `tools/compile_cost.py`.

## Check

- [ ] Each claim in `docs/design/benchmarks.md` still holds. A claim that no longer holds is a finding: fix the cost, or change the claim with the user.
- [ ] Each benchmark a new design added since `vP.Q.R` is in `docs/benchmarks.md` [benchmarks].

## Publish

- [ ] `docs/benchmarks.md` gives the new numbers, with the commit, compilers, machines, and date of each, and the README's performance paragraph agrees with it.

## Findings

## Deferred

What this sweep leaves for the next one, each with its reason.
