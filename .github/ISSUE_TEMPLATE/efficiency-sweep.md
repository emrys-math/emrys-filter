---
name: Efficiency sweep
about: A release's review for heap allocation, computation, and copies a step doesn't need. For the maintainer.
title: "Sweep X.Y.Z's changes for unnecessary allocation, computation, and copies"
labels: []
---

Part of the release of X.Y.Z. Replace X.Y.Z with the version and P.Q.R with the previous one, put this issue in the version's milestone, and add it to the release's issue as a sub-issue. It covers what changed since `vP.Q.R` (`git diff vP.Q.R..dev -- include/`) and what the previous release's efficiency sweep deferred.

The [allocation] decision says that nothing sized by a fixed or bounded space touches the heap, scratch included, and that storage sized by a run-time count is allocated once and reused. The tests in `tests/allocation*.cpp` check the paths someone thought to check, and the benchmarks time a few problems. Neither shows that a step does no more than it must.

## What to look for

- **Allocation.** A heap allocation in a step over a fixed or bounded space, after warm-up; a count-sized buffer allocated per call where it could be held and reused; an allocation that takes the default allocator where the state's was given.
- **Computation.** A quantity computed again within a step, or on every step, although its inputs didn't change, such as a factorization, an inverse, a Jacobian, a total weight, or a noise root; work done for a form or policy that doesn't read its result; a loop that could stop early.
- **Copies.** A matrix, distribution, or container passed or captured by value where a reference serves; a moved-from value copied instead; an `.eval()` or a named temporary that Eigen's expressions would avoid; a result built and then copied into a caller's buffer instead of written there.

Each finding is fixed, whether or not the time it saves is measurable, or recorded here as accepted with its reason. A fix for an allocation gets a test that the step no longer allocates; a fix for computation or a copy needs no measurement.

## How

- [ ] Read each changed step, one layer at a time in the layer order (Core, Spaces, Distributions, Models, Filters, Smoothers), since a finding in a lower layer often explains several in a higher one.
- [ ] Extend the `EIGEN_RUNTIME_NO_MALLOC` and `CountingResource` checks in `tests/allocation*.cpp` to each new form, policy, or space: fixed, bounded, and dynamic sizes, `float`, and models and measurements the user writes, such as lambdas, as well as the library's.
- [ ] Run clang-tidy's `performance-*` checks over the changed headers, beyond those `.clang-tidy` lists.

## Findings

## Deferred

What this sweep leaves for the next one, each with its reason.
