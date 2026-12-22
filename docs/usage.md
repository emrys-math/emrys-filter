# Using EmrysFilter

EmrysFilter is a header-only C++23 library of state estimators on Eigen 5: Kalman filters in their extended, unscented, iterated, square-root, and information forms, Gaussian mixture and interacting multiple model filters, particle and Rao-Blackwellized filters, hidden Markov model filters, and smoothers for each. These pages are for someone, or someone's coding agent, building an estimator with it. Each covers one task, and this one is their map: it lists them by chapter and says what is not built yet. The programs in [`examples/`](../examples/) are the worked cases, and each is built and run with the tests, so their code compiles against this version of the library.

## The pages

Read the first chapter in order the first time; after that, each page stands alone. A chapter that follows a layer of the headers names that layer's module in the reference, which lists every type and function of the layer.

### Getting started

Install the library, run one filter, and learn the two things every later page assumes: which filter fits a problem, and how a call is put together.

| Task | Page |
|---|---|
| Install the library, build against it, and install the skills for a coding agent | [install.md](install.md) |
| Write a first filter, a Kalman filter on a plain vector | [first-filter.md](first-filter.md) |
| Choose a filter | [choosing.md](choosing.md) |
| Read a call: which pieces are policies, named arguments, marks, and combinators, and when a type is built with braces | [patterns.md](patterns.md) |
| Look up how a call is spelled, in code that is compiled, by layer | [quick-reference.md](quick-reference.md) |
| Look up what a call takes, and which calls a named argument, a mark, or a policy may be given to | [lookup.md](lookup.md) |

### Spaces

A space names the parts of a state or a measurement and says how two of its values subtract. Every distribution, model, and filter is declared over one. The module is [Spaces](https://emrys-math.github.io/emrys-filter/group___spaces.html).

| Task | Page |
|---|---|
| Declare a state space, and compute on its values and differences | [spaces.md](spaces.md) |
| Estimate an attitude or a pose as a Lie group, with the invariant EKF, and write a space of your own whose steps are not additions | [manifolds.md](manifolds.md) |
| Size a space at run time, bound its storage, and read a block of a vector or matrix by path | [space-sizes.md](space-sizes.md) |
| Declare a discrete space, of modes or of the values of a hidden Markov model | [discrete-spaces.md](discrete-spaces.md) |

### Distributions

A distribution is declared over a space, stored as its parameters, and evaluated through its density. The module is [Distributions](https://emrys-math.github.io/emrys-filter/group___distributions.html).

| Task | Page |
|---|---|
| See which distributions there are, and hold, evaluate, share between threads, marginalize, condition, and draw from one | [distributions.md](distributions.md) |
| Measure how far apart two distributions are | [divergences.md](divergences.md) |

### Models

A process model says how the state moves over a time step, and a measurement model what a sensor reads of it, each with its noise. The module is [Models](https://emrys-math.github.io/emrys-filter/group___models.html).

| Task | Page |
|---|---|
| Use, write, and compose process models, and give a propagation its inputs | [process-models.md](process-models.md) |
| Write measurement models and make measurements | [measurement-models.md](measurement-models.md) |
| Push a distribution through a function of your own, by a method you choose | [transforms.md](transforms.md) |
| Write a model function that takes every sigma point or particle in one call | [batched-functions.md](batched-functions.md) |

### Filters

A filter owns a process model and a state, propagates the state through time, and updates it with measurements. The module is [Filters](https://emrys-math.github.io/emrys-filter/group___filters.html).

| Task | Page |
|---|---|
| Run a filter: its state, its measurements, its results, and its failures | [filters.md](filters.md) |
| Run a Kalman filter in its square-root or information form, start one without a prior, and convert a state between the forms | [kalman-forms.md](kalman-forms.md) |
| Carry a posterior that is not one Gaussian as a mixture of them, from a box of components to one, and take outliers by mixture noise | [mixture-filters.md](mixture-filters.md) |
| Track a system that switches between models, by an interacting multiple model filter, and tell which of several models holds | [multiple-models.md](multiple-models.md) |
| Carry a posterior as particles, resample them, guide them by a measurement, and sample only the blocks that need it | [particle-filters.md](particle-filters.md) |
| Carry a posterior over the cells of a grid, or over the values of a hidden Markov model | [grid-filters.md](grid-filters.md) |
| See what the filters share, and what each does with a part of its state that a measurement rules out | [filter-structure.md](filter-structure.md) |
| Resample, roughen, prune, or repair a filter's state between steps | [upkeep.md](upkeep.md) |
| Linearize a step about another estimate, as a shadow filter does | [linearizing-about.md](linearizing-about.md) |
| Update without estimating a block, the Schmidt-Kalman update | [considering.md](considering.md) |
| Hold a filter's state to linear equalities or bounds that its model doesn't keep | [constraints.md](constraints.md) |
| Adapt a measurement's noise when it is unknown, take outliers by Student-t noise or an M-estimator, or estimate both noises by Sage-Husa | [adaptive-noise.md](adaptive-noise.md) |

### Smoothers

A smoother estimates a past state from the measurements after it as well, over a record of the filter's steps that the caller keeps. The module is [Smoothers](https://emrys-math.github.io/emrys-filter/group___smoothers.html).

| Task | Page |
|---|---|
| Smooth a run, a window behind the newest step, or one past state, for each filter that has a smoother | [smoothers.md](smoothers.md) |

### Checking an estimator

Whether a filter's covariance describes its errors is a property of the filter together with its models, and it is measured in simulation.

| Task | Page |
|---|---|
| Check an estimator in simulation, and bound the error any filter could reach | [checking.md](checking.md) |
| Decide whether an estimate describes a posterior that may be far from one Gaussian | [trust.md](trust.md) |

### Threads and memory

Every loop over a run-time count of elements takes an execution policy, and every type with such a count takes an allocator. The modules are [Execution policies](https://emrys-math.github.io/emrys-filter/group___execution.html) and [Allocation](https://emrys-math.github.io/emrys-filter/group___allocation.html).

| Task | Page |
|---|---|
| Run a filter's loops on threads, by a standard execution policy or one of your own | [execution.md](execution.md) |
| Give a filter its memory, and keep its steps from allocating | [allocation.md](allocation.md) |

### Extending the library

Where no recursion, reduction policy, or sigma-point rule of the library fits, write one: each is a type that meets a concept.

| Task | Page |
|---|---|
| Write a recursion or a reduction policy of your own | [recursions.md](recursions.md) |
| Write a sigma-point set, an unscented rule, or axes of your own | [sigma-points.md](sigma-points.md) |

## Known issues

- **MSVC 19.50.** MSVC 19.50, the first of Visual Studio 2026, at `/O2` on x64 without `/arch:AVX2`, computes one in four of the column norms of a `float` matrix with 8 or 12 columns and copies it over the other three, where the norms are kept in a column, copied, and read again ([#27](https://github.com/emrys-math/emrys-filter/issues/27)). The library's own code avoids that pattern, but a model function such as `(anchors.colwise() - p).colwise().norm()` can meet it. MSVC 19.52 computes the norms correctly, so use it or a later one: every header stops an older MSVC with a message that names 19.52.
- **Process noise is Gaussian.** Every filter's propagation, the particle filter's included, draws or propagates Gaussian process noise. Process noise drawn from a Gaussian mixture at each step is a switching model: an `ImmFilter` or `MixtureFilter` with a `byMode()` of process models, one per component, under a chain each of whose rows is the components' weights.
- **Parts of a blockwise model read no coordinate twice.** A part that reads `path<Landmarks>[k]` beside one that reads all of `path<Landmarks>`, or two selections of one block that share a repetition, stop at an assertion when the blockwise model meets a state. A process model carries the other repetitions by a part that writes their list.
- **Filters and smoothers run in `float` and `double` only.** Running one over `Eigen::AutoDiffScalar`, to differentiate a whole run in the model's parameters, is not supported. Some combinations may compile, but no test checks their derivatives ([#40](https://github.com/emrys-math/emrys-filter/issues/40)). `methods::linearized()` still differentiates a model's function automatically, inside a filter that runs in `float` or `double`, and the `Gaussian`, `StudentT`, and `Gamma` densities take an `AutoDiffScalar`.

## Sources

The library implements only algorithms from the public literature. Each filter's documentation cites its source, and [reference/bibliography.md](reference/bibliography.md) collects them, so a request for a new method names the paper it would implement.

A filter that the library builds from published parts cites the parts. Where an identity of probability joins the parts, as conditioning puts a Kalman filter on each particle, and each part stays within its source's assumptions, the result has only its parts' errors and needs no source of its own. Where an approximate quantity from one part, such as a linearized update's evidence or a collapsed mixture's moments, reaches a part whose source takes that quantity as exact, the result is a new method. The library ships such a method only with a source, or as an exception that its documentation marks with the reason: `RbPointMassFilter` has one, an IMM per cell, whose approximate evidence weights the cells. Parts you compose yourself can make a new method by the same test, and the library does not detect it. The rule is [published-compositions](https://github.com/emrys-math/emrys-filter/blob/dev/docs/design/decisions.md#published-compositions).
