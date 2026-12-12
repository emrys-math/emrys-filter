# Using EmrysFilter

EmrysFilter is a header-only C++23 library of state estimators on Eigen 5: Kalman filters in their extended, unscented, iterated, square-root, and information forms, Gaussian mixture and interacting multiple model filters, particle and Rao-Blackwellized filters, hidden Markov model filters, and smoothers for each. These pages are for someone, or someone's coding agent, building an estimator with it. Each covers one task, and this one lists them, shows a whole filter, and says what is not built yet. The programs in [`examples/`](../examples/) are the worked cases, and each is built and run with the tests, so their code compiles against this version of the library.

## The pages

Read them in this order the first time; after that, each stands alone.

| Task | Page |
|---|---|
| Install the library, build against it, and install the skills for a coding agent | [install.md](install.md) |
| Choose a filter | [choosing.md](choosing.md) |
| Read a call: which pieces are policies, named arguments, marks, and combinators, and when a type is built with braces | [patterns.md](patterns.md) |
| Declare a state space, and compute on its values and differences | [spaces.md](spaces.md) |
| Use, write, and compose process models, and give a propagation its inputs | [process-models.md](process-models.md) |
| Write measurement models and make measurements | [measurement-models.md](measurement-models.md) |
| Run a filter: its state, its results, its failures, and its upkeep | [filters.md](filters.md) |
| Check an estimator in simulation | [checking.md](checking.md) |
| Decide whether an estimate describes a posterior that may be far from one Gaussian | [trust.md](trust.md) |
| Linearize a step about another estimate, as a shadow filter does | [linearizing-about.md](linearizing-about.md) |
| Update without estimating a block, the Schmidt-Kalman update | [considering.md](considering.md) |
| Write a recursion or a reduction policy of your own | [recursions.md](recursions.md) |
| Write a sigma-point set, an unscented rule, or axes of your own | [sigma-points.md](sigma-points.md) |

## A first filter

A Kalman filter on a plain vector needs no names: a model given without `reads()` and `writes()` reads and writes the whole state, and a linear one is given by its matrix. The textbook filter of a position and velocity in the plane is

```cpp
using State = Emrys::Linear<4>;  // x, y, and their rates
auto const motion =
    Emrys::fixedStep(Emrys::processModel(Emrys::affine(F), Emrys::additiveNoise(Q)), dt);
auto const fix = Emrys::measurementModel(Emrys::affine(H), Emrys::additiveNoise(R));
auto const prior = Emrys::GaussianParams<State>{mean, cov};
auto filter = Emrys::KalmanFilter{motion, prior};
filter.propagate();
auto const updated = filter.update(Emrys::observe(fix, z));
```

with `F` 4 by 4 and `H` 2 by 4, as [linear_kalman.cpp](../examples/linear_kalman.cpp) runs it. That program is [constant_velocity.cpp](../examples/constant_velocity.cpp) with its matrices written out: the same filter, which prints the same results, and only the syntax differs. The space is named once, by the prior, and the filter binds the step to it. A model given its matrix is updated exactly by every method, so its measurement needs none. A nonlinear whole-state model is a function of the whole state, `f(x, dt)` for a process model and `h(x)` for a measurement model, with its noise over the whole state: `processModel(f, continuousNoise(Qc))`, or `additiveNoise(Q)` under `fixedStep()`, and `measurementModel(h, additiveNoise(R))`. Such a model takes no inputs of the call and is neither placed nor composed. Once a state has parts that models read apart, name them, as [spaces.md](spaces.md) says.

## Known issues

- **MSVC 19.50.** MSVC 19.50, the first of Visual Studio 2026, at `/O2` on x64 without `/arch:AVX2`, computes one in four of the column norms of a `float` matrix with 8 or 12 columns and copies it over the other three, where the norms are kept in a column, copied, and read again ([#27](https://github.com/emrys-math/emrys-filter/issues/27)). The library's own code avoids that pattern, but a model function such as `(anchors.colwise() - p).colwise().norm()` can meet it. MSVC 19.52 computes the norms correctly, so use it or a later one.
- **Process noise is Gaussian.** Every filter's propagation, the particle filter's included, draws or propagates Gaussian process noise. A Gaussian mixture as a process model's noise is [#72](https://github.com/emrys-math/emrys-filter/issues/72).
- **Parts of a composition read no coordinate twice.** A part that reads `path<Landmarks>[k]` beside one that reads all of `path<Landmarks>`, or two selections of one block that share a repetition, stop at an assertion when the composition meets a state. A process model carries the other repetitions by a part that writes their list.

## Sources

The library implements only algorithms from the public literature. Each filter's documentation cites its source, and [reference/bibliography.md](reference/bibliography.md) collects them, so a request for a new method names the paper it would implement.

A filter that the library builds from published parts cites the parts. Where an identity of probability joins the parts, as conditioning puts a Kalman filter on each particle, and each part stays within its source's assumptions, the result has only its parts' errors and needs no source of its own. Where an approximate quantity from one part, such as a linearized update's evidence or a collapsed mixture's moments, reaches a part whose source takes that quantity as exact, the result is a new method. The library ships such a method only with a source, or as an exception that its documentation marks with the reason: `RbPointMassFilter` has two, an IMM per cell, whose approximate evidence weights the cells, and a cell's covariance about its center. Parts you compose yourself can make a new method by the same test, and the library does not detect it. The rule is [published-compositions](https://github.com/emrys-math/emrys-filter/blob/dev/docs/design/decisions.md#published-compositions).
