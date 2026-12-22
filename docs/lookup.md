# Which call takes what

This page answers two questions about the calls that build a model, a measurement, a step, or a policy: what a call takes, and where a piece may be given. [patterns.md](patterns.md) says what a named argument, a mark, and a policy are, and how to tell them apart; this page only lists them. Each pair in the first table is checked against the code: a call that the table says takes a piece is compiled with it in the tests, and one it says refuses a piece fails to compile there with a message that says why. `python tools/lookup_tables.py` writes the other tables from the first and runs the checks.

## What each call takes

A row is a call, and its cells are what it takes directly among its arguments, in any order after its positional ones. A policy is listed by its namespace: `methods::` stands for `methods::linearized()`, `methods::unscented()`, and every other member. A call may take a piece only with another, or only once; the pages that the last section names give those conditions, and the compiler's message does when one is broken.

| Call | Named arguments | Marks | Policies | Refuses |
|---|---|---|---|---|
| `processModel()` | `reads()`, `writes()`, `affine()`, `continuousNoise()`, `additiveNoise()`, `batched()`, `writesJacobians()`, `writesHessians()`, `returnsIncrement()`, `returnsTimeDerivative()` | | | `outputSpace()`, `logLikelihood()`, `sample()` |
| `measurementModel()` | `reads()`, `writes()`, `outputSpace()`, `affine()`, `additiveNoise()`, `logLikelihood()`, `sample()`, `batched()`, `writesJacobians()`, `writesHessians()` | | | `continuousNoise()`, `returnsIncrement()`, `returnsTimeDerivative()` |
| `transform()` | `reads()`, `writes()`, `outputSpace()`, `affine()`, `additiveNoise()`, `batched()`, `writesJacobians()` | `withCross()`, `withSecondDifferences()`, `linearizedAbout()`, `sure()` | `methods::` | |
| `logLikelihood()` | `batched()` | | | |
| `reads()` | | `on()` | | |
| `affine()` | `offset()` | `on()`, `onEach()`, `shared()` | | |
| `offset()` | | `on()` | | |
| `additiveNoise()` | | `on()`, `onEach()`, `std::cref()` | | |
| `continuousNoise()` | | `on()` | | |
| `on()` | | `localFrame()`, `parentFrame()` | | |
| `byMode()` | | `when()`, `otherwise()` | | |
| `observe()` | `consider()`, `linearizedAbout()`, `measurementNoise()`, `uncertainPrediction()` | `sure()` | `methods::`, `updates::`, `roots::` | `processNoise()` |
| `propagate()` | `linearizedAbout()`, `processNoise()` | `sure()` | `methods::`, `execution::` | |
| `update()` | `linearizedAbout()` | | `reductions::`, `execution::` | |
| `fixedStep()` | | | `methods::` | |
| `withMethod()` | | | `methods::` | |
| `KalmanFilter{}` | | | `methods::`, `upkeep::` | |
| `ParticleFilter{}` | | | `upkeep::` | |
| `Product{}` | | `on()`, `onEach()` | | |
| `ColoredNoise{}` | | `weighted()` | | |
| `toDensity()` | | | `roots::` | |
| `methods::iterated()` | | | `methods::` | |
| `methods::spread()` | | | `methods::`, `roots::` | |
| `methods::variationalBayes()` | | | `methods::` | |
| `methods::mEstimator()` | | | `losses::`, `methods::` | |
| `measurementNoise()` | `forgetting()` | | | |
| `reductions::gate()` | | | `reductions::` | |
| `upkeep::resample()` | | | `resamplers::`, `execution::` | |
| `resampler()` | `writesWeights()`, `writesKernels()`, `batched()` | | `resamplers::` | `readsStates()` |
| `offspring()` | `readsStates()` | | | |
| `upkeep::whenEss()` | | | `upkeep::`, `execution::` | |
| `upkeep::whenSize()` | | | `upkeep::` | |
| `upkeep::sequence()` | | | `upkeep::` | |
| `upkeep::repairCovariance()` | | | `roots::` | |
| `roots::withFallbacks()` | | | `roots::` | |

`KalmanFilter{}` stands for the Kalman filters and the filters over mixtures, hybrids, and grids, which take a method after the prior and an upkeep last, and `ParticleFilter{}` for the filters that take an upkeep alone; "The arguments of the types built with braces alone" in [patterns.md](patterns.md) lists each constructor's arguments. `propagate()` and `update()` are the free functions and every filter's members, and a filter's `propagate()` takes no method, since the filter holds one. `execution::` is the library's namespace and the standard library's, `std::execution::par`.

## Where each named argument goes

<!-- lookup: named arguments -->

| Named argument | Given to | Refused by |
|---|---|---|
| `additiveNoise()` | `processModel()`, `measurementModel()`, `transform()` | |
| `affine()` | `processModel()`, `measurementModel()`, `transform()` | |
| `batched()` | `processModel()`, `measurementModel()`, `transform()`, `logLikelihood()`, `resampler()` | |
| `consider()` | `observe()` | |
| `continuousNoise()` | `processModel()` | `measurementModel()` |
| `forgetting()` | `measurementNoise()` | |
| `linearizedAbout()` | `observe()`, `propagate()`, `update()` | |
| `logLikelihood()` | `measurementModel()` | `processModel()` |
| `measurementNoise()` | `observe()` | |
| `offset()` | `affine()` | |
| `outputSpace()` | `measurementModel()`, `transform()` | `processModel()` |
| `processNoise()` | `propagate()` | `observe()` |
| `reads()` | `processModel()`, `measurementModel()`, `transform()` | |
| `readsStates()` | `offspring()` | `resampler()` |
| `returnsIncrement()` | `processModel()` | `measurementModel()` |
| `returnsTimeDerivative()` | `processModel()` | `measurementModel()` |
| `sample()` | `measurementModel()` | `processModel()` |
| `uncertainPrediction()` | `observe()` | |
| `writes()` | `processModel()`, `measurementModel()`, `transform()` | |
| `writesHessians()` | `processModel()`, `measurementModel()` | |
| `writesJacobians()` | `processModel()`, `measurementModel()`, `transform()` | |
| `writesKernels()` | `resampler()` | |
| `writesWeights()` | `resampler()` | |

<!-- end lookup -->

## Where each mark goes

`on()` and `onEach()` take the block as a template argument, `on<Position>(H)`, and `when()` the value of the mode, `when<Cruise>(model)`. `linearizedAbout()` is a mark when it wraps the input it is for, `linearizedAbout(reference, input)`, and a named argument when it is given the reference alone.

<!-- lookup: marks -->

| Mark | Given to |
|---|---|
| `linearizedAbout()` | `transform()` |
| `localFrame()` | `on()` |
| `on()` | `reads()`, `affine()`, `offset()`, `additiveNoise()`, `continuousNoise()`, `Product{}` |
| `onEach()` | `affine()`, `additiveNoise()`, `Product{}` |
| `otherwise()` | `byMode()` |
| `parentFrame()` | `on()` |
| `shared()` | `affine()` |
| `std::cref()` | `additiveNoise()` |
| `sure()` | `transform()`, `observe()`, `propagate()` |
| `weighted()` | `ColoredNoise{}` |
| `when()` | `byMode()` |
| `withCross()` | `transform()` |
| `withSecondDifferences()` | `transform()` |

<!-- end lookup -->

## Where each policy goes

<!-- lookup: policies -->

| Policies of | Given to |
|---|---|
| `execution::` | `propagate()`, `update()`, `upkeep::resample()`, `upkeep::whenEss()` |
| `losses::` | `methods::mEstimator()` |
| `methods::` | `transform()`, `observe()`, `propagate()`, `fixedStep()`, `withMethod()`, `KalmanFilter{}`, `methods::iterated()`, `methods::spread()`, `methods::variationalBayes()`, `methods::mEstimator()` |
| `reductions::` | `update()`, `reductions::gate()` |
| `resamplers::` | `upkeep::resample()`, `resampler()` |
| `roots::` | `observe()`, `toDensity()`, `methods::spread()`, `upkeep::repairCovariance()`, `roots::withFallbacks()` |
| `updates::` | `observe()` |
| `upkeep::` | `KalmanFilter{}`, `ParticleFilter{}`, `upkeep::whenEss()`, `upkeep::whenSize()`, `upkeep::sequence()` |

<!-- end lookup -->

## Where the conditions are

[process-models.md](process-models.md) and [measurement-models.md](measurement-models.md) say what each named argument of a model holds and which need another; [transforms.md](transforms.md) the same for `transform()`; [batched-functions.md](batched-functions.md) for `batched()` and `writesJacobians()`; [linearizing-about.md](linearizing-about.md) for `linearizedAbout()`; [considering.md](considering.md) for `consider()`; [filters.md](filters.md) for the reduction policies an `update()` takes; [upkeep.md](upkeep.md) for the upkeep; [execution.md](execution.md) for the execution policies; and [sigma-points.md](sigma-points.md) for the methods and the axes.
