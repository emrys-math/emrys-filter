# Using a distribution

A distribution is stored as its parameters and evaluated through its density. This page says why there are two types, lists the distributions with the two types of each, and says what a density may be used for and when it stops being valid, what threads may share, and how to take a marginal, a conditional, or a draw. The types are those of the [Distributions](https://emrys-math.github.io/emrys-filter/group___distributions.html) module.

## Parameters and densities

A distribution whose values can fail to define it, such as a Gaussian whose covariance is not positive definite, has two types: its parameters, which hold the values and change step by step, and its density, which evaluates it. The split exists so that the expensive work is done once and the cheap work many times. Evaluating a Gaussian's density needs a Cholesky factorization of its covariance, whose cost is cubic in the dimension, while each evaluation after that is a triangular solve, whose cost is quadratic. A filter changes a covariance once in a step but may evaluate it many times in that step: a particle filter's update evaluates one measurement noise at the residual of every particle, and a Gaussian mixture evaluates each of its components at every value. So `GaussianParams` holds the mean and covariance and caches their factorization; `toDensity()` factorizes only if the covariance has changed since the last factorization, and returns a `Gaussian`, which borrows that factorization and copies nothing:

<!-- snippet: tests/pages/distributions.cpp params-and-density -->
```cpp
auto const cov = Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}};
auto noise =
    Emrys::GaussianParams<Emrys::Linear<2>>{Eigen::Vector2d::Zero(), cov};
// Factorizes, or fails with a GaussianError.
auto const density = noise.toDensity();
if (!density) {
    return;
}
for (Eigen::Index j = 0; j < residuals.cols(); ++j) {
    // A triangular solve each.
    logLikelihoods(j) = density->logDensity(residuals.col(j));
}
// The density must not be read again; the next toDensity() factorizes.
noise.setCovariance(widened);
```

The split also puts the check of the values in one place. Parameters that fail to define a distribution fail in `toDensity()`, once, as a `std::expected`, so `logDensity()` returns a plain scalar and a loop over particles or components has no error to check. A density writes nothing, so any number of threads may evaluate one at once, as "Sharing between threads" below says. In exchange, a density must not outlive its parameters, and reading it after they have changed is a programmer error that `EMRYS_FILTER_ASSERT` catches.

Two cases the check can't see, since the stamp it reads is gone. Hold a density by value: the `std::expected` that `toDensity()` returns is a temporary, and a reference into it dangles at the end of the statement. And a density of a component inside a container, a mixture's or a hybrid's, must not be read after the container grows, which may move the component it borrows; only AddressSanitizer catches either.

<!-- snippet: tests/pages/distributions.cpp held-by-value -->
```cpp
// A Gaussian, held by value.
auto const density = noise.toDensity().value();
// A reference into the temporary would dangle at the semicolon:
// auto const & dangling = noise.toDensity().value();
auto const first = mixture[0].component.toDensity().value();
// May move the components; first must not be read again.
mixture.add(0.0, moments);
```

The split also lets values be written one at a time where the check is of all of them together. A categorical distribution's weights must not all be zero, and no single write makes or breaks that: filling a histogram, setting a weight by name, or ruling a value out passes through states that would fail. `CategoricalParams` takes those writes unchecked, and its `toDensity()` checks the weights once and returns the `Categorical` that reads the probabilities.

A distribution whose values are always valid, such as `Uniform`, `Gamma`, `StudentT`, or `Product`, has nothing to cache, so it is one type: it checks its values when it is built, as `StudentT::create()` does, and is its own parameters and its own density. `Params<D>` and `Density<P>` (`Params.h`) map each type to the other, and a type of the first kind to itself. Filters, mixtures, and hybrids are named by the density and store its parameters: `KalmanFilter<Gaussian<State>, Model>` holds a `GaussianParams`, which each step changes in place, and its state's `toDensity()` gives the `Gaussian`. Generic code is written against the density, since every distribution has one, and the `HasLogDensity` concept (`Product.h`) says what a continuous density can do.

A statistic that reads the components is the density's: a mixture's or a hybrid's moments and collapse, and a Rao-Blackwellized state's collapse. It needs no factorization to compute, but only the factorization checks that each component is a distribution, so on the parameters it could describe none. One that reads only the weights, such as `MixtureParams::ess()`, is on the parameters too, a `std::expected` of the weights' error.

## The distributions

Each row is one distribution, with the type that holds its parameters and the type its `toDensity()` returns. The last four are their own parameters and density.

| Distribution | Parameters | Density | More |
|---|---|---|---|
| A Gaussian, as its mean and covariance | `GaussianParams` | `Gaussian` | This page |
| A Gaussian, as its mean and a root of its covariance | `SqrtGaussianParams` | `SqrtGaussian` | [kalman-forms.md](kalman-forms.md) |
| A Gaussian, as its mean and the factors $U$ and $D$ of its covariance | `UdGaussianParams` | `UdGaussian` | [kalman-forms.md](kalman-forms.md) |
| A Gaussian, as its precision and information vector | `InfoGaussianParams` | `InfoGaussian` | [kalman-forms.md](kalman-forms.md) |
| A Gaussian, as a root of its precision | `SqrtInfoGaussianParams` | `SqrtInfoGaussian` | [kalman-forms.md](kalman-forms.md) |
| A weighted sum of components of one type | `MixtureParams`, and of Gaussians `GaussianMixtureParams` | `Mixture`, `GaussianMixture` | [mixture-filters.md](mixture-filters.md) |
| A discrete mode, and a component for each mode | `HybridParams`, and of Gaussians `HybridGaussianParams` | `Hybrid`, `HybridGaussian` | [multiple-models.md](multiple-models.md) |
| Weighted samples | `ParticleSet` | `KernelDensity` | [particle-filters.md](particle-filters.md) |
| Weighted particles of one block, each with a Gaussian over the rest of the state | `ParticleGaussianParams` | `ParticleGaussian` | [particle-filters.md](particle-filters.md) |
| The cells of a grid over one block, each with a Gaussian over the rest of the state where there is a rest | `GridGaussianParams` | `GridGaussian` | [grid-filters.md](grid-filters.md) |
| A weight for each value of a discrete space | `CategoricalParams` | `Categorical` | [discrete-spaces.md](discrete-spaces.md) |
| The uniform distribution over a box | `Uniform` | `Uniform` | [mixture-filters.md](mixture-filters.md) |
| Independent Gamma distributions on the coordinates, for positive quantities | `Gamma` | `Gamma` | [patterns.md](patterns.md) |
| The multivariate Student-t distribution | `StudentT` | `StudentT` | [choosing.md](choosing.md) |
| A product of independent densities, each on its own coordinates | `Product` | `Product` | [mixture-filters.md](mixture-filters.md) |

## A zero-mean Gaussian

Each form of the Gaussian takes one argument for a zero mean: the matrix it holds, such as a covariance, dense or as `v.asDiagonal()` or `s * Matrix::Identity()`, or the spread on each axis, named as `Emrys::Variance{x}` or `Emrys::StandardDeviation{x}`, with `x` a scalar for every axis or a vector of one entry per axis. A bare number is refused, since it reads as a variance and as a standard deviation alike, and a bare vector, which reads as a mean too; a vector of variances is also the covariance `v.asDiagonal()`. The mean is the identity of the space, the identity rotation for an attitude, and a space that is no group has none, so its mean is given. `on()` and `onEach()` build the factor of a `Product` from what they are given, in the block's space: one argument that is no distribution is a zero-mean Gaussian, several are the arguments of `GaussianParams`, and a distribution is placed as it is. `additiveNoise()` takes the same arguments, the spread alone as a diagonal. Once the spread is named, a vector beside it is the mean: each form takes a mean followed by a `Variance` or a `StandardDeviation`, as `GaussianParams<State>{mean, StandardDeviation{0.1}}`, and the information forms take the mean as their reference point. `MixtureParams::add()` and `setComponent()` take the same arguments after the weight or the index and build the component in the mixture's space: `mixture.add(std::log(0.5), mean, Variance{v})`.

<!-- snippet: tests/pages/distributions.cpp zero-mean -->
```cpp
// A bias of 0.01 rad/s on each axis, with a zero mean.
auto const bias =
    Emrys::GaussianParams<GyroBias>{Emrys::StandardDeviation{0.01}};
auto const prior = Emrys::Product{
    space,
    // The arguments of GaussianParams: a mean, 2 m on each axis.
    Emrys::on<Position>(fix, Emrys::StandardDeviation{2.0}),
    // The identity attitude, 0.1 rad on each axis.
    Emrys::on<Attitude>(Emrys::StandardDeviation{0.1}),
    Emrys::on<GyroBias>(bias),
    // A covariance alone: every landmark at the origin.
    Emrys::onEach<Landmarks>(landmarkCovariance)};
```

## What a view's check catches

A density is a view of its parameters, and so is a marginal. A view's check of its parameters detects a change after the fact and prevents nothing: it blocks no mutator and makes nothing wait. It records the parameters' modification stamp when the view is made, and reading the view after the parameters have changed is a programmer error that `EMRYS_FILTER_ASSERT` catches. The stamp is a plain counter, so changing parameters on one thread while another reads a view of them is a data race that no check catches.

The views differ in what they tolerate. Parameters keep two counters: every mutator advances the first, and a change of size or structure (a resize, an insertion or removal, a resample, an assignment, a move from) advances the second too. A density reads the cached factorization or bandwidth, so it checks the first and fails after any change. A marginal of parameters reads their values by indices resolved when it was made, so it checks only the second: it sees new values, and fails after a change of size or structure. A marginal of a view holds a copy of the view and fails as the view would. An element of a mixture's or a hybrid's marginal reads its component through the range's indices, so it must not outlive the range. A copy of the parameters is new parameters, and changing it leaves the views of the original alone.

## Sharing between threads

Parameters are for changing step by step, not for sharing. Their `const` members fill the cache that evaluation needs, so `const` does not make them safe to read from several threads at once: `factorize()`, `toDensity()`, and the accessors that need a factorization, such as `GaussianParams::precision()`, write the cache the first time after a change, and the square-root and information forms' `toDensity()` writes it each time. What threads should share is what `toDensity()` returns: a density writes nothing, so any number of threads may evaluate one at once, while its parameters stay alive and unchanged and nothing calls their `const` members that write the cache. Code that needs only the mean and covariance shares a copy of the `Moments` instead, which owns its values and needs neither.

## Marginals and conditionals

Every continuous distribution has `marginal<Path>()` and `conditional<GivenPath>(values)` by tag path. A marginal reads its source wherever it can without computing, and `copy()` gives parameters: the Gaussian's is a `GaussianMarginal` view, and a mixture's, a hybrid's, or a particle set's a range over the elements' marginals. The states of the Rao-Blackwellized filters, `GridGaussianParams` and `ParticleGaussianParams`, give the same range over their cells or particles for blocks of the Gaussian part, and its `copy()` is a mixture. A marginal that must compute is a value: the square-root and information forms', a categorical's over an axis, and those of the distributions that are their own parameters. A conditional is always a value. One whose type has weights (a mixture's, a particle set's, a categorical's) leaves them unnormalized, so its total weight is the source's times the density of the given values; a single Gaussian returns that evidence from `conditionalWithEvidence()`. A `KernelDensity` only evaluates: condition the `ParticleSet`, whose conditional stores the exact conditional bandwidth.

## Random draws

A density draws, and parameters don't: `drawSamples()` and `drawSample()`, with their `WithLogDensity` forms, take the density and the caller's generator. The draws go through `std::normal_distribution` and its siblings, whose algorithms the standard leaves to the implementation, so a seed gives the same draws under one standard library and other draws under another. `drawSamples(density, n, rng)` returns a range that draws as it is read, each element one `drawSample()`, so a stream of single draws and the range give the same sequence from the same seed, and reading it allocates nothing on a bounded space. `collect()` gives the draws as a matrix, one per column, and `ParticleSet` and `ParticleFilter` take the range itself, reading the draws into the set's own storage. The range holds a density passed by name, and the generator, by reference, as a view of the standard library does, so both must outlive it; a density made in the same expression is moved in.
