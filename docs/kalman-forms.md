# The Kalman filter's forms

A Kalman filter's state is a Gaussian, and a Gaussian can be held in five forms: its covariance, a root of its covariance, the factors $U$ and $D$ of its covariance, its precision, or a root of its precision. The filter is the same in each, with the same models, methods, and measurements, and its type follows the form of the prior it is given. This page says how to run each form and how to move a state between them; [choosing.md](choosing.md) says which form a problem needs, under "Can the arithmetic be trusted?".

| Filter | State | It holds | Made from a `GaussianParams` by |
|---|---|---|---|
| `KalmanFilter` | `GaussianParams` | The mean and the covariance $P$ | |
| `SqrtKalmanFilter` | `SqrtGaussianParams` | The mean and a lower triangular root $S$, with $P = S S^T$ | `toSqrt()` |
| `UdKalmanFilter` | `UdGaussianParams` | The mean and the factors of $P = U D U^T$, $U$ unit upper triangular and $D$ diagonal | `toUd()` |
| `InfoFilter` | `InfoGaussianParams` | A reference, the precision $\Lambda = P^{-1}$, and the information vector, about the reference | `toInfo()` |
| `SqrtInfoFilter` | `SqrtInfoGaussianParams` | A reference, an upper triangular root $R$, with $\Lambda = R^T R$, and the whitened offset | `toSqrtInfo()` |

Each conversion takes any of the five forms and returns a `std::expected`, since a form may not exist: a covariance that is not positive definite has no root, and a precision that is singular has no covariance. `toGaussian()` converts back.

## The square-root form

<!-- snippet: tests/pages/kalman_forms.cpp square-root -->
```cpp
// The prior's root, the factor S of its covariance S S^T. The
// conversion fails where the covariance is not positive definite.
auto const rootPrior = Emrys::toSqrt(prior);
if (!rootPrior) {
    return;
}
auto filter = Emrys::SqrtKalmanFilter{motion, *rootPrior};
for (auto const & fix : fixes) {
    // Each step of a form returns a std::expected.
    if (!filter.propagate(dt) || !filter.update(Emrys::observe(gps, fix))) {
        break;
    }
}
// The state is a mean and a lower triangular root; the covariance is
// made from the root when asked for.
Emrys::ValueVector<State> const mean = filter.state().mean();
Emrys::DifferenceMatrix<State> const root = filter.state().root();
auto const covariance = filter.state().covariance();
```

Every step of a filter over a form returns a `std::expected`, the propagation included, where the covariance form's `propagate()` returns nothing: a form can be unable to take a step, as an information form with no information cannot propagate through its moments. The update's result is the covariance form's ([filters.md](filters.md)).

## The U-D form

`UdKalmanFilter` runs as the square-root form above, from `*Emrys::toUd(prior)` in place of `*Emrys::toSqrt(prior)`: each step returns a `std::expected`, and the state's `unitUpper()` and `diagonal()` are $U$ and the diagonal of $D$, with `mean()` and `covariance()` as in every form. Its update folds a measurement in one scalar at a time, after making the measurement's noise diagonal by its own factors, and neither step subtracts covariances or takes a square root. [choosing.md](choosing.md) compares its rounding with the square-root form's.

## In the Rao-Blackwellized filters

The Gaussian that each particle of an `RbParticleFilter` or each cell of an `RbPointMassFilter` holds may be in the square-root or the U-D form too, for the reasons a Kalman filter's is. The state it is given decides, and the filter's type follows:

<!-- snippet: tests/pages/kalman_forms.cpp rao-blackwellized -->
```cpp
// Each particle holds a position and the root of its velocity's
// covariance, from the root of the whole state's prior.
auto const rootPrior = Emrys::toSqrt(prior);
if (!rootPrior) {
    return;
}
auto filter = Emrys::RbParticleFilter{
    motion,
    Emrys::drawParticleGaussian<Position>(*rootPrior, count, rng)};
for (auto const & fix : fixes) {
    // The propagation returns a std::expected, as a SqrtKalmanFilter's.
    if (!filter.propagate(dt, rng)
        || !filter.update(Emrys::observe(gps, fix))) {
        break;
    }
}
```

A grid takes the form from its cells' Gaussian, `GridGaussianParams{grid, *Emrys::toSqrt(conditional)}`, and particles that are given from theirs, `particleGaussian<Position>(space, particles, *Emrys::toUd(conditional))`. The measurements, the methods, and both covariance forms, `SharedCovariance` and `PerPointCovariance`, are those of the covariance form, and so are the results to within rounding. What differs is the return of `propagate()`, a `std::expected`, and that a model's `batched()` function is called for each particle or cell apart. A reduction policy of your own, a function of the update's branches, needs the covariance form. The information forms are refused at compile time.

## The information form

An information-form state may start from a prior, as here, or from no information, `InfoGaussianParams<State>{}`, and then takes `methods::linearized()` updates at its reference until the measurements determine it.

<!-- snippet: tests/pages/kalman_forms.cpp information -->
```cpp
// The prior's precision and information vector.
auto const infoPrior = Emrys::toInfo(prior);
if (!infoPrior) {
    return;
}
auto filter = Emrys::InfoFilter{motion, *infoPrior};
// Updates add to the precision, so several at one time cost little
// and their order does not matter.
if (!filter.update(Emrys::observe(gps, first))
    || !filter.update(Emrys::observe(gps, second))) {
    return;
}
Emrys::DifferenceMatrix<State> const precision =
    filter.state().infoMatrix();
// The mean and the covariance are solved for, and fail while the
// precision is singular.
auto const mean = filter.state().mean();
auto const covariance = filter.state().covariance();
```

A direction that nothing is known of is a zero of the precision, not a large variance. The information form's propagation goes through the covariance, so it fails until the measurements determine every direction of the state.

## Starting without a prior

The square-root information form holds a state of which nothing is known, a zero root, and under `methods::linearized()`, or with an affine model as here, it propagates from there:

<!-- snippet: tests/pages/kalman_forms.cpp no-prior -->
```cpp
// Nothing is known of the state: a zero root of the precision.
auto filter =
    Emrys::SqrtInfoFilter{motion, Emrys::SqrtInfoGaussianParams<State>{}};
for (auto const & fix : fixes) {
    if (!filter.propagate(dt) || !filter.update(Emrys::observe(gps, fix))) {
        break;
    }
    // The state has a mean once the fixes determine every direction of
    // it: here after the second, which gives the velocity.
    bool const determined = filter.state().mean().has_value();
}
// The covariance form of the state, for what the information forms
// lack: a smoother, a mixture's components, or sigma-point steps.
auto const gaussian = Emrys::toGaussian(filter.state());
if (!gaussian) {
    return;
}
auto next = Emrys::KalmanFilter{motion, *gaussian};
```

While some direction is undetermined, the state's `mean()` and `covariance()` fail with `GaussianError::Singular`, and so does a sigma-point step, which goes through the moments. The propagation fails on a step whose Jacobian is singular. [choosing.md](choosing.md) gives the literature of this start and what the common alternatives to it lose.

## What each form takes

- **Methods and models.** Every form takes every method and model. In the information forms a sigma-point step needs the moments, so it waits for a determined state.
- **Measurements.** The root, U-D, and information forms take measurement noise of one component. The information forms take only the default reduction policy, and the square-root and U-D forms also take a gate ([filters.md](filters.md)). [considering.md](considering.md) says which forms take `consider()`.
- **Smoothers.** Only the covariance form records its steps for a smoother ([smoothers.md](smoothers.md)).
- **Mixtures.** A `GaussianMixtureFilter` or an `ImmFilter` runs over square-root or U-D components as it does over covariance ones. The information forms cannot be components, which is a compile error that names `toGaussian()` and `toSqrt()`.
