# Running a filter

This page says what a filter holds, how its steps are called with measurements of any kind and what they return, how a failure is reported, and what the caller does to the state between steps.

## A filter and its state

A filter owns its process model and its state, and has two operations: `propagate(dt, inputs...)` and `update(measurement)`. A filter is named by the distribution of its state (`KalmanFilter<Gaussian<State>, Model>`), and its constructor deduces it from a model and a prior. `state()` returns the state's parameters, such as a `GaussianParams` with `mean()` and `covarianceLower()`, a mixture, a hybrid, or a particle set. A particle set's estimate is its `moments()`, a `std::expected` that fails only on invalid weights, holding `mean()` and `covarianceLower()`, of which only the lower triangle is read: take the whole matrix with `covarianceLower().selfadjointView<Eigen::Lower>()`. A mixture has two estimates: the `moments()` of its density, `state().toDensity()`, which can sit between its modes, and its most probable component, `state()[state().mostProbable()].component`.

## Measurements and reduction policies

`update()` takes any measurement (`MeasurementModel`): each measurement carries its own model, noise, and transform method, so one filter can take a position fix by an affine update and a range-bearing measurement by an unscented one. Different sensors are different measurement types; a stream that mixes them dispatches with `std::visit` over the user's own variant.

<!-- snippet: tests/pages/filters.cpp update-policies -->
```cpp
auto filter = Emrys::KalmanFilter{
    Emrys::ConstantVelocity<Position, Velocity>{0.1},
    initial};
filter.propagate(dt);
// Gaussian noise: one branch.
auto const updated = filter.update(fix);
// Mixture noise: a branch per component, collapsed into one Gaussian.
auto const robust = filter.update(robustFix);
// Mixture noise, the most probable branch kept.
auto const selected = filter.update(robustFix, Emrys::reductions::select());
// Rejected when its NIS is improbable.
auto const gated = filter.update(fix, Emrys::reductions::gate(0.997));
if (!gated) {
    // The innovation covariance was not positive definite.
    return 1;
}
if (!gated->accepted) {
    // The gate rejected the measurement, and the state is the prior.
    return 2;
}
```

An update gives one branch per measurement-noise component (see `MeasurementUpdate`). A filter whose state is poorer than that reduces them with a policy: `Collapse` moment-matches, `Select` keeps the most probable, and `Gate` drops branches that fail a chi-squared test before passing the rest to another policy. A policy returns the new state, or adds what it keeps to the filter's output; keeping nothing rejects the measurement and keeps the prior (see `ReductionPolicy`). [filter-structure.md](filter-structure.md) says what each filter does with a part of its state whose branches are all rejected.

Inside, a filter is a state and a recursion: a process model and a propagation method, with any scratch the steps need, acting on a state passed in. [recursions.md](recursions.md) says how one of your own runs inside a filter. Features that only watch the filter stay outside it: a `NisMonitor` is fed the result of each update, so a filter without one pays nothing ([checking.md](checking.md)).

## Parameters and densities

A distribution that can be invalid, such as a Gaussian whose covariance is not positive definite, has two types: its parameters (`GaussianParams`), which hold the values and change step by step, and its density (`Gaussian`), which `toDensity()` returns after factorizing once. Densities evaluate with `logDensity(x)` and `density(x)`, discrete ones with `probability()` and `logProbability()`. A density borrows from its parameters: hold it by value, and do not read it after the parameters change. [distributions.md](distributions.md) gives the reasons, the two cases no check catches, and what threads may share.

## Failure is a value

Operations that can fail on valid input return `std::expected`: a Gaussian filter's `update()` fails when the innovation covariance is not positive definite, a filter's of weighted parts when its weights define no distribution, with a `NumericError` of which `GaussianError` and `WeightError` are two names, and `toDensity()` fails on invalid parameters. Check each before using its value. Every filter's `update()` but a `FixedGainFilter`'s, which cannot fail ([fixed-gain.md](fixed-gain.md)), returns a result with `accepted` and `logLikelihood()`. An update can be rejected, leaving the state as it was: by its policy (a `Gate`), with a finite log-likelihood, or because the model gives the measurement no density, as when no particle or value explains it, with a log-likelihood of $-\infty$. Check `accepted` as well. To score a run, sum `logLikelihood()` over every update, rejected ones included.

## Upkeep

No filter resamples, prunes, or repairs its state by itself. After each step's updates the caller applies upkeep to `filter.state()`, such as `Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng))` for a particle filter, or gives the upkeep last to the filter's constructor and calls `filter.maintain()`. [upkeep.md](upkeep.md) says what to apply to a particle filter, a mixture filter, and a Kalman filter, which state takes which action, and what each returns.

## Sources

Every filter is an implementation of one published in the literature, cited in its own documentation; [Särkkä (2013)](reference/bibliography.md#Sarkka2013) covers the Kalman family and the particle filter in one notation, and [Bar-Shalom, Li, and Kirubarajan (2001)](reference/bibliography.md#BarShalom2001) the tracking practice around them.
