# Filters with no covariance

On a linear model with a fixed step, observed by the same measurement model once per step, a Kalman filter's covariance and gain converge to constants that depend on the models alone. `Emrys::steadyState<State>(motion, sensor)` computes them once, and a `FixedGainFilter` then runs the Kalman filter's two steps on the estimate alone, with that gain: no covariance is carried, propagated, or factorized from step to step. This page says how to compute the gain, how to give one of your own, and when the steady state's covariance describes the filter's error; [choosing.md](choosing.md) says when a problem calls for it. [fixed_gain.cpp](../examples/fixed_gain.cpp) is a complete program, which checks the filter's consistency in simulation.

## The steady-state gain

<!-- snippet: tests/pages/fixed_gain.cpp steady-state -->
```cpp
// The models the gain is computed for: a process model over a fixed
// step, and a linear sensor with additive noise.
auto const motion =
    Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, dt);
auto const steady = Emrys::steadyState<State>(motion, gps);
if (!steady) {
    // SteadyStateError: NotConverged, NotPositiveDefinite, or Unstable
    return;
}
auto filter = Emrys::FixedGainFilter{State{}, motion, mean};
for (auto const & fix : fixes) {
    filter.propagate();
    // The gain and the factorization of its innovation covariance, held
    // by reference rather than copied into each measurement.
    auto const updated = filter.update(
        Emrys::observe(
            std::cref(steady->gain()),
            std::cref(steady->innovationCholesky()),
            gps,
            fix));
    // updated.accepted, updated.residual, and updated.nis
}
// The estimate, a vector in the filter's space.
Emrys::ValueVector<State> const estimate = filter.state();
```

`steadyState()` takes the process model over its fixed step, `fixedStep(model, dt)` or a `FixedStepModel`, propagated by `methods::linearized()` and affine in everything it reads, and a sensor that is `affine(H)` with additive Gaussian noise, whose covariance must be positive definite. The process model's inputs follow the sensor, matched to its `reads()` by tag as `propagate()` matches them; an uncertain input adds its covariance through the model's Jacobian to the process noise. A `RandomWalk` or a `ConstantVelocity` block whose position is measured directly has its steady state in closed form, and any other model is solved by doubling. The result is refused when the covariance does not settle, a noise is not positive definite, or the filter with the gain found would let its error grow.

`observe(K, factoredS, model, z)` takes the gain and the `CholeskyFactorization` of its innovation covariance, each by copy or by `std::cref()`. The update then returns `accepted`, the residual, and its NIS, which `monitor.add(updated.nis, updated.residual.size())` gives a `NisMonitor`, and takes a `reductions::gate()` after the measurement, which refuses a measurement beyond its bound and leaves the estimate as it was. No update can fail, so none returns a `std::expected`.

## A gain of your own

<!-- snippet: tests/pages/fixed_gain.cpp gain-by-hand -->
```cpp
// The alpha-beta filter's gain, one matrix for each block it corrects.
auto const gain = Emrys::alphaBeta<Position, Velocity>(
    Emrys::AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2},
    dt);
auto filter = Emrys::FixedGainFilter{State{}, motion, mean};
for (auto const & fix : fixes) {
    filter.propagate();
    // With no innovation covariance the update returns the residual.
    Eigen::Vector2d const residual =
        filter.update(Emrys::observe(gain, gps, fix));
}
```

A gain is a matrix from the measurement's differences to the state's, `observe(K, model, z)`, or one matrix for each block it corrects, `Emrys::Rows{Emrys::on<Position>(a), Emrys::on<Velocity>(b)}`, which leaves the other blocks as they are. `alphaBeta()` and `alphaBetaGamma()` make the alpha-beta and alpha-beta-gamma filters' gains from their coefficients, and `alphaBetaCoefficients(TrackingIndex{index})` gives the coefficients of a tracking index. Without an innovation covariance the update returns the residual alone and takes no gate.

## When the covariance describes the error

Once the filter has run past its first steps, its estimates are the Kalman filter's, and its error covariance is `steady->updatedCovariance()` after an update and `steady->propagatedCovariance()` before one: a NEES test takes `Emrys::GaussianParams<State>{filter.state(), steady->updatedCovariance()}`. In its first steps, while the error of the starting estimate decays, and on a system that departs from the models, that covariance does not describe its error, and nothing in the filter says so. A gate on the NIS in those first steps refuses the measurements that would bring the estimate in, so [fixed_gain.cpp](../examples/fixed_gain.cpp) gates only once the filter has settled. Check the filter in simulation, as [checking.md](checking.md) says.

The steady state belongs to one schedule: a propagation over the model's step, then an update by the sensor it was computed for, every step. The filter does not hold you to it. `propagate()` with no update coasts through a missed measurement, and moves the error away from the steady state's until updates bring it back. An update may name any sensor with a gain of its own, but a gain computed for each of several sensors alone and applied as each reports is a composition that no published source analyzes: the library makes no claim on the error or the stability of such a filter, and the Kalman filter on that schedule would not have constant gains. Sensors observed together each step are one sensor, made by `Emrys::blockwise()`, with one steady state.
