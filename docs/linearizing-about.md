# Linearizing about another estimate

A step normally linearizes its model at its own state. `Emrys::linearizedAbout(reference)` makes it linearize about another estimate instead, then applies that linearization to its own state. This is what a shadow filter does: it runs beside a tracker and is linearized about the tracker's estimate, as in the linearized Kalman filter of Gelb (1974) about a nominal trajectory. The reference is a point (a vector, which is copied) or a distribution (such as another filter's state, which is referred to, not copied). A propagation and an update take it anywhere among their arguments; `transform()`, whose inputs are several, takes `linearizedAbout(reference, input)`, a mark on the one input it is for:

<!-- snippet: tests/pages/filters.cpp shadow-filter -->
```cpp
auto tracker = Emrys::KalmanFilter{motion, prior};
auto shadow = Emrys::KalmanFilter{motion, prior};

// A copy, for the reference to refer to.
Emrys::GaussianParams<State> const filtered = tracker.state();
// A named argument, before or after the inputs, if there are any.
shadow.propagate(dt, Emrys::linearizedAbout(filtered));
tracker.propagate(dt);

Emrys::GaussianParams<State> const propagated = tracker.state();
auto const fromShadow =
    shadow.update(measurement, Emrys::linearizedAbout(propagated));
auto const fromTracker = tracker.update(measurement);
if (!fromShadow || !fromTracker) {
    // An innovation covariance was not positive definite, and that
    // filter's state is unchanged.
    return;
}
```

A linear method (`linearized()`) takes the Jacobian at the reference's mean. A sigma-point method spreads its points over the reference's distribution, so a point is refused at compile time. The linearization is carried to the filter's own state, so on a quaternion or an angle the reference may be in another chart. Linearized about the filter's own state, a step is the same step without a reference. Linearized about the posterior of an update, it is the next iteration of `Emrys::methods::iterated()`, which therefore refuses a reference of its own. The free functions take it too: `Emrys::update(prior, measurement, about)`, `Emrys::propagate(method, prior, model, dt, about, inputs...)`, with `about` anywhere among the arguments after `dt`, and `Emrys::transform(method, f, arguments..., linearizedAbout(reference, withCross(x)), inputs...)`, where the mark names the input the reference is for. Every form of the Gaussian, square-root and information included, takes it on both steps.
