# Adapting the noise

A measurement's noise is often known only roughly: a receiver's accuracy changes with the sky it sees, and a sensor gives an occasional reading far off. The library takes this in three ways, each one the literature gives. The noise's distribution is the model's, and the method names the approximation, so the same measurement serves every filter. All of them are the covariance form's, in `KalmanFilter`: the other forms, the mixture and multiple model filters, and the Rao-Blackwellized filters refuse them at compile time.

## A noise whose covariance is unknown

Give the update the noise's distribution, by `measurementNoise()`, and update by `methods::variationalBayes()`. An `InverseWishart` leaves the whole covariance unknown (Särkkä and Hartikainen 2013), and an `InverseGamma` each variance alone (Särkkä and Nummenmaa 2009). Each is given by its mean and its degrees of freedom, roughly how many measurements' worth of confidence it holds. The update writes the noise's posterior back into the variable it was given, which the next update takes in turn; `forgetting(rho)` fades the old evidence by `rho` each update, so that the noise can drift.

<!-- snippet: tests/pages/filters.cpp adapt-noise -->
```cpp
// The fix's noise is unknown: its model gives none.
auto const gps = Emrys::measurementModel(
    readPosition,
    Emrys::reads(Emrys::path<Position>),
    Emrys::outputSpace(Position{}));
// About 1 m^2 per axis, worth 10 fixes, unknown off the diagonal too.
auto noise = Emrys::InverseWishart<Position>::fromMeanAndDegreesOfFreedom(
                 Eigen::Matrix2d::Identity(),
                 10.0)
                 .value();
filter.propagate(1.0);
// The update writes the noise's posterior into noise.
auto const updated = filter.update(
    Emrys::observe(
        Emrys::methods::variationalBayes(),
        gps,
        z,
        Emrys::measurementNoise(noise, Emrys::forgetting(0.98))));
```

`variationalBayes()` repeats the update of the method inside it, `Emrys::methods::linearized()` by default or a sigma-point method, five times by default. With an `InverseWishart` noise, `Emrys::uncertainPrediction(tau)` also takes the predicted covariance as uncertain, by `tau` degrees of freedom, which is Huang et al. (2018), for a linear model written by `Emrys::affine()`. It estimates no process noise, and needs the model's to be near the truth: where that is somewhat too small, the estimates of the state and of the measurement noise improve, but the filter's covariance stays too small, and where it is right, leave `uncertainPrediction()` out, since it then takes the measurement noise as smaller than it is. A covariance given to `measurementNoise()` instead of a distribution replaces the model's noise for that update, under any method.

## Outliers

A sensor whose readings are now and then far off has heavier tails than a Gaussian's. Give its noise as a `StudentT`: a Gaussian filter then updates by variational Bayes (Piché, Särkkä, and Hartikainen 2012), and a particle or grid filter weighs the Student-t density itself.

<!-- snippet: tests/pages/filters.cpp student-t -->
```cpp
// An occasional fix is far off: a Student-t of 4 degrees of freedom.
auto const noise = Emrys::StudentT<Position>::create(
                       Eigen::Vector2d::Zero(),
                       Eigen::Matrix2d::Identity(),
                       4.0)
                       .value();
auto const gps = Emrys::measurementModel(
    readPosition,
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(noise));
// Variational Bayes by default; a particle filter weighs its density.
auto const far = Emrys::ValueVector<Position>{25.0, 0.4};
auto const updated =
    filter.update(Emrys::observe(Emrys::methods::linearized(), gps, far));
```

A Gaussian noise can be kept and the update made robust instead: `methods::mEstimator()` reweights each whitened component of the residual by a loss, as iteratively reweighted least squares (Watson et al. 2019). Huber's loss (Huber 1964) is the one given, by default at 95% of the efficiency of least squares at Gaussian noise, a threshold of 1.345.

<!-- snippet: tests/pages/filters.cpp m-estimator -->
```cpp
// Huber's loss, 95% as efficient as least squares at Gaussian noise.
auto const robust = Emrys::methods::mEstimator(Emrys::losses::huber());
auto const updated = filter.update(Emrys::observe(robust, gps, z));
// Or set by its threshold, as a paper gives it, or its efficiency.
constexpr auto paper = Emrys::losses::Huber::fromThreshold(1.5);
auto const tighter = Emrys::losses::Huber::fromEfficiency(0.9);
```

## Both noises, by Sage-Husa

`SageHusa` keeps running estimates of the process noise and the measurement noise beside a filter, with the guards of Li, Zhan, and Feng (2025) that keep them positive definite. Each propagation takes its estimate of the process noise by `processNoise()`, which replaces the model's for that step, and each update goes through it, which gives the filter its estimate of the measurement noise and refines both. Its forgetting factor, between 0.95 and 0.99, sets how fast they follow a change.

<!-- snippet: tests/pages/filters.cpp sage-husa -->
```cpp
auto adaptive = Emrys::SageHusa<State, Position>{q0, r0, 0.97};
// Each step takes the estimates, and each update refines them.
filter.propagate(1.0, Emrys::processNoise(adaptive.processNoise()));
auto const updated =
    adaptive.update(filter, Emrys::methods::linearized(), gps, z);
```

The guards cost accuracy. The estimate of the process noise holds the propagated covariance as well, so it is too large and can keep growing over a long run, and the filter is underconfident: its covariance overstates its errors. Use `SageHusa` where the process noise could be far too small, which it corrects, and not where the process noise is roughly known; there, adapt the measurement noise alone, as above.

Sage-Husa has no prior and no posterior to check, and can follow a wrong model as readily as a changed sensor, so check the filter's consistency ([checking.md](checking.md)) as with any other.
