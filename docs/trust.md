# When to trust an estimate

A mean and covariance describe a posterior only when it is close to one Gaussian. A Kalman filter assumes that and can't tell when it fails. A mixture or particle filter carries the true shape, so it can report alongside its moments whether they describe it. Read three things from the state at each step, none of which needs the truth:

- that the representation is healthy: the update was accepted, and for particles the effective sample size, `state().ess()`, a `std::expected` like the set's other weight functions, is large enough to represent the posterior;
- that the posterior is near-Gaussian. For a particle set, `mardia(filter.state())` returns the multivariate skewness and kurtosis of the particles, and [Particles](#particles) below says how to read them. A grid has no test of it yet. For a mixture, an IMM's hybrid state, or a mixture of them, `kullbackLeiblerCollapseBounds()` of its density brackets the divergence from it to its collapse: the `upper` end is small, such as below 0.1 nats, when the collapse describes it, and a `lower` end above that says it does not. The two ends are up to the entropy of the weights apart, so the upper end can vouch for a mixture of a few components but never for thousands of grid cells read as one. Between the two ends the bracket decides nothing, and a converged mixture often lands there: the upper end overstates the divergence of components that overlap, giving 0.35 nats for two equal unit-variance Gaussians at ±1 whose divergence from their collapse is 0.009, so a few overlapping components left after the mixture converges keep it above the threshold. Read that case as undecided, not as untrusted. For a Gaussian mixture, decide it by estimating the divergence itself, `Emrys::kullbackLeibler(Emrys::MonteCarlo{10'000}, *density, *collapsed, rng)` with `collapsed` from `density->collapsed().toDensity()`, and compare the estimate's `value` with the threshold; it evaluates both densities at each draw, so run it only when the bracket is undecided. The estimate does not take a mixture of IMMs. Merging the components does not decide it either: a merge of two lowers the upper end by exactly its cost, which bounds what the merge changed, so the upper end read before the merges is still the bound on the state the filter had. For particles, test whether the particles, whitened by their own moments, have third moments near 0 and a mean fourth power of their length near d(d + 2) in d dimensions, 8 in two. These are Mardia's multivariate skewness and kurtosis;
- that the measurements agree with the model: a windowed `NisMonitor`, such as `NisMonitor<Eigen::Dynamic>{20}`, whose verdict `v = nis.verdict(0.999)` passes `v && *v != Emrys::Consistency::Overconfident`. An underconfident window is no reason to withhold trust, since its estimates are no worse than they claim, but a missing verdict is: the window is empty, or holds a NaN.

A mixture of IMMs, `MixtureParams<HybridGaussian<State, Mode>>`, has the same two estimates as a mixture: the `moments()` of `state().toDensity()`, over every component and mode, and the most probable component, `state()[state().mostProbable()].component`, whose density's `collapsed()` is its one Gaussian over the modes. The weights of a mixture's components and of a hybrid's modes are logs, not normalized: `Emrys::logSumExp()` of an Eigen array of them, or `logTotalWeight()` of the mixture or of `modes()`, is the log of their total. The bracket takes the mixture of IMMs directly, over the continuous state, with each mode's Gaussian weighted by its component's weight and its mode's:

<!-- snippet: tests/pages/checking.cpp collapse-bounds -->
```cpp
auto const density = filter.state().toDensity();
if (density) {
    auto const bounds = Emrys::kullbackLeiblerCollapseBounds(*density);
    bool const nearGaussian = bounds.upper < 0.1;
    bool const farFromGaussian = bounds.lower > 0.1;
}
```

## Particles

`mardia(particles)` gives the statistics of [Mardia (1970)](reference/bibliography.md#Mardia1970), as a `std::expected` that fails when the weights define no distribution or the covariance is singular. In $d$ dimensions a Gaussian has a skewness of 0 and a kurtosis of $d(d + 2)$. Particles bent along a curve, such as the arc that one range measurement leaves, have a large skewness, and so do particles with a tail to one side. Long tails raise the kurtosis, and two equal peaks far apart lower it.

<!-- snippet: tests/pages/checking.cpp mardia -->
```cpp
auto const shape = Emrys::mardia(filter.state());
double const d = double(filter.state().differenceDimension());
bool const nearGaussian =
    shape && shape->skewness < 0.1 * d * d
    && std::abs(shape->kurtosis / (d * (d + 2)) - 1) < 0.2;
```

The thresholds are examples, for the simulation described below to set. Two things limit what they can tell:

- With few particles, chance alone looks like skewness. The skewness of $N$ independent, equally weighted draws of a Gaussian averages about $d(d + 1)(d + 2)/N$, and their kurtosis varies by about $\sqrt{8 d (d + 2)/N}$. Weighted or resampled particles aren't such draws, but `ess()` in place of $N$ gives a rough size. Keep the thresholds well above both.
- Values near a Gaussian's don't prove that the particles are near one, because other distributions share them.

## Testing the decision

Test such an estimator over the estimates it trusts: the NEES of the final estimate of each run that trusts it, and of the first estimate each run trusts, which tests that trust doesn't come too early. Count the runs that end untrusted as well, since an estimator that never trusts itself passes trivially. Expect some: an estimator that withholds trust under faults also withholds it from some runs in which the world matches the model, as many as half of them in a test of a mixture of IMMs. Loosening the thresholds trusts more of those runs and more of the faulted ones too, so set them by the count of trusted-but-far runs the application can bear. Then run the simulation with the world and the model apart, such as measurement noise three times the filter's, and check that trust is withheld. Run it too with the faults the real system will have, such as an outlier while the posterior is still spread and a gap in the measurements. Count the runs that end far from the truth but trusted. Whether a filter's failures are flagged or silent depends on its upkeep and thresholds as much as on its representation, so measure it rather than assume it. Some errors can't be seen this way: a constant bias that the measurements can't tell from a shift in the state, such as an uncalibrated delay on one receiver of a time-difference-of-arrival pair, moves the estimate with the measurements still consistent. A bias like that belongs in the state, with its calibration uncertainty as its prior. A bias or parameter in the state that drifts at more than one rate, such as an oscillator's frequency offset that holds steady and then ramps as its temperature changes, defeats a single random walk: a walk slow enough for the steady periods lags the ramps, and the lag goes into the rest of the state, where the estimate can end far off and still trusted, while a walk fast enough for the ramps costs precision throughout. Give each rate a mode of an `ImmFilter`, or of a mixture of IMMs if the prior is wide as well.

Mixture noise for outliers takes two numbers the library leaves to you and recommends no value for: the outlier component's probability and its covariance. What it can't change is how an update tells the branches apart. Each branch's posterior weight is its probability times the likelihood of the innovation under that branch's innovation covariance, which is the covariance of the predicted measurement plus the branch's noise covariance. While the state is uncertain, the predicted measurement's covariance can exceed both noise covariances, and then the branches give an innovation nearly the same likelihood: an outlier keeps the inlier branch's weight and moves the estimate. However wide the outlier component, an update can't tell an outlier from an inlier until the predicted measurement's spread is well below the outlier component's. The faulted simulation above, with an outlier while the posterior is still spread, measures what that costs, and is the test of the probability and covariance you choose.
