# Checking an estimator

An estimator is checked in simulation, where the truth is known. `Emrys::simulate` draws the next true state from the process model, and a measurement of it from a sensor, from the same models the filter assumes:

<!-- snippet: tests/pages/checking.cpp simulate -->
```cpp
truth = Emrys::simulate<State>(truth, motion, dt, rng);
auto const z = Emrys::simulate<State>(truth, gps, rng);
```

Three statistics then test the filter's covariances against its errors:

- **NEES**, the normalized estimation error squared, against the truth. Feed `NeesMonitor` the final estimate of each of many independent runs: `monitor.add(truth, filter.state())`. A run's errors are correlated from one step to the next, so the estimates of one run over time are not independent, and the chi-squared test over them rejects a consistent filter far more often than its probability says. This is the test that finds a mistuned process noise. `NeesMonitor<Emrys::Cumulative>{}` keeps only the sum over every estimate it is given, which suits any number of runs; `NeesMonitor{n}` keeps the last `n`. To find which block is inconsistent, feed a second monitor one block, `monitor.add<Position>(truth, filter.state())`, which reads the block of the estimate and the same block of the truth by the path.
- **NIS**, the normalized innovation squared, which needs no truth and so also runs on a real system. The innovations of a consistent filter are independent, so `NisMonitor` can take every update of a run: `monitor.add(*updated)`. A particle filter's update has no innovation covariance to give it. Before the update, evaluate the measurement function at each particle, take the weighted mean and covariance of those values, add the noise covariance, and give the innovation's squared Mahalanobis length to `monitor.add(nis, dimension)`. The average of these values is still near the measurement's dimension for a consistent filter, but the chi-squared bounds of the verdict hold only where the predicted measurement is near Gaussian. While the particles lie on a ring or in separate places, a verdict may reflect that shape and not a fault in the filter, or miss a fault.
- **Whiteness** of the innovations, which also needs no truth. A consistent filter's innovations are uncorrelated from one update to the next; one whose process noise is set too small corrects only part of each error and leaves the rest to the next update, so its innovations are correlated, which the NIS can miss. Feed `WhitenessMonitor<Fix, 5>{}` every update of one measurement of a run, `monitor.add(*updated)`, and read `monitor.verdict(0.99)`, an `Emrys::Whiteness`: `White`, or `Correlated` when the autocorrelations at lags 1 to 5 together exceed what a consistent filter shows with probability 0.01. `autocorrelation(l)` and `autocorrelationBound(l, 0.99)` give each lag's own value and bound. The verdict fails with `Empty` until the run is longer than the lags, and is reliable only for a run many times longer.

`verdict(0.999)` tests the sum against two-sided chi-squared bounds and returns an `Emrys::Consistency`: `Consistent` within them, `Overconfident` above them, and `Underconfident` below them, each tail with probability 0.0005 for a consistent filter. The two failures differ. An overconfident filter's covariance is smaller than its errors, so it reports its estimates as better than they are: an error, which can leave an estimate far off and trusted. An underconfident filter's covariance is larger than its errors, so its estimates are no worse than it reports: not an error, only a loss of precision, such as from noise set larger than the system's. To test one side at level $\alpha$, pass $1 - 2\alpha$ and read that side. `average()` is the sum over its degrees of freedom, near 1 for a consistent filter. `confidence()` is the chi-squared CDF at the sum, where the sum lies in the distribution a consistent filter gives it: uniform on $[0, 1]$ over runs, above $(1 + p) / 2$ where `verdict(p)` is `Overconfident`, and below $(1 - p) / 2$ where it is `Underconfident`, a number to log or plot where the verdict gives one of three. Each returns a `std::expected`, which fails with `Empty` when the monitor holds nothing, as a monitor fed only trusted runs does when none is trusted, and with `NonFinite` when it holds the NaN that `NeesMonitor` adds for an estimate whose covariance doesn't factorize. Compare the verdict, `monitor.verdict(0.999) == Emrys::Consistency::Consistent`, which is false when there is none; `!monitor.verdict(0.999)` tests only whether there is one. The test is exact for a Kalman filter on a linear model. For an extended or unscented filter it is close, and for the estimate of a mixture, an IMM, or particles only approximate. [constant_velocity.cpp](../examples/constant_velocity.cpp) sets the pattern. Random draws differ between standard libraries, so a seed that passes with one may not with another.

The verdict of a NEES also assumes a Gaussian estimate. For a mixture or an IMM, the NEES of its `collapsed()` mean and covariance still averages near the state's dimension when the filter is consistent, but its sum is not chi-squared, so `verdict()` can reject a consistent filter or pass an inconsistent one ([Ahmed et al. 2024](reference/bibliography.md#Ahmed2024)). Read the average, and trust the verdict only where the estimates tested are near one Gaussian, which [trust.md](trust.md) says how to tell.

A mixture's update has no NIS of its own: `MixtureFilterUpdate::components[i]` is prior component $i$'s update, with its branches' `nis()` and its `logLikelihood()`, and no published test over them ships. In a mixture of IMMs, component $i$'s update is an IMM's, one per mode: `components[i].modes[m].branches.front().nis()` is its NIS given mode $m$, read when `components[i].modes[m].accepted`. A statistic you keep per component, such as its running NIS, must follow the components through the merges and prunes between steps, and the state's lineage carries it. `startLineage()` marks the components as the parents; each row of the lineage then says what share of a component came from each parent, and `lineage().carry(parents, children)` gives each component the share-weighted mean of its parents' values, so a surviving component keeps its sum and a merge blends two. A filter that records for a smoother marks the parents itself, in `propagateJoint()`, so leave the call out there and carry once per cycle:

<!-- snippet: tests/pages/checking.cpp lineage -->
```cpp
// one sum per component
Eigen::VectorXd running = Eigen::VectorXd::Zero(filter.state().size());
for (auto const & z : fixes) {
    filter.propagate(dt);
    // the components about to be updated are the parents
    filter.state().startLineage();
    auto const updated = filter.update(Emrys::observe(gps, z));
    if (!updated) {
        break;  // an innovation covariance was not positive definite
    }
    for (Eigen::Index i = 0; i < running.size(); ++i) {
        auto const & component = updated->components[std::size_t(i)];
        if (component.accepted) {
            running(i) += component.branches.front().nis();
        }
    }
    // prune or merge the components through filter.state(): here, the
    // first two are merged once
    if (filter.state().size() > 2) {
        filter.state().merge(0, 1);
    }
    auto carried = Eigen::VectorXd(filter.state().size());
    // a dropped component's sum goes; a merge blends two
    filter.state().lineage().carry(running, carried);
    running = carried;
}
```

## The least error any filter could reach

`PosteriorCramerRaoBound` gives, along the truths that `simulate()` draws, the least mean squared error that any filter could reach (`CramerRao.h`). It runs no filter: each step reads the models' Jacobians at the true states, given as a column per Monte Carlo run, and takes its expectations as the means over the columns. Here `motion` is a process model and `range` a measurement model with additive Gaussian noise. `propagate()` takes the truths at the start of its step, so it is called before they are advanced. A block with no process noise, such as a constant bias or a position that only integrates a velocity, is taken where it moves affinely and the model says so: write it as a part of its own in `blockwise()` that names in `affine()` the blocks it reads. A block with no noise that the state reaches nonlinearly, such as a unicycle's position, is refused with `GaussianError::NotPositiveDefinite`, since its bound would be too low to compare a filter with; give it the noise it has:

<!-- snippet: tests/pages/checking.cpp cramer-rao -->
```cpp
auto rng = std::mt19937_64{42};
// A column per run.
auto truths =
    Emrys::drawSamples(initial.toDensity().value(), 1000, rng).collect();
// J = P0^-1.
auto bound = Emrys::PosteriorCramerRaoBound<State>::create(initial).value();
for (int k = 0; k < steps; ++k) {
    // The propagation reads the truths at the start of the step.
    if (!bound.propagate(motion, truths, dt)) {
        break;  // the information matrix was not positive definite
    }
    for (Eigen::Index i = 0; i < truths.cols(); ++i) {
        truths.col(i) =
            Emrys::simulate<State>(truths.col(i), motion, dt, rng);
    }
    if (!bound.update(truths, range)) {
        break;
    }
}
// No filter's mean squared error is below it.
auto const floor = bound.covariance().value();
```
