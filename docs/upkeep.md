# Upkeep between steps

Upkeep keeps a filter's representation in bounds without meaning to change the distribution much: resampling particles whose weights have degenerated, roughening them after, pruning the improbable particles, components, or cells, or repairing a covariance that rounding has left not positive definite. The filters never do it on their own; the caller applies it to the filter's `state()` where it fits the problem, such as once after the last update before a propagation. Upkeep is not a reduction policy, which acts inside an update on the branches of one measurement; upkeep acts between steps on the whole state.

This page says what to apply to each kind of filter, how a filter holds its upkeep, which state takes which action, what the actions and triggers return, and what they allocate.

## What to apply to each filter

### A particle filter

A particle filter never resamples by itself: after each step's updates, apply upkeep such as `Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng))` to `filter.state()`. Upkeep is called with the state alone; `resample(rng)` and `roughen(rng)` hold a reference to the generator, which must outlive them, and an execution policy, when wanted, goes to the factory first, as in `resample(std::execution::par, rng)`.

Resampling copies the particles that explain the measurements and drops the rest, and process noise then spreads the copies apart again. A state with little or no process noise, such as a stationary emitter or a calibration parameter under `Constant`, gets no such spread, and its cloud collapses onto a few points. Follow the resample with a `Roughen`, which moves each particle by a draw from a kernel fit to the cloud (the regularized particle filter): `Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng), Emrys::upkeep::roughen(rng))`. Each roughening widens the cloud a little, so its covariance runs slightly large.

The trigger holds a reference to the generator, so a class that holds both its generator and the trigger must not be copied or moved with the default members: build the trigger where it is applied, as `benchmarks/particles/emrys_particles.h` does, since it costs nothing to make.

`Resample` draws the ancestors with a resampler, `Emrys::resamplers::Systematic` unless one is given after the generator. The [Resamplers](https://emrys-math.github.io/emrys-filter/group___resamplers.html) module says what a resampler is, which ones the library names, and what each needs.

### A Gaussian mixture filter

A Gaussian mixture is pruned and merged the same way. A mixture filter started from a grid of components soon holds many whose weight the measurements have driven to nearly zero, and each one still costs an update. `Emrys::upkeep::pruneBelow(1e-6)` applied to `filter.state()` removes every component whose normalized weight is below 1e-6 and renormalizes the rest, always keeping the most probable; `upkeep::pruneTail(1e-3)` removes the lightest components while their total weight stays below 1e-3, and `upkeep::pruneToSize(32)` the lightest until 32 remain. Each returns whether it removed any, as a `std::expected` that fails as the mixture's weights do.

`upkeep::mergeToSize(4)` merges a Gaussian mixture's components by the greedy reduction of [Runnalls (2007)](reference/bibliography.md#Runnalls2007), the pair of least cost first, until 4 remain, and `upkeep::mergeBelow(0.01)` while the cheapest pair costs less than 0.01 nats; [gaussian_mixture.cpp](../examples/gaussian_mixture.cpp) runs the first under a trigger. The cost is `runnallsMergeCost()` ([divergences.md](divergences.md)), an upper bound on the divergence each merge adds. What a cost of so many nats means for the estimate is an open question, so the ceiling is the caller's. A reduction by another cost or another search is written from `MixtureParams::merged()`, `merge()`, or `edit()`, under which merges keep every index until the edit commits. `upkeep::splitByNonlinearity(model, nonlinearityLimit, componentLimit)` splits them, as the binomial Gaussian mixture filter of [Raitoharju, Ali-Löytty, and Piché (2015)](reference/bibliography.md#Raitoharju2015) does before each update by a scalar measurement model: each component whose nonlinearity under the model is at least `nonlinearityLimit` becomes at most its share of `componentLimit` by weight. The split depends on the model alone, not on the measured value, and the reduction after it stays the caller's.

### A Kalman filter

A Kalman filter takes upkeep too: when rounding leaves its covariance not positive definite, as the default update can after a measurement far more precise than the prior, `Emrys::upkeep::repairCovariance()(filter.state())` adds a ridge to its diagonal, and returns whether it had to. Observing such a measurement with `Emrys::updates::joseph()` avoids it in the update, at more cost per update.

## A filter that holds its upkeep

Every filter holds one upkeep, given last to its constructor and `None` unless given, and runs it on its state when the caller calls `maintain()`:

<!-- snippet: tests/pages/upkeep.cpp held-upkeep -->
```cpp
auto filter = Emrys::ParticleFilter{
    model,
    initial,
    Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng))};
auto const updated = filter.update(fix);
// The same as filter.upkeep()(filter.state()).
auto const maintained = filter.maintain();
```

`Emrys::upkeep::sequence(...)` makes several actions one value, run in order every time, so that a filter's whole upkeep is one value.

## Which state takes which action

Every action leaves a state of the type it found, since the filter fixed that type for its cost (a shared covariance, a regular grid) and `state()` hands out a reference to it. Within the type it may change the size: the particles, components, or cells a prune leaves, the particles a `Resample` draws, or splits. What changes the type, such as `drawSamples()` from a mixture, `fitMixture()` from particles, or collapsing a mixture into one Gaussian, is a conversion the caller makes outside the filter.

Each operation applies to the states with the members it calls, and `UpkeepOperation` answers whether it does (Prune is all three prunes, Merge is both merges, Floor is `FloorModes`, and Repair is `RepairCovariance`):

| State, and its filter | Resample | Roughen | Prune | Merge | Floor | Repair |
|---|---|---|---|---|---|---|
| `GaussianParams`: `KalmanFilter` | | | | | | yes |
| `ParticleSet`: `ParticleFilter` | yes | yes | yes | | | |
| `ParticleSet` with a kernel per particle | yes | | yes | | | |
| `ParticleGaussianParams`: `RbParticleFilter` | yes | yes | yes | | | |
| `ParticleGaussianParams` with a kernel per particle: `RbParticleFilter` over a static block | yes | | yes | | | |
| `MixtureParams` of Gaussians: `MixtureFilter` | | | yes | yes | | yes |
| `MixtureParams` of hybrids: `MixtureFilter` | | | yes | | yes | yes |
| `HybridGaussianParams`: `ImmFilter`, `AmmFilter` | | | | | yes | yes |
| `GridGaussianParams`: the point-mass filters | | | yes | | | |
| `CategoricalParams`: `HiddenMarkovFilter` | | | | | yes | |

`WhenSize` needs only `size()`, and `WhenEss` `ess()`, which the particle states have. A grid isn't resampled, since two copies of a cell would evolve identically; its points are sampled instead by a Rao-Blackwellized particle filter over a static block, whose resampler may split them ([grid-filters.md](grid-filters.md)). `Roughen` draws from the set's shared kernel, so a set with a kernel per particle is moved by `resamplers::regularized()` instead. Of the Gaussian forms only the covariance form repairs: the square-root form refuses a repair at compile time, and the information forms have none.

## Actions and triggers

Each upkeep object is a function object called with the state alone. It returns whether it changed the state, or a `NumericError`: a `WeightError` if the weights are invalid, or a `GaussianError` if a covariance can't be repaired.

Actions do the work unconditionally, and each the library names leaves the state unchanged when it returns an error. They are `Resample`, `KldResample`, `Roughen`, `PruneBelow`, `PruneTail`, `PruneToSize`, `FloorModes`, and `RepairCovariance`. An action returns true when it did its work and false when the work would have been nothing: a prune that removed nothing, `Roughen` by zero, `FloorModes` with no mode below the floor, `RepairCovariance` on covariances that factorize. `Resample` returns true even on equal weights, since it redraws the particles. What else an action needs is given to its factory: `Resample` and `Roughen` hold a reference to the random generator they draw from, which must outlive them, and a caller's action captures what it needs.

Triggers decide whether to run the actions they hold, in order, on the same state. They are `When`, which runs its actions when a predicate of the state holds, and `WhenEss` and `WhenSize`, the two the library names, each testing what it is named for with a comparator given first, a standard one such as `std::less` or the caller's own. A trigger stops at the first error and returns it, and the actions that ran before it keep their effect, so a caller who needs all or nothing copies the state before the call. A trigger runs a caller's action too: any function object of the state that returns `std::expected<bool, WeightError>`.

<!-- snippet: tests/pages/upkeep.cpp upkeep-objects -->
```cpp
namespace upkeep = Emrys::upkeep;

// Particles: resample, then roughen, when the effective sample size is
// below half the number of particles.
auto const resample = upkeep::whenEss(
    std::less{},
    0.5,
    upkeep::resample(rng),
    upkeep::roughen(rng));
auto const resampled = resample(particleFilter.state());
// The same, with its loops under an execution policy.
auto const inParallel = upkeep::whenEss(
    std::execution::par,
    std::less{},
    0.5,
    upkeep::resample(std::execution::par, rng),
    upkeep::roughen(std::execution::par, rng));
auto const resampledAgain = inParallel(particleFilter.state());
// Grid cells.
auto const thin =
    upkeep::whenSize(std::greater{}, 4096, upkeep::pruneTail(1e-6));
auto const thinned = thin(pointMassFilter.state());
// Mixture components.
auto const prune = upkeep::pruneBelow(1e-5);
auto const pruned = prune(mixtureFilter.state());
// Mixture components, or particles, held to a number.
auto const bound =
    upkeep::whenSize(std::greater{}, 64, upkeep::pruneToSize(32));
auto const bounded = bound(mixtureFilter.state());
// A Gaussian, as a Kalman filter's.
auto const repair = upkeep::repairCovariance();
auto const repaired = repair(kalmanFilter.state());
```

## Execution policies and allocation

An execution policy, when wanted, is given to the factory too, first, as it comes before the range in a standard algorithm ([execution.md](execution.md)): `Resample` and `Roughen` run their loops under it, and `whenEss(policy, ...)` takes the effective sample size under it. The other actions run sequentially and take none.

Upkeep runs on the filter's state, which allocates through its allocator ([allocation.md](allocation.md)). Under `Emrys::execution::sequential`, `Resample` to a size within the set's capacity, `Roughen` on a `ParticleSet` or a Rao-Blackwellized state, the prunes once the state's capacity is set, and `FloorModes` allocate nothing. A `Resample` by a resampler whose function per child is batched allocates its batch scratch at its first call, and `RepairCovariance` a copy of each covariance it repairs. Under another policy the standard algorithms allocate.

## Sources

Resampling when the effective sample size falls is the sequential importance resampling of [Arulampalam et al. (2002)](reference/bibliography.md#Arulampalam2002), §V-A, Algorithm 3; roughening after it is the regularized particle filter of [Musso, Oudjane, and Le Gland (2001)](reference/bibliography.md#Musso2001), as given in [Arulampalam et al. (2002)](reference/bibliography.md#Arulampalam2002), §V-B3, Algorithm 6, with a Gaussian kernel; KLD-sampling is [Fox (2003)](reference/bibliography.md#Fox2003); and the floor on mode probabilities is [Athans et al. (1977)](reference/bibliography.md#Athans1977).
