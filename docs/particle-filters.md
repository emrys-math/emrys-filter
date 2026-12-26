# Particle filters

A particle filter carries its posterior as weighted points, so it holds a shape that no Gaussian or small mixture does, and it takes a measurement by its likelihood alone, whatever the noise. A `ParticleFilter` samples the whole state; an `RbParticleFilter` samples the blocks that need it and carries a Gaussian of the rest on each particle. [choosing.md](choosing.md) says when particles fit a problem, under "Choosing a representation": coarse measurements and a low sampled dimension. The worked cases are [particle_filter.cpp](../examples/particle_filter.cpp) and [rao_blackwellized.cpp](../examples/rao_blackwellized.cpp).

This page takes the first example's problem: a drifting target located by its ranges to two beacons, which leave two peaks, one on each side of the line through the beacons.

<!-- snippet: tests/pages/particle_filters.cpp models filter -->
```cpp
// The target drifts as a random walk.
auto const motion = Emrys::RandomWalk<Position>{0.1};
// The ranges to two beacons, which cannot tell a position from its
// mirror image across the line through them.
auto const ranges = Emrys::measurementModel(
    [left, right](auto const & inSpace, auto const &, auto const & x) {
        auto const position = Emrys::block<Position>(inSpace, x);
        return Emrys::ValueVector<Ranges>{
            (position - left).norm(),
            (position - right).norm()};
    },
    Emrys::reads(Emrys::path<Position>),
    Emrys::additiveNoise(Emrys::Variance{1.0}));

auto rng = std::mt19937_64{1};
// The particles start as draws from the prior, with equal weights.
auto const prior = Emrys::GaussianParams<State>{Emrys::Variance{9.0}};
auto const density = prior.toDensity();
if (!density) {
    return;
}
auto filter = Emrys::ParticleFilter{
    motion,
    Emrys::ParticleSet<State>{Emrys::drawSamples(*density, count, rng)}};
// The filter never resamples by itself. This resamples when the
// effective sample size falls below half the particles; it holds the
// generator by reference.
auto const resampling =
    Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng));
```

A `ParticleSet` holds the particles as the columns of a matrix, with a weight each. It is built from a matrix of states, here draws from a prior.

## A step

<!-- snippet: tests/pages/particle_filters.cpp step -->
```cpp
// The propagation draws each particle's noise, so it takes the
// generator.
filter.propagate(dt, rng);
// The update multiplies each weight by the likelihood of the
// measurement at its particle, so observe() takes no method. It is
// rejected, and leaves the weights alone, where no particle can
// explain the measurement.
auto const updated = filter.update(Emrys::observe(ranges, z));
if (!updated || !updated->accepted) {
    break;
}
if (!resampling(filter.state())) {
    break;
}
```

The process model is any process model ([process-models.md](process-models.md)), and the propagation draws from its noise. Its inputs are a process model's, with one kind more: an input that is not Gaussian, a distribution over the input's tag such as a mixture's density, a kernel density, or a Student-t, is drawn once per particle by its own `drawSample()`, as in `filter.propagate(dt, rng, slips.toDensity().value())` for a `GaussianMixtureParams<Slip>`; every other filter refuses such an input at compile time. A measurement model serves as it is written for a Kalman filter, by the Gaussian likelihood of its noise, and a measurement whose error is not Gaussian is a model known by its likelihood ([measurement-models.md](measurement-models.md)). Both steps take an execution policy first ([execution.md](execution.md)). An update's result gives the observation's log-likelihood, `logLikelihood()`, and its log-likelihood at each particle, `logLikelihoods()`: a view of the filter's scratch, valid until the filter's next call that is not const, so it costs nothing and a caller who keeps it copies it.

The update has no gate, and rejects a measurement only where its likelihood is zero at every particle. Gaussian noise is never zero, so an outlier far from the cloud is accepted, and moves nearly all the weight to the particle nearest it. For a sensor with outliers, give the noise as a mixture with a wide component ([choosing.md](choosing.md)).

## Resampling

The filter never resamples by itself. After a few updates most of the weight is on a few particles, and resampling copies those and drops the rest; the trigger above does so when the effective sample size is low. [upkeep.md](upkeep.md) gives the actions, the triggers, and the resamplers, and says how a filter can hold its upkeep and apply it at `maintain()`.

A state with little process noise gets no new spread after a resample, and its cloud collapses onto a few points. Follow the resample with `upkeep::roughen(rng)`, which moves each particle by a draw from a kernel fit to the cloud. Each call widens the cloud a little, by an amount `Roughen`'s reference entry gives; `upkeep::roughen(rng, scale)` with a scale below one widens it less. `resamplers::regularized()` does both in one: it draws each child from the kernel density of the set before the draw, the regularized particle filter's resampling.

A resampler of your own is made by `resampler()`, as a model is made by `processModel()`: the parents are chosen by one of the library's resamplers, or by `offspring()`, a function that writes how many children each particle has; and a function per child, called once for each, writes the child from its parent. Each child starts as a copy of its parent, with its share of the weights, and the function writes what it declares by named arguments: its value always, its weight with `writesWeights()`, and its kernel with `writesKernels()`, in a set that keeps a kernel per particle (`DiagonalKernels` or `FullKernels`). With `batched()` it takes the children in batches, as a batched model does. Here every box of a set of boxes splits into four:

<!-- snippet: tests/pages/particle_filters.cpp split -->
```cpp
// Four children of every box.
auto const fourEach = [](auto const &, std::span<Index> counts) {
    std::ranges::fill(counts, Index{4});
};
// Each child is a quarter of its parent's box: at the center of
// its quarter, half as wide, and with a quarter of the weight.
auto const quarter =
    [](auto const & parent, Index rank, Index, auto & child) {
        Eigen::Vector2d const variances = Emrys::kernel(parent);
        Eigen::Vector2d const offset =
            (12 * variances.array()).sqrt().matrix() / 4;
        Eigen::Vector2d const side{
            rank % 2 == 0 ? -1.0 : 1.0,
            rank / 2 == 0 ? -1.0 : 1.0};
        Emrys::value(child) =
            Emrys::value(parent) + side.cwiseProduct(offset);
        Emrys::kernel(child) = variances / 4;
        Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(4.0);
    };
auto const split = Emrys::resampler(
    Emrys::offspring(fourEach),
    quarter,
    Emrys::writesWeights(),
    Emrys::writesKernels());
if (!boxes.resample(rng, split)) {
    return;
}
```

The function may also read its child's place among its siblings, as here, and take the generator, to draw. A set of boxes that a static block's filter holds refines this way where the probability gathers ([grid-filters.md](grid-filters.md)).

## Reading the state

<!-- snippet: tests/pages/particle_filters.cpp read -->
```cpp
// The particles are the columns of states(), and the weights are
// kept as logarithms, not normalized.
auto const weights = filter.state().normalizedWeights();
if (!weights) {
    break;
}
// The weight of the particles above the beacons' line.
double const weightAbove =
    (filter.state().states().row(1).transpose().array() > 0.0)
        .select(*weights, 0.0)
        .sum();
// The mean and the covariance of the particles: with two peaks,
// a mean between them, near neither.
auto const moments = filter.state().moments();
```

`moments()` describes the posterior only once it has one peak. [trust.md](trust.md) says how to decide that, and [checking.md](checking.md) how to test a particle filter's estimate. `toDensity()` gives a kernel density over the particles, for the density at a point.

Here a coarse fix of the position settles the side:

<!-- snippet: tests/pages/particle_filters.cpp fix -->
```cpp
// A coarse fix of the position says which side the target is on.
auto const fix = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(Emrys::Variance{4.0}));
auto const fixed = filter.update(Emrys::observe(fix, truth));
```

## A step with the measurement in hand

A particle is weighted by the likelihood at its one point, so a precise measurement leaves few particles with any weight. `step()` is a propagation and an update together, in which a measurement observed with a method guides each particle's draw toward itself:

<!-- snippet: tests/pages/particle_filters.cpp guided-step -->
```cpp
// A propagation and an update in one call, with the measurement in
// hand: observed with a method, the measurement guides each particle's
// draw toward itself, and the weights correct for the guidance.
auto const guided = filter.step(
    dt,
    Emrys::observe(Emrys::methods::linearized(), fix, truth),
    rng);
```

The method linearizes the measurement about each particle's propagated state, as it would for a Kalman update, and the weights correct for the proposal whatever the linearization's error. For a measurement affine in the state with Gaussian noise, the draw is from the optimal importance function. A measurement observed without a method makes the step a `propagate()` followed by an `update()`. `auxiliaryStep()` first weights each particle by how well it is about to explain the measurement and runs the filter's upkeep, so that the resample favors the particles that will matter. The reference entries of both give their sources and what each returns.

## Sampling only what needs it

Particles fill space poorly above two or three dimensions. Where some blocks of the state are linear and Gaussian given the rest, sample the rest and carry those blocks exactly. Here a target's position is located by ranges to three beacons, and its velocity is linear given the position's path:

<!-- snippet: tests/pages/particle_filters.cpp rao-blackwellized -->
```cpp
// The model covers the whole state. The particles sample the position,
// and each carries a Gaussian of the velocity, which is linear given
// the position's path.
auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
auto const prior = Emrys::GaussianParams<State>{Emrys::Variance{1.0}};
// Draws each particle's position from the prior, and gives it the
// Gaussian of the velocity given that position.
auto filter = Emrys::RbParticleFilter{
    motion,
    Emrys::drawParticleGaussian<Position>(prior, count, rng)};
// After a resample, roughen() spreads the copies apart again.
auto const resampling = Emrys::upkeep::whenEss(
    std::less{},
    0.5,
    Emrys::upkeep::resample(rng),
    Emrys::upkeep::roughen(rng));
```

Each particle's Gaussian takes a Kalman update, so a measurement that reads the Gaussian blocks, or is observed for them, has a method:

<!-- snippet: tests/pages/particle_filters.cpp rao-blackwellized-step -->
```cpp
filter.propagate(dt, rng);
// Each particle's Gaussian takes a Kalman update, so the
// measurement has a method, as a Kalman filter's does.
auto const updated = filter.update(
    Emrys::observe(Emrys::methods::linearized(), ranges, z));
if (!updated || !updated->accepted) {
    break;
}
if (!resampling(filter.state())) {
    break;
}
```

The state is a `ParticleGaussianParams`: the sampled blocks as particles and a Gaussian of the other blocks for each, in the covariance, square-root, or U-D form ([kalman-forms.md](kalman-forms.md)).

<!-- snippet: tests/pages/particle_filters.cpp rao-blackwellized-read -->
```cpp
// One Gaussian over the whole state: the particles' spread for the
// position, and the mixture of their Gaussians for the velocity.
auto const density = filter.state().toDensity();
if (!density) {
    return;
}
Emrys::GaussianParams<State> const estimate = density->collapsed();
```

The Rao-Blackwellized filter has `step()` and `auxiliaryStep()` too, each particle's draw of the sampled block guided by the measurement. Use one where the sampled block has little process noise and the measurements are precise: `propagate()` and `update()` then leave few distinct particles after each resample, and their spread can be far smaller than the error. Roughening spreads the copies, but does not put them where the measurement is.

`RbPointMassFilter` is the same split over the cells of a grid in place of particles, best for a block that does not move. An `RbParticleFilter` whose process model doesn't write the sampled block holds it static in the same way, with particles in place of cells. [filter-structure.md](filter-structure.md) says what the Rao-Blackwellized filters share with the others.

## Smoothing

A `ParticleHistory` smooths a `ParticleFilter`'s run by ancestor tracing over a short lag, or by backward simulation ([smoothers.md](smoothers.md)).

## Sources

The bootstrap filter is that of [Gordon, Salmond, and Smith (1993)](reference/bibliography.md#Gordon1993), the guided step's proposal that of [Doucet, Godsill, and Andrieu (2000)](reference/bibliography.md#DoucetGodsill2000), the auxiliary step that of [Pitt and Shephard (1999)](reference/bibliography.md#Pitt1999), the Rao-Blackwellized filter that of [Doucet et al. (2000)](reference/bibliography.md#Doucet2000), and the regularized resampler that of [Musso, Oudjane, and Le Gland (2001)](reference/bibliography.md#Musso2001), whose moved children in a Rao-Blackwellized filter keep their parents' Gaussians as [He, Khedher, and Spreij (2019)](reference/bibliography.md#He2019) keep theirs. The reference entries of `ParticleFilter` and `RbParticleFilter` give the texts they follow and their departures.
