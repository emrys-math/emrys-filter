# Smoothing past estimates

A filter's estimate of a state uses the measurements up to that state's time. A smoother estimates a past state from the measurements after it as well: every state of a run once it has ended (fixed interval), the states of a window behind the newest step (fixed lag), or one chosen state while the filter runs on (fixed point). Smoothing changes nothing in the filter. The record of the forward pass is a *history*, which the caller keeps outside the filter. Each step, the filter's `propagateJoint()` propagates as `propagate()` does and returns what the backward pass needs of the step, and the history's `push()` records it. `smooth()` then takes the filter's latest state and fills the smoothed estimate of every recorded step, from the newest step back.

<!-- snippet: tests/pages/smoothers.cpp fixed-interval -->
```cpp
auto filter = Emrys::KalmanFilter{motion, prior};
auto history = Emrys::GaussianHistory<State>{};
for (auto const & fix : fixes) {
    // propagateJoint() propagates as propagate() does, and returns what
    // a smoother needs of the step: the state before it, the state after
    // it, and their cross-covariance.
    history.push(filter.propagateJoint(dt));
    if (!filter.update(Emrys::observe(gps, fix))) {
        break;
    }
}
// The backward pass, from the filter's last state, which every fix has
// already reached.
history.smooth(filter.state());
for (auto const & step : history) {
    // The state the step's propagation started from, given every fix.
    Emrys::GaussianParams<State> const & smoothed = step.smoothed;
    // What the filter held there, given only the fixes before it.
    Emrys::GaussianParams<State> const & filtered = step.joint.filtered;
}
```

A step of a history is one propagation. Its `joint` is what the filter recorded, and its `smoothed` is the estimate of the state that the propagation started from, which is a copy of the filtered estimate until `smooth()` runs. The filter's latest state has no step: no measurement comes after it, so it is its own smoothed estimate. A history holds no measurement, and updates need no recording, because the filtered estimate of a step already holds every update before its propagation. The caller may therefore update any number of times between two propagations, by any method.

## Which smoother

Each filter that has a smoother has a history of its own, with the same `push()`, `smooth()`, `front()`, `back()`, `size()`, and iteration from the oldest step to the newest. The [Smoothers](https://emrys-math.github.io/emrys-filter/group___smoothers.html) module of the reference gives each backward pass with its equations and its departures from its source, and [reference/bibliography.md](reference/bibliography.md) the sources.

| Filter | History | A step's `smoothed` | The backward pass |
|---|---|---|---|
| `KalmanFilter` | `GaussianHistory` | A `GaussianParams` | Rauch, Tung, and Striebel (1965), in the tangent space of the state's space |
| `ImmFilter` | `HybridGaussianHistory` | A `HybridGaussianParams`: a probability and a Gaussian for each mode | The backward IMM smoother of Nadarajah, Tharmarasa, McDonald, and Kirubarajan (2012), with the mode probabilities by the expectation correction of Barber (2006) |
| `GaussianMixtureFilter` | `GaussianMixtureHistory` | A `GaussianMixtureParams` with one component for each filtered component of the step | Rahmathullah, Svensson, and Svensson (2014), over each component's lineage |
| `ParticleFilter` | `ParticleHistory` | A `ParticleSet` | Ancestor tracing, Kitagawa (1996), or backward simulation, Godsill, Doucet, and West (2004) |
| `HiddenMarkovFilter` | `CategoricalHistory` | A `CategoricalParams` | The forward-backward algorithm, and the Viterbi algorithm for the most probable sequence |

Only the covariance form of the Kalman filter records its steps: `SqrtKalmanFilter`, `UdKalmanFilter`, `InfoFilter`, and `SqrtInfoFilter` have no `propagateJoint()`, and [choosing.md](choosing.md) says how to convert a state between the forms. The Rao-Blackwellized filters and `PointMassFilter` have no smoother.

## A window behind the newest step

A history made with a `Lag` keeps only its newest steps, so `smooth()` after each update gives the estimates of a window that moves with the filter. Every history takes a `Lag`.

<!-- snippet: tests/pages/smoothers.cpp fixed-lag -->
```cpp
auto filter = Emrys::KalmanFilter{motion, prior};
// A window of the newest three steps.
auto window = Emrys::GaussianHistory<State>{Emrys::Lag{3}};
for (auto const & fix : fixes) {
    window.push(filter.propagateJoint(dt));
    if (!filter.update(Emrys::observe(gps, fix))) {
        break;
    }
    window.smooth(filter.state());
    // Once the window is full: the state three steps back, given the
    // fixes up to this one.
    Emrys::GaussianParams<State> const & lagged = window.front().smoothed;
}
```

A window's estimates are the fixed-interval pass's over the same steps, by the same arithmetic. Each `smooth()` costs one backward step for each step of the window, and the history keeps no smoothed estimate between two calls, since a new measurement changes every one of them. Once the window is full, `push()` reuses the storage of the step it drops, so a window over a bounded space allocates nothing from then on ([allocation.md](allocation.md)).

## One past state, as the filter runs

`FixedPointSmoother` refines the estimate of one state at every later step, in constant work per step and with no history. It is made from the filter's state at the step to smooth, takes each later propagation's joint, and gives the estimate of that state from every measurement so far.

<!-- snippet: tests/pages/smoothers.cpp fixed-point -->
```cpp
// The state to refine is the one the filter holds now.
auto point = Emrys::FixedPointSmoother{filter.state()};
for (auto const & fix : fixes) {
    point.push(filter.propagateJoint(dt));
    if (!filter.update(Emrys::observe(gps, fix))) {
        break;
    }
    // That state, given the fixes up to this one.
    refined = point.smoothed(filter.state());
}
```

On a space of plain vectors, the estimate is the fixed-interval smoother's estimate of that state over the steps so far, to rounding. On a manifold the two differ by where each covariance is moved between tangent spaces.

## A nonlinear model: smooth by iteration

A forward pass linearizes each step about the estimate the filter held at that step, which later measurements would have corrected. `smoothIterated()` runs the caller's forward pass again, each step linearized about the smoothed estimate of the pass before ([linearizing-about.md](linearizing-about.md)), and smooths it, until no smoothed mean moves by more than a tolerance.

<!-- snippet: tests/pages/smoothers.cpp iterated -->
```cpp
using Pass =
    std::expected<Emrys::GaussianParams<State>, Emrys::GaussianError>;
// The forward pass again, from its start, into an empty history. about(k)
// is the last smoothed estimate of the state at step k, to linearize at.
auto const pass = [&](auto & next, auto const & about) -> Pass {
    auto again = Emrys::KalmanFilter{motion, prior};
    Eigen::Index k = 0;
    for (double const z : ranges) {
        next.push(again.propagateJoint(dt, about(k)));
        auto const updated = again.update(sighting(z), about(k + 1));
        if (!updated) {
            return std::unexpected{updated.error()};
        }
        ++k;
    }
    return again.state();
};
// history holds the first pass, and filter.state() is its last state.
auto const result = Emrys::smoothIterated(
    history,
    filter.state(),
    pass,
    {.tolerance = 1e-6});
if (!result) {
    return;  // a pass failed, and history holds the pass before it
}
bool const converged = result->converged;
```

Here `sighting(z)` is a range measurement under `methods::linearized()`. In the pass, `about(k)` goes first among the inputs of the propagation that starts at step `k`, and after each measurement taken at step `k`'s time; the steps count from 0 at the first recorded step, and `about(size())` is for the latest state. The pass is the caller's code, so it may hold whatever measurements, inputs, and updates the first pass did.

Under `methods::linearized()` the iteration is the iterated extended Kalman smoother, which is Gauss-Newton on the posterior mode of the whole trajectory (Bell 1994). Under a sigma-point method it is the iterated posterior linearization smoother of García-Fernández, Svensson, and Särkkä (2017). Neither is sure to converge: the result's `converged` says whether the tolerance stopped it or the `maxIterations` of its options did, `iterations` counts the passes, and `latest` is the last pass's final state. On an affine model one pass gives `smooth()`'s estimates.

## Two filters

`GaussianHistory::smoothByTwoFilters()` is the two-filter smoother of Fraser and Potter (1969). It combines each step's filtered Gaussian with the information that a second filter, an `InfoFilter` run backward over the same measurements, gathered from the measurements after the step. The caller gives the backward filter and a function that updates it with the measurements of a step. On an affine model its estimates are `smooth()`'s to rounding. Its reference entry has an example.

## A multiple model filter

An `ImmFilter` can fill a joint that the caller keeps, so that a window allocates nothing once it is full. Its history's backward pass interacts the modes as the filter does going forward.

<!-- snippet: tests/pages/smoothers.cpp imm -->
```cpp
auto history = Emrys::HybridGaussianHistory<State, Maneuver>{};
// One joint, which each step fills again.
Emrys::HybridPropagatedJoint<State, Maneuver> joint;
for (auto const & fix : fixes) {
    imm.propagateJoint(dt, joint);
    history.push(joint);
    if (!imm.update(Emrys::observe(gps, fix))) {
        break;
    }
}
history.smooth(imm.state());
for (auto const & step : history) {
    // The smoothed probability of each mode at the step, and the
    // smoothed Gaussian of each mode collapsed into one.
    auto const modes = step.smoothed.modes().toDensity();
    auto const density = step.smoothed.toDensity();
    if (!modes || !density) {
        break;
    }
    double const turning =
        modes->probability(Emrys::valueOf<Maneuver, Turn>());
    Emrys::GaussianParams<State> const smoothed = density->collapsed();
}
```

Recording costs one more propagation for each pair of modes in `propagateJoint()`: the smoothed mode probabilities need each mode's filtered Gaussian moved through every other mode's model.

## A Gaussian mixture filter

A `GaussianMixtureHistory` is used as a `GaussianHistory` is: `history.push(filter.propagateJoint(dt))` each step, and `history.smooth(filter.state())`. Between two propagations the filter's updates and the caller's upkeep ([upkeep.md](upkeep.md)) branch, reweight, merge, and drop components. The mixture's lineage records each component's share from each component of the last propagation, and the backward pass follows it. The smoothed mixture of a step has one component for each filtered component of that step, in the same order, and a component that nothing later descends from, such as one that was pruned, keeps its filtered Gaussian with zero weight.

## A particle filter

A `ParticleHistory` records the particles before each propagation. `smooth()` follows each current particle's ancestors back through the resamples, so particle `j` of a step's smoothed set is the state at that step of the trajectory that ends in the current particle `j`, with the current particle's weight.

<!-- snippet: tests/pages/smoothers.cpp particles -->
```cpp
auto particles = Emrys::ParticleFilter{
    motion,
    Emrys::ParticleSet<State>{Emrys::drawSamples(*density, count, rng)}};
auto const resample = Emrys::upkeep::whenEss(
    std::less{},
    0.5,
    Emrys::upkeep::resample(resampling));
// A window of the newest two steps, and a record of every step.
auto window = Emrys::ParticleHistory<State>{Emrys::Lag{2}};
auto history = Emrys::ParticleHistory<State>{};
for (auto const & fix : fixes) {
    // The record is the particles before the propagation. Between two
    // records the particles may be resampled once, and nothing else
    // may reorder them.
    window.push(particles.state());
    history.push(particles.state());
    particles.propagate(dt, rng);
    if (!particles.update(Emrys::observe(gps, fix))
        || !resample(particles.state())) {
        break;
    }
    // Each particle's ancestor two steps back, with the particle's
    // weight of now.
    window.smooth(particles.state());
    auto const lagged = window.front().smoothed.moments();
}
```

Each resample keeps only some lineages, so far enough back every traced path passes through a few particles and the smoothed sets lose their spread. Ancestor tracing is therefore a fixed-lag smoother, for a lag short enough that the paths have not yet collapsed. The history reads a resample from the particle set, which is why at most one may fall between two records, and why nothing else may renumber the particles there: `ParticleSet::removeIf()`, a prune, an insertion, or an erasure. `ParticleFilter::auxiliaryStep()` resamples within the step, and that resample is the one between the records around it.

Backward simulation does not lose its spread. It draws whole trajectories backward through the record, each step by the filtering weights times the density of the transition to the state drawn after it, which the caller gives:

<!-- snippet: tests/pages/smoothers.cpp backward-simulation -->
```cpp
// The density of the state after a step given the state before it:
// the model's own, a Gaussian about its step. A model whose noise is
// singular has none, and transitionDensity() returns an error.
auto const transition = Emrys::transitionDensity(State{}, motion, dt);
if (!transition) {
    return;
}
auto const logTransition = [&](auto const & from, auto const & to) {
    return transition->logDensity(from, to);
};
// 200 trajectories, each drawn backward through every recorded step.
history
    .smoothByBackwardSimulation(rng, particles.state(), 200, logTransition);
auto const first = history.front().smoothed.moments();
```

Each step's smoothed set then holds one particle for each trajectory, with equal weights, and read across the steps a particle is one draw of the whole trajectory. Each trajectory costs the transition density at every particle of every step, twice. It does not read the resamples, so the record may hold resamples of any kind.

`transitionDensity(space, model, dt)` gives a process model's own density, the density of the state that `simulate()` draws, with the noise over the step factorized once (`TransitionDensity.h`). It returns `NumericError::NotPositiveDefinite` for a model whose noise over a step is singular, as beside a `Constant` block, or where one acceleration drives a position and a velocity: the next state then lies on the directions the noise reaches, every earlier state but the one it was drawn from has a density of zero for it, and backward simulation by that density keeps each particle's own ancestor, as ancestor tracing does (Lindsten, Bunch, Singh, and Schön, 2015, §5.3). It takes a model in discrete time, whose noise is the same for every state, and sure inputs alone.

## A hidden Markov model

A `CategoricalHistory` records a `HiddenMarkovFilter`, whose state is a distribution over a discrete space ([discrete-spaces.md](discrete-spaces.md)).

<!-- snippet: tests/pages/smoothers.cpp weather hidden-markov -->
```cpp
struct Dry {};
struct Wet {};
struct Weather : Emrys::Named<Dry, Wet> {};
// What is seen each day: 0, no umbrella, or 1, an umbrella.
using Umbrella = Emrys::Finite<2>;

// Row i of the chain is the distribution of tomorrow's weather given
// today's value i, and row i of the table that of what is seen.
auto const chain = Emrys::MarkovChain<Weather>::create(
    Eigen::Matrix2d{{0.7, 0.3}, {0.3, 0.7}});
auto const table = Emrys::EmissionTable<Weather, Umbrella>::create(
    Eigen::Matrix2d{{0.8, 0.2}, {0.1, 0.9}});
if (!chain || !table) {
    return;
}
auto filter = Emrys::HiddenMarkovFilter{
    *chain,
    Emrys::CategoricalParams<Weather>::fromWeights(0.5, 0.5)};
auto history = Emrys::CategoricalHistory<Weather>{};
for (Eigen::Index const seen : umbrellas) {
    history.push(filter.propagateJoint());
    if (!filter.update(table->observe(seen))) {
        break;
    }
}
// The smoothed distribution of each day's weather.
history.smooth(filter.state());
for (auto const & step : history) {
    auto const smoothed = step.smoothed.toDensity();
}
// The most probable sequence of values, by the Viterbi algorithm: one
// value for each step, oldest first, and then the filter's last.
auto const path = Emrys::mostProbableSequence(history, filter.state());
```

`smooth()` gives each step's marginal distribution, and `mostProbableSequence()` the one sequence of values that is most probable as a whole, which need not be the most probable value of each step. Its `values` are flat indices of the space, and its `logProbability` is the sequence's posterior log-probability. Over a window it is the most probable sequence of the window's values. `transitionPosterior()` gives, for one step, the posterior probability of each pair of values at its start and its end; summed over a history these are the expected transition counts that re-estimating a chain needs, and the re-estimation itself is outside the library.

## Memory

A history without a `Lag` asks its allocator for one node at each `push()`, and never moves a step it has recorded. Each history takes the allocator as its last template argument and as a constructor argument, after the `Lag` if there is one ([allocation.md](allocation.md)).
