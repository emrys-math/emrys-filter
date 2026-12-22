# Models that switch, and the multiple model filters

Some systems follow one of several models at a time: a target cruises or maneuvers, a sensor works or returns outliers. The model in force is a *mode*, a value of a discrete space ([discrete-spaces.md](discrete-spaces.md)), which moves by a Markov chain. An interacting multiple model filter, `ImmFilter`, carries a probability for each mode and a Gaussian given each mode, runs one Kalman filter per mode, and mixes them through the chain at each propagation. It costs one Kalman filter per mode, whatever the length of the run. The worked case is [imm.cpp](../examples/imm.cpp), and [choosing.md](choosing.md) says when a problem needs one, under "Does the motion change regime?".

<!-- snippet: tests/pages/multiple_models.cpp modes imm -->
```cpp
// The values of the mode are types: Cruising is value 0, Maneuvering 1.
struct Cruising {};
struct Maneuvering {};
struct Maneuver : Emrys::Named<Cruising, Maneuvering> {};

// A process model for each value of the mode, labeled by its value.
auto const motion = Emrys::byMode<Maneuver>(
    Emrys::when<Cruising>(
        Emrys::ConstantVelocity<Position, Velocity>{0.01}),
    Emrys::when<Maneuvering>(
        Emrys::ConstantVelocity<Position, Velocity>{4.0}));
// The state: a probability for each mode, and a Gaussian given each
// mode, here the same one.
auto filter = Emrys::ImmFilter{
    *chain,
    motion,
    Emrys::HybridParams{
        Emrys::CategoricalParams<Maneuver>::fromWeights(0.9, 0.1),
        prior}};
```

## The chain

A `ContinuousTimeMarkovChain` holds the rates of leaving each mode for each other, so that one chain serves steps of any length:

<!-- snippet: tests/pages/multiple_models.cpp chain -->
```cpp
// Entry (i, j) is the rate, per second, of leaving mode i for mode j: a
// cruise lasts 33 s on average and a maneuver 10 s. The diagonal is not
// read.
auto const chain = Emrys::ContinuousTimeMarkovChain<Maneuver>::create(
    Eigen::Matrix2d{{0.0, 0.03}, {0.1, 0.0}});
if (!chain) {
    return;  // a rate was negative or not finite
}
```

`create()` returns a `std::expected`, since rates may fail to define a chain ([patterns.md](patterns.md)). `ContinuousTimeMarkovChain<Maneuver>::persistent(rate)` is the chain that leaves each value at one rate for any other value with equal probability, and `fromSojournTimes()` builds one from the mean time spent in each value. Where the steps are all of one length, a `MarkovChain`, made by `MarkovChain<Maneuver>::create()` from the matrix of transition probabilities over that step, serves in its place.

## The models

`byMode<Axis>()` gives a model for each value of a mode axis. Every alternative is labeled: `when<Value>(model)` for one value, and `otherwise(model)` for every value that no `when()` names. The models are process models of any kind ([process-models.md](process-models.md)) over one state space. They may differ in more than their noise, as a constant-velocity model and a coordinated turn do, and each may be taken over a fixed step with `fixedStep()`, as the example's are.

## A step

<!-- snippet: tests/pages/multiple_models.cpp imm-step -->
```cpp
filter.propagate(dt);
if (!filter.update(Emrys::observe(gps, z))) {
    break;
}
// The mode probabilities are weights, which toDensity() checks.
auto const modes = filter.state().modes().toDensity();
auto const density = filter.state().toDensity();
if (!modes || !density) {
    break;
}
double const maneuvering = modes->probability<Maneuvering>();
// The combined estimate: the one Gaussian with the mean and the
// covariance of the mixture over the modes.
Emrys::GaussianParams<State> const estimate = density->collapsed();
// The Gaussian given one mode.
Emrys::GaussianParams<State> const & given =
    filter.state().conditional(Emrys::valueOf<Maneuver, Maneuvering>());
```

`propagate()` mixes the modes' Gaussians through the chain over the step and moves each through its mode's model, and `update()` updates each and multiplies its mode's probability by how well it predicted the measurement. The update's result holds each mode's ([filters.md](filters.md)). The filter takes a propagation method after its prior, and a measurement its own, as a `KalmanFilter` does.

The combined estimate has the moments of a mixture and is not a Gaussian, so its NEES is not chi-squared, as the check at the end of [imm.cpp](../examples/imm.cpp) explains. [trust.md](trust.md) says when one mean and covariance describe such a posterior, and how to test an estimator that reports them.

## Simulating a switching system

A `SwitchingModel` is the chain and the models together, which is what the filter builds from the two. Its `visit()` calls a function with the model of one mode:

<!-- snippet: tests/pages/multiple_models.cpp simulate -->
```cpp
// Over a step the chain is a discrete one: row i of its matrix is the
// distribution of the mode one step after mode i.
Emrys::MarkovChain<Maneuver> const step = chain->transition(dt);
double const stays = step.matrix()(0, 0);
// The chain and the models together, as the filter holds them.
auto const switching = Emrys::SwitchingModel{*chain, motion};
for (int k = 0; k < 200; ++k) {
    // The mode moves by the chain, and the state by the mode's model,
    // which visit() gives to the function.
    mode = Emrys::simulate(mode, step, rng);
    truth = switching.visit(mode, [&](auto const & model) {
        return Emrys::simulate<State>(truth, model, dt, rng);
    });
    maneuvers +=
}
```

## More than one axis

A mode space may be a product of axes, each with a chain of its own, and each model or noise names the one axis it depends on. Here the maneuver sets the motion and the sensor's state sets the noise of a fix:

<!-- snippet: tests/pages/multiple_models.cpp sensor-modes two-axes -->
```cpp
struct Inlier {};
struct Outlier {};
struct Sensor : Emrys::Named<Inlier, Outlier> {};
// A mode of the filter is a maneuver and a sensor state: four values.
using Mode = Emrys::DiscreteProduct<Maneuver, Sensor>;

// The sensor's state has a chain of its own: an outlier arrives every
// 20 s on average, and the sensor recovers in 1 s. The two axes move
// independently.
auto const sensorChain = Emrys::ContinuousTimeMarkovChain<Sensor>::create(
    Eigen::Matrix2d{{0.0, 0.05}, {1.0, 0.0}});
if (!sensorChain) {
    return;
}
auto const chain = Emrys::ContinuousTimeMarkovChain<Mode>::independent(
    *maneuverChain,
    *sensorChain);
// The fix's noise is by the sensor's axis, and the motion by the
// maneuver's: each names the axis it depends on. The model sizes each
// standard deviation by the fix's two coordinates.
auto const gps = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(
        Emrys::byMode<Sensor>(
            Emrys::when<Inlier>(Emrys::StandardDeviation{1.0}).weight(0.95),
            Emrys::when<Outlier>(Emrys::StandardDeviation{50.0})
                .weight(0.05))));
auto filter = Emrys::ImmFilter{
    chain,
    motion,
    Emrys::HybridParams{
        Emrys::CategoricalParams<Mode>::fromWeights(0.85, 0.05, 0.08, 0.02),
        prior}};
```

The filter then runs a Kalman filter for each of the four modes. The prior's weights are in the order of the product's flat index, in which the last axis varies fastest. The probability of one axis's values is a marginal of the modes:

<!-- snippet: tests/pages/multiple_models.cpp two-axes-read -->
```cpp
// The probability of one axis's value is summed over the other's.
auto const sensor = filter.state().modes().marginal<Sensor>();
auto const sensorDensity = sensor.toDensity();
if (!sensorDensity) {
    break;
}
double const outlierNow = sensorDensity->probability<Outlier>();
```

A noise by mode also serves a filter with no such axis, which reads it as a mixture with the alternatives' weights at every update, an outlier that has no memory. [filter-structure.md](filter-structure.md) says where the two readings agree.

## One model for the whole run

Where the mode does not change but is not known, as when one of several candidate models holds, `AmmFilter` runs the same bank without a chain. Each mode's filter runs on its own, and the mode probabilities are Bayes' rule over how well each has predicted the measurements:

<!-- snippet: tests/pages/multiple_models.cpp amm -->
```cpp
// One model holds for the whole run, and which one is not known.
auto bank = Emrys::AmmFilter{
    motion,
    Emrys::HybridParams{
        Emrys::CategoricalParams<Maneuver>::fromWeights(0.5, 0.5),
        prior},
    // Keeps every probability above a floor, so that no model is ruled
    // out for good.
    Emrys::upkeep::floorModes(1e-3)};
for (int k = 0; k < 12; ++k) {
    bank.propagate(dt);
    if (!bank.update(Emrys::observe(gps, path[std::size_t(k)]))
        || !bank.maintain()) {
        break;
    }
}
auto const modes = bank.state().modes().toDensity();
```

A probability that reaches zero never recovers, so the estimator cannot follow a mode that changes after all. `upkeep::floorModes()` bounds the probabilities below, and the filter applies it at `maintain()` ([upkeep.md](upkeep.md)). An `AmmFilter` identifies a model and does not track a switching one: where the mode can change, give an `ImmFilter` a chain.

## Smoothing

A `HybridGaussianHistory` smooths an `ImmFilter`'s run, mode probabilities included ([smoothers.md](smoothers.md)).

## Sources

The interacting multiple model algorithm is that of [Blom and Bar-Shalom (1988)](reference/bibliography.md#Blom1988). The reference entries of `ImmFilter` and `AmmFilter` give their equations, the texts they follow, and their departures.
