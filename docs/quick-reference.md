# Quick reference

The spellings used most, by layer of the library, as code: how a space is declared, a distribution built and read, a model written, a filter stepped, and an estimator checked and smoothed. Each block uses the names of the blocks above it, and the tags of the first throughout. A name that no block declares is the caller's: `F`, `Q`, and `R` are matrices, `z`, `r`, and `fixes` what was observed, `dt` the step, `runs` and `steps` counts, and `rng` a random number generator of the standard library. Every line is compiled and run with the tests, in `tests/pages/quick_reference.cpp`. Each section names the pages that explain its lines; [patterns.md](patterns.md) says how any call is put together, and which calls take which arguments.

## Spaces

A space names the blocks of a state and sizes every vector and matrix over it. [spaces.md](spaces.md), [space-sizes.md](space-sizes.md), and [discrete-spaces.md](discrete-spaces.md) explain these lines.

<!-- snippet: tests/pages/quick_reference.cpp spaces-tags spaces -->
```cpp
// A block of a state is a type of your own, derived from a coordinate type.
struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Heading : Emrys::RadiansPi<1> {};       // periodic, in [-pi, pi)
struct Attitude : Emrys::UnitQuaternion<> {};  // 4 values, 3 differences
struct Landmark : Emrys::Linear<2> {};
// A block repeated a number of times set at run time, here at most 8.
struct Landmarks : Emrys::Repeated<Landmark, 8> {
    using Repeated::Repeated;
};
struct Bias : Emrys::Linear<1> {};
// A state is its blocks, in order.
using State = Emrys::Composite<Position, Velocity>;
using Pose = Emrys::Composite<Position, Heading>;
// What a measurement writes is a block too.
struct Range : Emrys::Linear<1> {};

// A discrete space's values are types too, and its axes multiply.
struct Cruise {};
struct Turn {};
struct Maneuver : Emrys::Named<Cruise, Turn> {};
struct Inlier {};
struct Outlier {};
struct Sensor : Emrys::Named<Inlier, Outlier> {};
using Mode = Emrys::DiscreteProduct<Maneuver, Sensor>;

// The space sizes its vectors and matrices.
Emrys::ValueVector<Pose> const x{1.0, 2.0, 3.0};  // a mean, a true state
Emrys::DifferenceVector<Pose> const d{0.5, 0.5, 0.5};    // an error, a step
Emrys::DifferenceMatrix<Pose> const P = d.asDiagonal();  // a covariance

// Add a difference to a value and subtract two values through the space,
// which wraps the heading: y(2) is 3.5 - 2 pi.
Emrys::ValueVector<Pose> const y = Emrys::plus<Pose>(x, d);
Emrys::DifferenceVector<Pose> const e = Emrys::minus<Pose>(y, x);

// A block of a vector, by its tag; the space is passed as a value.
auto const position = Emrys::block<Position>(Pose{}, x);
auto const headingError = Emrys::diffBlock<Heading>(Pose{}, e);

// A named value of a discrete space is its index.
Eigen::Index const turn = Emrys::valueOf<Maneuver, Turn>();
```

## Distributions

A distribution is stored as its parameters and evaluated through its density. [distributions.md](distributions.md) explains these lines, and [divergences.md](divergences.md) compares two distributions.

<!-- snippet: tests/pages/quick_reference.cpp distributions -->
```cpp
// Parameters hold a distribution's values and change step by step.
auto prior = Emrys::GaussianParams<State>{
    Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
    Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
Emrys::ValueVector<State> const mean = prior.mean();
// The stored covariance, of which only the lower triangle is kept, and
// the block of it that a tag names.
Emrys::DifferenceMatrix<State> const cov = prior.covarianceLower();
Eigen::Matrix2d const positionCov = prior.covariance<Position>();

// A density evaluates and draws. toDensity() factorizes once and fails,
// as a std::expected, when the covariance is not positive definite.
auto const density = prior.toDensity();
if (!density) {
    return 1;
}
double const logDensity = density->logDensity(mean);
auto const samples =
    Emrys::drawSamples(*density, 500, rng).collect();  // columns

// The marginal of a block, as a view and as parameters of its own.
auto const position = prior.marginal<Position>().copy();

// A mixture of Gaussians, by log-weight.
auto mixture = Emrys::GaussianMixtureParams<State>{};
mixture.add(std::log(0.7), prior);
mixture.add(std::log(0.3), mean + Emrys::ValueVector<State>::Ones(), cov);

// Probabilities over a discrete space, by value.
auto const modes =
    Emrys::CategoricalParams<Maneuver>::fromWeights(0.9, 0.1);

// Weighted samples: the estimate and the effective sample size are
// std::expected, which fail when the weights define no distribution.
auto particles = Emrys::ParticleSet<State>{samples};
auto const moments = particles.moments();
auto const ess = particles.ess();
```

## Models

A process model moves a state over a step, a measurement model predicts a measurement from it, and a method transforms a distribution through either. [process-models.md](process-models.md), [measurement-models.md](measurement-models.md), and [transforms.md](transforms.md) explain these lines.

<!-- snippet: tests/pages/quick_reference.cpp models -->
```cpp
// A process model of the library's, by the tags of the blocks it moves,
// and one per block side by side.
auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
auto const withBias =
    Emrys::blockwise(motion, Emrys::RandomWalk<Bias>{1e-6});

// One given by its matrices, with its step fixed.
auto const linear = Emrys::fixedStep(
    Emrys::processModel(Emrys::affine(F), Emrys::additiveNoise(Q)),
    dt);

// One given by a function of the blocks it reads, which returns the
// blocks it writes. T is the scalar the method calls it with.
auto const coasting = Emrys::processModel(
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x,
        double step) {
        auto y = Emrys::zeros<T>(outSpace);
        Emrys::block<Position>(outSpace, y) =
            Emrys::block<Position>(inSpace, x)
            + step * Emrys::block<Velocity>(inSpace, x);
        return y;
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>),
    // A noise whose covariance grows with the step, by its density.
    Emrys::continuousNoise(Emrys::on<Position>(0.1)));

// The same model returning the increment of the blocks it writes, a
// difference, which the library applies with plus().
auto const drifting = Emrys::processModel(
    []<typename T>(
        auto const & inSpace,
        auto const & outSpace,
        auto const & x,
        double step) {
        auto d = Emrys::zeroDifferences<T>(outSpace);
        Emrys::diffBlock<Position>(outSpace, d) =
            step * Emrys::block<Velocity>(inSpace, x);
        return d;
    },
    Emrys::returnsIncrement(),
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
    Emrys::writes(Emrys::path<Position>),
    Emrys::continuousNoise(Emrys::on<Position>(0.1)));

// A measurement model given by a matrix for each block it reads.
auto const gps = Emrys::measurementModel(
    Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
    Emrys::additiveNoise(R));

// One given by a function, which names the block it writes.
auto const range = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const & x) {
        return T{Emrys::block<Position>(inSpace, x).norm()};
    },
    Emrys::reads(Emrys::path<Position>),
    Emrys::writes(Emrys::path<Range>),
    Emrys::additiveNoise(Emrys::on<Range>(rangeVariance)));

// A measurement is a model and what was observed, with the method that
// transforms the state through it: linearized() unless given.
auto const fix = Emrys::observe(gps, z);
auto const ranged = Emrys::observe(Emrys::methods::unscented(), range, r);
auto const iterated = Emrys::observe(
    Emrys::methods::iterated(Emrys::methods::cubature()),
    range,
    r);

// A model's steps without a filter.
auto const propagated =
    Emrys::propagate(Emrys::methods::linearized(), prior, motion, dt);
auto const updated = Emrys::update(propagated, fix);
```

## Filters

A filter owns a process model and a state, and its steps are `propagate()` and `update()`. [filters.md](filters.md) explains the steps and what they return, [choosing.md](choosing.md) which filter fits a problem, and [upkeep.md](upkeep.md) what the caller applies to the state between steps.

<!-- snippet: tests/pages/quick_reference.cpp filters -->
```cpp
// A filter is deduced from its process model and its prior, with the
// method its propagation uses when given one.
auto filter = Emrys::KalmanFilter{motion, prior};
auto unscented =
    Emrys::KalmanFilter{motion, prior, Emrys::methods::unscented()};

// A step. update() returns a std::expected, which fails when the
// innovation covariance is not positive definite.
filter.propagate(dt);
auto const updated = filter.update(fix);
if (!updated) {
    return 1;
}
bool const accepted = updated->accepted;
double const logLikelihood = updated->logLikelihood();
Emrys::ValueVector<State> const estimate = filter.state().mean();
Emrys::DifferenceMatrix<State> const cov = filter.state().covarianceLower();

// A reduction policy says what an update keeps: here, nothing of a fix
// whose NIS is beyond the chi-squared quantile.
auto const gated = filter.update(fix, Emrys::reductions::gate(0.997));

// A bank of Kalman filters, one per component of a mixture, and its
// upkeep, which the caller applies to the state.
auto bank = Emrys::GaussianMixtureFilter{motion, mixture};
bank.propagate(dt);
auto const banked = bank.update(fix);
auto const pruned = Emrys::upkeep::pruneBelow(1e-5)(bank.state());

// An interacting multiple model filter: a chain over the modes, a model
// for each, and a probability and a Gaussian for each.
auto const agile = Emrys::ConstantVelocity<Position, Velocity>{4.0};
auto imm = Emrys::ImmFilter{
    Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.05),
    Emrys::byMode<Maneuver>(
        Emrys::when<Cruise>(motion),
        Emrys::when<Turn>(agile)),
    Emrys::HybridParams{
        Emrys::CategoricalParams<Maneuver>::fromWeights(0.9, 0.1),
        prior}};
imm.propagate(dt);
auto const switched = imm.update(fix);

// A particle filter, whose propagation draws from the model's noise.
auto particles =
    Emrys::ParticleFilter{motion, Emrys::ParticleSet<State>{samples}};
particles.propagate(dt, rng);
auto const weighted = particles.update(fix);
auto const resampled =
    Emrys::upkeep::whenEss(std::less{}, 0.5, Emrys::upkeep::resample(rng))(
        particles.state());
```

## Checking an estimator

An estimator is checked in simulation, where the truth is known. [checking.md](checking.md) explains these lines, and [trust.md](trust.md) says what an estimator can tell about itself without the truth.

<!-- snippet: tests/pages/quick_reference.cpp checking -->
```cpp
// Simulate the truth and its measurements from the filter's own models,
// and test the filter's covariance against its errors: the NEES of the
// last estimate of each run, and the NIS of every update.
auto nees = Emrys::NeesMonitor{runs};
auto nis = Emrys::NisMonitor{runs * steps};
for (int run = 0; run < runs; ++run) {
    auto filter = Emrys::KalmanFilter{motion, prior};
    Emrys::ValueVector<State> truth = Emrys::drawSample(*density, rng);
    for (int k = 0; k < steps; ++k) {
        truth = Emrys::simulate<State>(truth, motion, dt, rng);
        auto const z = Emrys::simulate<State>(truth, gps, rng);
        filter.propagate(dt);
        auto const updated = filter.update(Emrys::observe(gps, z));
        if (!updated) {
            break;
        }
        nis.add(*updated);
    }
    nees.add(truth, filter.state());
}
bool const consistent =
    nees.verdict(0.999) == Emrys::Consistency::Consistent
    && nis.verdict(0.999) == Emrys::Consistency::Consistent;
```

## Smoothers

A smoother revises past estimates by the measurements that came after them. [smoothers.md](smoothers.md) has each filter's, and the [Smoothers](https://emrys-math.github.io/emrys-filter/group___smoothers.html) module of the reference lists them.

<!-- snippet: tests/pages/quick_reference.cpp smoothers -->
```cpp
// A filter that records its steps: propagateJoint() returns what a
// smoother needs of each propagation, and the history keeps it.
auto filter = Emrys::KalmanFilter{motion, prior};
auto history = Emrys::GaussianHistory<State>{};
for (auto const & fix : fixes) {
    history.push(filter.propagateJoint(dt));
    if (!filter.update(Emrys::observe(gps, fix))) {
        break;
    }
}
// The Rauch-Tung-Striebel pass, backward from the last filtered state.
history.smooth(filter.state());
// Its steps, oldest first: each holds the smoothed state it started from.
for (auto const & step : history) {
    Emrys::ValueVector<State> const smoothed = step.smoothed.mean();
}
```
