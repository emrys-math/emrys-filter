// The code that docs/quick-reference.md shows: tools/page_snippets.py copies
// each region into the page. One region per layer of the library, each a list
// of the spellings used most, with a test after it of what the lines did.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <random>

namespace {

// snippet: spaces-tags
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
// end snippet: spaces-tags

TEST(PagesQuickReference, Spaces) {
    // snippet: spaces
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
    // end snippet: spaces

    EXPECT_EQ(P(2, 2), 0.5);
    EXPECT_NEAR(y(2), 3.5 - 2.0 * 3.14159265358979323846, 1e-12);
    EXPECT_TRUE(e.isApprox(d, 1e-12));
    EXPECT_EQ(position(1), 2.0);
    EXPECT_NEAR(headingError(0), 0.5, 1e-12);
    EXPECT_EQ(turn, 1);
    EXPECT_EQ(Mode{}.cardinality(), 4);
    EXPECT_EQ(Emrys::differenceDimension(Attitude{}), 3);
    EXPECT_EQ((Landmarks{Landmark{}, 3}.valueDimension()), 6);
}

int distributions(Eigen::Index & drawn, double & weight) {
    auto rng = std::mt19937_64{1};

    // snippet: distributions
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
    // end snippet: distributions

    if (!moments || !ess) {
        return 2;
    }
    drawn = samples.cols();
    weight = modes.toDensity().value().probability(0);
    EXPECT_NEAR(
        logDensity,
        -0.5 * std::log(100.0) - 2.0 * std::log(2.0 * 3.14159265358979323846),
        1e-12);
    EXPECT_EQ(position.covarianceLower()(0, 0), 10.0);
    EXPECT_EQ(positionCov(1, 1), 10.0);
    EXPECT_EQ(mixture.size(), 2);
    EXPECT_NEAR(*ess, 500.0, 1e-9);
    EXPECT_LT((moments->mean() - mean).norm(), 1.0);
    return 0;
}

TEST(PagesQuickReference, Distributions) {
    Eigen::Index drawn = 0;
    double weight = 0.0;
    ASSERT_EQ(distributions(drawn, weight), 0);
    EXPECT_EQ(drawn, 500);
    EXPECT_NEAR(weight, 0.9, 1e-12);
}

TEST(PagesQuickReference, Models) {
    double const dt = 0.5;
    Eigen::Matrix4d const F{
        {1, 0, dt, 0},
        {0, 1, 0, dt},
        {0, 0, 1, 0},
        {0, 0, 0, 1}};
    Eigen::Matrix4d const Q = 0.1 * Eigen::Matrix4d::Identity();
    Eigen::Matrix2d const R = Eigen::Matrix2d::Identity();
    Eigen::Matrix<double, 1, 1> const rangeVariance{{0.25}};
    Eigen::Vector2d const z{0.6, 0.2};
    Emrys::ValueVector<Range> const r{1.1};
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{1.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};

    // snippet: models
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
    // end snippet: models

    EXPECT_NEAR(propagated.mean()(0), 1.5, 1e-12);
    ASSERT_TRUE(updated);
    auto kalman = Emrys::KalmanFilter{linear, prior};
    kalman.propagate();
    EXPECT_TRUE(kalman.state().mean().isApprox(propagated.mean(), 1e-12));
    ASSERT_TRUE(kalman.update(ranged));
    ASSERT_TRUE(kalman.update(iterated));
    auto coast = Emrys::KalmanFilter{
        Emrys::blockwise(coasting, Emrys::RandomWalk<Velocity>{0.1}),
        prior};
    coast.propagate(dt);
    EXPECT_NEAR(coast.state().mean()(0), 1.5, 1e-12);
    auto drift = Emrys::KalmanFilter{
        Emrys::blockwise(drifting, Emrys::RandomWalk<Velocity>{0.1}),
        prior};
    drift.propagate(dt);
    EXPECT_TRUE(drift.state().mean().isApprox(coast.state().mean(), 1e-12));
    using Biased = Emrys::Composite<Position, Velocity, Bias>;
    auto biased = Emrys::KalmanFilter{
        withBias,
        Emrys::GaussianParams<Biased>{
            Emrys::ValueVector<Biased>::Zero(),
            Emrys::DifferenceMatrix<Biased>::Identity()}};
    biased.propagate(dt);
    EXPECT_GT(biased.state().covarianceLower()(4, 4), 1.0);
}

int filters(Eigen::Index & kept) {
    double const dt = 0.5;
    auto rng = std::mt19937_64{3};
    auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto const fix = Emrys::observe(
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            Emrys::additiveNoise(Eigen::Matrix2d::Identity())),
        Eigen::Vector2d{0.6, 0.2});
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
    auto mixture = Emrys::GaussianMixtureParams<State>{};
    mixture.add(std::log(0.999999), prior);
    mixture.add(std::log(0.000001), prior);
    auto const samples =
        Emrys::drawSamples(prior.toDensity().value(), 500, rng).collect();

    // snippet: filters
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
    // end snippet: filters

    unscented.propagate(dt);
    EXPECT_TRUE(unscented.state().mean().isApprox(
        Emrys::ValueVector<State>{0.5, 0.25, 1.0, 0.5},
        1e-12));
    EXPECT_TRUE(accepted);
    EXPECT_LT(logLikelihood, 0.0);
    EXPECT_NEAR(estimate(0), 0.6, 0.1);
    EXPECT_LT(cov(0, 0), 1.0);
    if (!gated || !banked || !pruned || !switched || !weighted || !resampled) {
        return 2;
    }
    EXPECT_TRUE(gated->accepted);
    EXPECT_TRUE(banked->accepted);
    EXPECT_TRUE(*pruned);
    EXPECT_TRUE(switched->accepted);
    EXPECT_TRUE(weighted->accepted);
    kept = bank.state().size();
    return 0;
}

TEST(PagesQuickReference, Filters) {
    Eigen::Index kept = 0;
    ASSERT_EQ(filters(kept), 0);
    EXPECT_EQ(kept, 1);
}

TEST(PagesQuickReference, CheckingAndSmoothing) {
    double const dt = 0.5;
    int const runs = 200;
    int const steps = 10;
    auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity()));
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
    auto const density = prior.toDensity();
    ASSERT_TRUE(density);
    int failed = 0;
    auto rng = std::mt19937_64{42};

    // snippet: checking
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
                ++failed;  // hide
                break;
            }
            nis.add(*updated);
        }
        nees.add(truth, filter.state());
    }
    bool const consistent =
        nees.verdict(0.999) == Emrys::Consistency::Consistent
        && nis.verdict(0.999) == Emrys::Consistency::Consistent;
    // end snippet: checking

    EXPECT_EQ(failed, 0);
    EXPECT_TRUE(consistent);

    Eigen::Vector2d const fixes[] = {{0.6, 0.2}, {1.1, 0.4}, {1.4, 0.8}};

    // snippet: smoothers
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
        EXPECT_TRUE(smoothed.allFinite());  // hide
    }
    // end snippet: smoothers

    EXPECT_EQ(history.size(), 3);
    // The first state, smoothed by three fixes, is surer than the prior.
    EXPECT_LT(history.begin()->smoothed.covarianceLower()(0, 0), 10.0);
}

}  // namespace
