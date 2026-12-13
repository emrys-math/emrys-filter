// The code that docs/smoothers.md shows: tools/page_snippets.py copies each
// region into the page. Each test runs a forward pass on a few position
// fixes, smooths it, and checks the smoothed estimates against another
// smoother of the same pass or against the filter's.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <expected>
#include <functional>
#include <iterator>
#include <random>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;
struct Range : Emrys::Linear<1> {};

struct Cruise {};
struct Turn {};
struct Maneuver : Emrys::Named<Cruise, Turn> {};

// snippet: weather
struct Dry {};
struct Wet {};
struct Weather : Emrys::Named<Dry, Wet> {};
// What is seen each day: 0, no umbrella, or 1, an umbrella.
using Umbrella = Emrys::Finite<2>;
// end snippet: weather

// The step, which each test names dt.
double const timeStep = 0.5;

auto makeMotion() {
    return Emrys::ConstantVelocity<Position, Velocity>{0.1};
}

auto makeGps() {
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity()));
}

auto makePrior() {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
}

// Fixes of a target that leaves the origin at the prior's velocity.
std::vector<Eigen::Vector2d> makeFixes() {
    return {
        {0.6, 0.2},
        {1.1, 0.4},
        {1.4, 0.8},
        {2.1, 0.9},
        {2.4, 1.3},
        {3.1, 1.4},
        {3.4, 1.8},
        {4.0, 2.1}};
}

// The fixed-interval pass that the other tests compare with.
auto smoothedFixes() {
    auto const gps = makeGps();
    auto filter = Emrys::KalmanFilter{makeMotion(), makePrior()};
    auto history = Emrys::GaussianHistory<State>{};
    for (auto const & fix : makeFixes()) {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(Emrys::observe(gps, fix)));
    }
    history.smooth(filter.state());
    return history;
}

TEST(PagesSmoothers, FixedInterval) {
    double const dt = timeStep;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const prior = makePrior();
    auto const fixes = makeFixes();
    double widest = 0.0;

    // snippet: fixed-interval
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
        EXPECT_LE(  // hide
            smoothed.covarianceLower().trace(),  // hide
            filtered.covarianceLower().trace() + 1e-12);  // hide
        widest = std::max(widest, smoothed.covarianceLower()(0, 0));  // hide
    }
    // end snippet: fixed-interval

    ASSERT_EQ(history.size(), 8);
    // The first state, which the filter knew to a variance of 10, is known
    // from the later fixes to about one fix's variance.
    EXPECT_EQ(history.front().joint.filtered.covarianceLower()(0, 0), 10.0);
    EXPECT_LT(history.front().smoothed.covarianceLower()(0, 0), 1.0);
    EXPECT_LT(widest, 1.0);
}

TEST(PagesSmoothers, FixedLag) {
    double const dt = timeStep;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const prior = makePrior();
    auto const fixes = makeFixes();
    auto const full = smoothedFixes();
    auto last = prior;

    // snippet: fixed-lag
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
        last = lagged;  // hide
    }
    // end snippet: fixed-lag

    ASSERT_EQ(window.size(), 3);
    // After the last fix the window's steps are the last three of the
    // fixed-interval pass, with the same arithmetic.
    auto const expected = std::next(full.begin(), 5);
    EXPECT_EQ(last.mean(), expected->smoothed.mean());
    EXPECT_EQ(last.covarianceLower(), expected->smoothed.covarianceLower());
}

TEST(PagesSmoothers, FixedPoint) {
    double const dt = timeStep;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const fixes = makeFixes();
    auto const full = smoothedFixes();
    auto filter = Emrys::KalmanFilter{motion, makePrior()};
    auto refined = filter.state();

    // snippet: fixed-point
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
    // end snippet: fixed-point

    EXPECT_EQ(point.steps(), 8);
    // The state it refined is the first of the fixed-interval pass.
    auto const & expected = full.front().smoothed;
    EXPECT_TRUE(refined.mean().isApprox(expected.mean(), 1e-10));
    EXPECT_TRUE(
        refined.covarianceLower().isApprox(expected.covarianceLower(), 1e-10));
}

TEST(PagesSmoothers, Iterated) {
    double const dt = timeStep;
    auto const motion = makeMotion();
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{3.0, 4.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{4.0, 4.0, 1.0, 1.0}.asDiagonal()};
    // The distance from the origin, which is nonlinear in the position.
    auto const ranging = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{0.01}));
    std::vector<double> const ranges{5.6, 6.2, 6.7, 7.4, 7.9, 8.6};
    // A range, as a measurement that an update linearizes.
    auto const sighting = [&](double z) {
        return Emrys::observe(
            Emrys::methods::linearized(),
            ranging,
            Emrys::ValueVector<Range>{z});
    };

    auto filter = Emrys::KalmanFilter{motion, prior};
    auto history = Emrys::GaussianHistory<State>{};
    for (double const z : ranges) {
        history.push(filter.propagateJoint(dt));
        ASSERT_TRUE(filter.update(sighting(z)));
    }
    auto once = history;
    once.smooth(filter.state());

    // snippet: iterated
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
    // end snippet: iterated

    EXPECT_TRUE(converged);
    EXPECT_GT(result->iterations, 1U);
    // The iteration moved the first state from where one pass left it.
    EXPECT_GT(
        (history.front().smoothed.mean() - once.front().smoothed.mean()).norm(),
        1e-6);
}

TEST(PagesSmoothers, Imm) {
    double const dt = timeStep;
    auto const gps = makeGps();
    auto const fixes = makeFixes();
    auto imm = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.05),
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(makeMotion()),
            Emrys::when<Turn>(
                Emrys::ConstantVelocity<Position, Velocity>{4.0})),
        Emrys::HybridParams{
            Emrys::CategoricalParams<Maneuver>::fromWeights(0.9, 0.1),
            makePrior()}};
    double total = 0.0;
    double spread = 0.0;

    // snippet: imm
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
        total += turning;                            // hide
        spread += smoothed.covarianceLower()(0, 0);  // hide
    }
    // end snippet: imm

    ASSERT_EQ(history.size(), 8);
    // The fixes follow the cruise model, so a turn stays improbable.
    EXPECT_GT(total, 0.0);
    EXPECT_LT(total / 8.0, 0.5);
    EXPECT_LT(spread / 8.0, 1.0);
}

TEST(PagesSmoothers, Particles) {
    double const dt = timeStep;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const fixes = makeFixes();
    auto const full = smoothedFixes();
    auto rng = std::mt19937_64{7};
    auto resampling = std::mt19937_64{8};
    auto const prior = makePrior();
    auto const density = prior.toDensity();
    ASSERT_TRUE(density);
    Eigen::Index const count = 4000;
    auto last = Emrys::ValueVector<State>{};

    // snippet: particles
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
        if (lagged) {               // hide
            last = lagged->mean();  // hide
        }  // hide
    }
    // end snippet: particles

    ASSERT_EQ(window.size(), 2);
    auto const expected = std::next(full.begin(), 6);
    EXPECT_LT((last - expected->smoothed.mean()).norm(), 0.3);

    // snippet: backward-simulation
    // The density of the state after a step given the state before it, up
    // to a constant: here the model's own, a Gaussian about the transition.
    // The step holds the noise and the transition it is asked for.
    using enum Emrys::StepCaches;
    auto const caches = Emrys::stepCaches<Noise | Transition>;
    auto const step = Emrys::FixedStepModel{motion, State{}, dt, caches};
    Eigen::LLT<Eigen::Matrix4d> const noise{step.noise()};
    auto const logTransition = [&](auto const & from, auto const & to) {
        Eigen::Vector4d const residual = to - step.transition() * from;
        return -0.5 * noise.matrixL().solve(residual).squaredNorm();
    };
    // 200 trajectories, each drawn backward through every recorded step.
    history
        .smoothByBackwardSimulation(rng, particles.state(), 200, logTransition);
    auto const first = history.front().smoothed.moments();
    // end snippet: backward-simulation

    ASSERT_TRUE(first);
    EXPECT_EQ(history.front().smoothed.size(), 200);
    // The first state, eight steps back, is still near the exact smoother's.
    EXPECT_LT((first->mean() - full.front().smoothed.mean()).norm(), 0.5);
}

TEST(PagesSmoothers, HiddenMarkov) {
    std::vector<Eigen::Index> const umbrellas{1, 1, 0, 1, 1};
    double wet = 0.0;

    // snippet: hidden-markov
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
        if (smoothed) {                       // hide
            wet += smoothed->probability(1);  // hide
        }  // hide
    }
    // The most probable sequence of values, by the Viterbi algorithm: one
    // value for each step, oldest first, and then the filter's last.
    auto const path = Emrys::mostProbableSequence(history, filter.state());
    // end snippet: hidden-markov

    ASSERT_EQ(history.size(), 5);
    ASSERT_EQ(path.values.size(), 6U);
    // Wet on each day with an umbrella but the one without.
    EXPECT_EQ(path.values[1], 1);
    EXPECT_EQ(path.values[2], 1);
    EXPECT_EQ(path.values[3], 0);
    EXPECT_EQ(path.values[4], 1);
    EXPECT_EQ(path.values[5], 1);
    EXPECT_LT(path.logProbability, 0.0);
    EXPECT_GT(wet, 2.0);
}

}  // namespace
