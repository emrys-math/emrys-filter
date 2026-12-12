// The code that docs/multiple-models.md shows: tools/page_snippets.py copies
// each region into the page. The target is that of examples/imm.cpp; here it
// cruises, turns, and cruises again on a set path, so that each test knows
// which mode is the true one at each step.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <random>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

// snippet: modes
// The values of the mode are types: Cruising is value 0, Maneuvering 1.
struct Cruising {};
struct Maneuvering {};
struct Maneuver : Emrys::Named<Cruising, Maneuvering> {};
// end snippet: modes

// snippet: sensor-modes
struct Inlier {};
struct Outlier {};
struct Sensor : Emrys::Named<Inlier, Outlier> {};
// A mode of the filter is a maneuver and a sensor state: four values.
using Mode = Emrys::DiscreteProduct<Maneuver, Sensor>;
// end snippet: sensor-modes

auto makeGps() {
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity()));
}

auto makePrior() {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 10.0, 0.0},
        Emrys::DifferenceVector<State>{10.0, 10.0, 4.0, 4.0}.asDiagonal()};
}

// The target's positions a second apart: it cruises along x for 15 s, turns
// with an acceleration of 3 m/s^2 across its path for 8 s, and cruises on.
std::vector<Eigen::Vector2d> makePath() {
    auto path = std::vector<Eigen::Vector2d>{};
    Eigen::Vector2d position{0.0, 0.0};
    Eigen::Vector2d velocity{10.0, 0.0};
    for (int k = 0; k < 35; ++k) {
        Eigen::Vector2d const acceleration{0.0, k >= 15 && k < 23 ? 3.0 : 0.0};
        position += velocity + 0.5 * acceleration;
        velocity += acceleration;
        path.push_back(position);
    }
    return path;
}

TEST(PagesMultipleModels, Imm) {
    double const dt = 1.0;
    auto const gps = makeGps();
    auto const prior = makePrior();
    auto const path = makePath();
    auto probability = std::vector<double>{};
    double farthest = 0.0;

    // snippet: chain
    // Entry (i, j) is the rate, per second, of leaving mode i for mode j: a
    // cruise lasts 33 s on average and a maneuver 10 s. The diagonal is not
    // read.
    auto const chain = Emrys::ContinuousTimeMarkovChain<Maneuver>::create(
        Eigen::Matrix2d{{0.0, 0.03}, {0.1, 0.0}});
    if (!chain) {
        return;  // a rate was negative or not finite
    }
    // end snippet: chain

    // snippet: imm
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
    // end snippet: imm

    for (auto const & z : path) {
        // snippet: imm-step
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
        // end snippet: imm-step
        probability.push_back(maneuvering);
        farthest = std::max(farthest, (estimate.mean().head<2>() - z).norm());
        EXPECT_TRUE(given.mean().allFinite());
    }

    ASSERT_EQ(probability.size(), 35U);
    // Cruising before the turn, maneuvering in it, and cruising again.
    EXPECT_LT(probability[13], 0.2);
    EXPECT_GT(probability[19], 0.8);
    EXPECT_LT(probability[34], 0.2);
    EXPECT_LT(farthest, 3.0);
}

TEST(PagesMultipleModels, Simulate) {
    double const dt = 1.0;
    auto const chain = Emrys::ContinuousTimeMarkovChain<Maneuver>::create(
        Eigen::Matrix2d{{0.0, 0.03}, {0.1, 0.0}});
    ASSERT_TRUE(chain);
    auto const motion = Emrys::byMode<Maneuver>(
        Emrys::when<Cruising>(
            Emrys::ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(
            Emrys::ConstantVelocity<Position, Velocity>{4.0}));
    auto rng = std::mt19937_64{7};
    Emrys::ValueVector<State> truth{0.0, 0.0, 10.0, 0.0};
    Eigen::Index mode = 0;
    int maneuvers = 0;

    // snippet: simulate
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
            mode == Emrys::valueOf<Maneuver, Maneuvering>() ? 1 : 0;  // hide
    }
    // end snippet: simulate

    EXPECT_NEAR(stays, 0.97, 0.005);
    // The chain is in a maneuver 0.03 / 0.13 of the time in the long run.
    EXPECT_GT(maneuvers, 10);
    EXPECT_LT(maneuvers, 100);
    EXPECT_TRUE(truth.allFinite());
}

TEST(PagesMultipleModels, Amm) {
    double const dt = 1.0;
    auto const gps = makeGps();
    auto const prior = makePrior();
    auto const path = makePath();
    auto const motion = Emrys::byMode<Maneuver>(
        Emrys::when<Cruising>(
            Emrys::ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(
            Emrys::ConstantVelocity<Position, Velocity>{4.0}));
    double cruising = 0.0;

    // snippet: amm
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
    // end snippet: amm

    ASSERT_TRUE(modes);
    cruising = modes->probability<Cruising>();
    // Twelve fixes of a straight path favor the model that cruises.
    EXPECT_GT(cruising, 0.9);
    EXPECT_LE(cruising, 1.0 - 1e-3 + 1e-12);
}

TEST(PagesMultipleModels, TwoAxes) {
    double const dt = 1.0;
    auto const prior = makePrior();
    auto path = makePath();
    // The tenth fix is 60 m off.
    path[9] += Eigen::Vector2d{60.0, -60.0};
    auto const motion = Emrys::byMode<Maneuver>(
        Emrys::when<Cruising>(
            Emrys::ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(
            Emrys::ConstantVelocity<Position, Velocity>{4.0}));
    auto const maneuverChain =
        Emrys::ContinuousTimeMarkovChain<Maneuver>::create(
            Eigen::Matrix2d{{0.0, 0.03}, {0.1, 0.0}});
    ASSERT_TRUE(maneuverChain);
    auto const inlier = Emrys::GaussianParams<Emrys::Linear<2>>{
        Eigen::Vector2d::Zero(),
        Eigen::Matrix2d::Identity()};
    auto const outlier = Emrys::GaussianParams<Emrys::Linear<2>>{
        Eigen::Vector2d::Zero(),
        2500.0 * Eigen::Matrix2d::Identity()};
    auto outlying = std::vector<double>{};
    double farthest = 0.0;

    // snippet: two-axes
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
    // maneuver's: each names the axis it depends on.
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(
            Emrys::byMode<Sensor>(
                Emrys::when<Inlier>(inlier).weight(0.95),
                Emrys::when<Outlier>(outlier).weight(0.05))));
    auto filter = Emrys::ImmFilter{
        chain,
        motion,
        Emrys::HybridParams{
            Emrys::CategoricalParams<Mode>::fromWeights(0.85, 0.05, 0.08, 0.02),
            prior}};
    // end snippet: two-axes

    for (auto const & z : path) {
        filter.propagate(dt);
        ASSERT_TRUE(filter.update(Emrys::observe(gps, z)));
        // snippet: two-axes-read
        // The probability of one axis's value is summed over the other's.
        auto const sensor = filter.state().modes().marginal<Sensor>();
        auto const sensorDensity = sensor.toDensity();
        if (!sensorDensity) {
            break;
        }
        double const outlierNow = sensorDensity->probability<Outlier>();
        // end snippet: two-axes-read
        outlying.push_back(outlierNow);
        auto const density = filter.state().toDensity();
        ASSERT_TRUE(density);
        if (outlying.size() > 3) {
            farthest = std::max(
                farthest,
                (density->collapsed().mean().head<2>()
                 - makePath()[outlying.size() - 1])
                    .norm());
        }
    }

    ASSERT_EQ(outlying.size(), 35U);
    // The fix that is off is taken as an outlier, and the estimate stays on
    // the path.
    EXPECT_GT(outlying[9], 0.9);
    EXPECT_LT(outlying[5], 0.2);
    EXPECT_LT(farthest, 6.0);
}

}  // namespace
