// The code that docs/checking.md and docs/trust.md show: tools/page_snippets.py
// copies each region into its page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <utility>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Range : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity>;

auto makeMotion() {
    return Emrys::ConstantVelocity<Position, Velocity>{0.1};
}

auto makeGps() {
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d{{0.25, 0.0}, {0.0, 0.25}}));
}

auto makeRange() {
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(
            Emrys::on<Range>(Eigen::Matrix<double, 1, 1>{{0.25}})));
}

auto makePrior(double x, double y) {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{x, y, 1.0, 0.5},
        Emrys::DifferenceVector<State>{4.0, 4.0, 1.0, 1.0}.asDiagonal()};
}

TEST(PagesChecking, SimulateDrawsTheTruthAndItsMeasurement) {
    auto const motion = makeMotion();
    auto const gps = makeGps();
    double const dt = 0.5;
    auto rng = std::mt19937_64{7};
    Emrys::ValueVector<State> truth{3.0, 4.0, 1.0, 0.5};

    // snippet: simulate
    truth = Emrys::simulate<State>(truth, motion, dt, rng);
    auto const z = Emrys::simulate<State>(truth, gps, rng);
    // end snippet: simulate

    EXPECT_NEAR(truth(0), 3.5, 2.0);
    EXPECT_NEAR(z(0), truth(0), 3.0);
    EXPECT_NEAR(z(1), truth(1), 3.0);
}

TEST(PagesChecking, TheLineageCarriesAStatisticThroughAMerge) {
    auto const motion = makeMotion();
    auto const gps = makeGps();
    double const dt = 0.5;
    auto mixture = Emrys::GaussianMixtureParams<State>{};
    mixture.add(std::log(0.5), makePrior(3.0, 4.0));
    mixture.add(std::log(0.3), makePrior(3.5, 4.5));
    mixture.add(std::log(0.2), makePrior(-3.0, 4.0));
    auto filter = Emrys::GaussianMixtureFilter{motion, mixture};
    auto const fixes = std::vector<Emrys::ValueVector<Position>>{
        Emrys::ValueVector<Position>{3.4, 4.3},
        Emrys::ValueVector<Position>{4.1, 4.4},
        Emrys::ValueVector<Position>{4.4, 4.8}};
    int steps = 0;

    // snippet: lineage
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
        ++steps;  // hide
    }
    // end snippet: lineage

    EXPECT_EQ(steps, 3);
    ASSERT_EQ(running.size(), 2);
    // The far component's fixes are less likely than the near ones', at every
    // step, so its sum is the larger.
    EXPECT_GT(running.minCoeff(), 0.0);
    EXPECT_GT(running.maxCoeff(), 10.0 * running.minCoeff());
}

TEST(PagesChecking, TheBoundRunsAlongTheSimulatedTruths) {
    auto const motion = makeMotion();
    auto const range = makeRange();
    auto const initial = makePrior(3.0, 4.0);
    double const dt = 0.5;
    int const steps = 5;
    int taken = 0;

    // snippet: cramer-rao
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
        ++taken;  // hide
    }
    // No filter's mean squared error is below it.
    auto const floor = bound.covariance().value();
    // end snippet: cramer-rao

    EXPECT_EQ(taken, steps);
    // A range gives the position along one direction at each truth, so the
    // bound on the position falls below the prior's variance and stays
    // positive.
    EXPECT_GT(floor(0, 0), 0.0);
    EXPECT_LT(floor(0, 0), 4.0);
    EXPECT_TRUE(floor.isApprox(floor.transpose(), 1e-12));
}

// Whether the particles' skewness and kurtosis are near a Gaussian's.
template <typename Filter>
bool shapeIsNearGaussian(Filter const & filter) {
    // snippet: mardia
    auto const shape = Emrys::mardia(filter.state());
    double const d = double(filter.state().differenceDimension());
    bool const nearGaussian =
        shape && shape->skewness < 0.1 * d * d
        && std::abs(shape->kurtosis / (d * (d + 2)) - 1) < 0.2;
    // end snippet: mardia
    return nearGaussian;
}

TEST(PagesTrust, MardiaTellsABentCloudFromAGaussianOne) {
    auto rng = std::mt19937_64{5};
    auto const prior = Emrys::GaussianParams<State>{
        Eigen::Vector4d{0.0, 0.0, 1.0, 0.5},
        Eigen::Matrix4d{Eigen::Matrix4d::Identity()}};
    auto const particles = Emrys::ParticleSet<State>{
        Emrys::drawSamples(prior.toDensity().value(), 20000, rng)};
    EXPECT_TRUE(
        shapeIsNearGaussian(Emrys::ParticleFilter{makeMotion(), particles}));
    Eigen::MatrixXd bent = particles.states();
    bent.row(1).array() += bent.row(0).array().square();
    EXPECT_FALSE(shapeIsNearGaussian(
        Emrys::ParticleFilter{
            makeMotion(),
            Emrys::ParticleSet<State>{State{}, bent}}));
}

struct Cruise {};
struct Maneuvering {};
struct Maneuver : Emrys::Named<Cruise, Maneuvering> {};

// Whether the bracket says the filter's posterior is near one Gaussian, and
// whether it says it is far from one.
template <typename Filter>
std::pair<bool, bool> trust(Filter const & filter) {
    auto result = std::pair{false, false};
    // snippet: collapse-bounds
    auto const density = filter.state().toDensity();
    if (density) {
        auto const bounds = Emrys::kullbackLeiblerCollapseBounds(*density);
        bool const nearGaussian = bounds.upper < 0.1;
        bool const farFromGaussian = bounds.lower > 0.1;
        result = {nearGaussian, farFromGaussian};  // hide
    }
    // end snippet: collapse-bounds
    return result;
}

auto makeImms(
    std::vector<std::pair<double, Emrys::ValueVector<State>>> const &
        components) {
    using Hybrid = Emrys::HybridGaussian<State, Maneuver>;
    auto mixture = Emrys::MixtureParams<Hybrid>{State{}};
    for (auto const & [weight, mean] : components) {
        mixture.add(
            std::log(weight),
            Emrys::HybridGaussianParams<State, Maneuver>{
                Emrys::CategoricalParams<Maneuver>{},
                Emrys::GaussianParams<State>{
                    State{},
                    mean,
                    Eigen::Matrix4d{Eigen::Matrix4d::Identity()}}});
    }
    return Emrys::MixtureFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.05),
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(
                Emrys::ConstantVelocity<Position, Velocity>{0.01}),
            Emrys::when<Maneuvering>(
                Emrys::ConstantVelocity<Position, Velocity>{4.0})),
        mixture};
}

TEST(PagesTrust, TheBracketTakesAMixtureOfImms) {
    using Mean = Emrys::ValueVector<State>;
    // One component whose modes hold the same Gaussian is its own collapse.
    auto const one = makeImms({{1.0, Mean{0.0, 0.0, 1.0, 0.5}}});
    EXPECT_EQ(trust(one), (std::pair{true, false}));
    // Two components far apart are far from their collapse.
    auto const two = makeImms(
        {{0.5, Mean{0.0, 0.0, 1.0, 0.5}}, {0.5, Mean{200.0, 200.0, 1.0, 0.5}}});
    EXPECT_EQ(trust(two), (std::pair{false, true}));
}

}  // namespace
