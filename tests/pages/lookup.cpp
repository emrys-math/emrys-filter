// The pairs of docs/lookup.md that no other test or example compiles: a call
// given a piece that the page says it takes. tools/lookup_tables.py finds each
// pair of the page's first table in the compiled code, here or elsewhere, and
// names this file when it finds none. No page shows this code.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

struct Cruise {};
struct Turn {};
struct Climb {};
struct Maneuver : Emrys::Named<Cruise, Turn, Climb> {};

auto makePrior() {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
}

// byMode() takes otherwise(): the part for every value that no when() names.
TEST(PagesLookup, OtherwiseServesTheValuesNoWhenNames) {
    double const dt = 0.5;
    auto const quiet = Emrys::ConstantVelocity<Position, Velocity>{0.01};
    auto const agile = Emrys::ConstantVelocity<Position, Velocity>{4.0};
    auto const chain =
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.05);
    auto const prior = Emrys::HybridParams{
        Emrys::CategoricalParams<Maneuver>::fromWeights(0.5, 0.3, 0.2),
        makePrior()};

    auto others = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(quiet),
            Emrys::otherwise(agile)),
        prior};
    auto named = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(quiet),
            Emrys::when<Turn>(agile),
            Emrys::when<Climb>(agile)),
        prior};
    others.propagate(dt);
    named.propagate(dt);

    auto const othersDensity = others.state().toDensity();
    auto const namedDensity = named.state().toDensity();
    ASSERT_TRUE(othersDensity);
    ASSERT_TRUE(namedDensity);
    auto const a = othersDensity->collapsed();
    auto const b = namedDensity->collapsed();
    EXPECT_EQ(a.mean(), b.mean());
    EXPECT_EQ(a.covarianceLower(), b.covarianceLower());
    // The agile modes widened the collapsed velocity beyond the quiet model's.
    EXPECT_GT(a.covarianceLower()(2, 2), 1.0 + 0.01 * dt + 0.1);
}

// observe() takes a repair of the innovation covariance, from roots.
TEST(PagesLookup, ObserveTakesARepair) {
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity()));
    Eigen::Vector2d const z{0.6, 0.2};
    auto filter = Emrys::KalmanFilter{
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        makePrior()};
    auto plain = filter;

    auto const repaired = filter.update(
        Emrys::observe(
            Emrys::methods::linearized(),
            gps,
            z,
            Emrys::roots::ridge()));
    auto const updated = plain.update(Emrys::observe(gps, z));

    ASSERT_TRUE(repaired);
    ASSERT_TRUE(updated);
    EXPECT_TRUE(repaired->accepted);
    // The innovation covariance is positive definite, so nothing is repaired.
    EXPECT_EQ(filter.state().mean(), plain.state().mean());
}

// observe() takes the reference a measurement is linearized about, as
// update() does for one update.
TEST(PagesLookup, ObserveTakesAReference) {
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity()));
    Eigen::Vector2d const z{0.6, 0.2};
    auto const reference = makePrior();
    auto filter = Emrys::KalmanFilter{
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        makePrior()};
    auto atTheUpdate = filter;

    auto const observed = filter.update(
        Emrys::observe(
            Emrys::methods::linearized(),
            gps,
            z,
            Emrys::linearizedAbout(reference)));
    auto const updated = atTheUpdate.update(
        Emrys::observe(gps, z),
        Emrys::linearizedAbout(reference));

    ASSERT_TRUE(observed);
    ASSERT_TRUE(updated);
    EXPECT_EQ(filter.state().mean(), atTheUpdate.state().mean());
    EXPECT_EQ(
        filter.state().covarianceLower(),
        atTheUpdate.state().covarianceLower());
}

// mEstimator() takes the method it repeats after its loss.
TEST(PagesLookup, AnMEstimatorTakesAMethod) {
    auto const robust = Emrys::methods::mEstimator(
        Emrys::losses::huber(),
        Emrys::methods::cubature());
    EXPECT_EQ(robust.loss.threshold(), Emrys::losses::huber().threshold());
}

}  // namespace
