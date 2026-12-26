// The code that docs/kalman-forms.md shows: tools/page_snippets.py copies
// each region into the page. Each test runs one form of the Kalman filter
// beside the covariance form on the same fixes and compares the two.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <random>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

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

std::vector<Eigen::Vector2d> makeFixes() {
    return {{0.6, 0.2}, {1.1, 0.4}, {1.4, 0.8}, {2.1, 0.9}};
}

// The covariance form's state after every fix.
auto covarianceForm() {
    auto const gps = makeGps();
    auto filter = Emrys::KalmanFilter{makeMotion(), makePrior()};
    for (auto const & fix : makeFixes()) {
        filter.propagate(0.5);
        EXPECT_TRUE(filter.update(Emrys::observe(gps, fix)));
    }
    return filter.state();
}

TEST(PagesKalmanForms, SquareRoot) {
    double const dt = 0.5;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const prior = makePrior();
    auto const fixes = makeFixes();

    // snippet: square-root
    // The prior's root, the factor S of its covariance S S^T. The
    // conversion fails where the covariance is not positive definite.
    auto const rootPrior = Emrys::toSqrt(prior);
    if (!rootPrior) {
        return;
    }
    auto filter = Emrys::SqrtKalmanFilter{motion, *rootPrior};
    for (auto const & fix : fixes) {
        // Each step of a form returns a std::expected.
        if (!filter.propagate(dt) || !filter.update(Emrys::observe(gps, fix))) {
            break;
        }
    }
    // The state is a mean and a lower triangular root; the covariance is
    // made from the root when asked for.
    Emrys::ValueVector<State> const mean = filter.state().mean();
    Emrys::DifferenceMatrix<State> const root = filter.state().root();
    auto const covariance = filter.state().covariance();
    // end snippet: square-root

    auto const expected = covarianceForm();
    ASSERT_TRUE(covariance);
    EXPECT_TRUE(mean.isApprox(expected.mean(), 1e-10));
    EXPECT_TRUE(root.isLowerTriangular());
    Eigen::Matrix4d const full =
        expected.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(covariance->isApprox(full, 1e-10));
}

TEST(PagesKalmanForms, Information) {
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const prior = makePrior();
    Eigen::Vector2d const first{0.6, 0.2};
    Eigen::Vector2d const second{0.4, 0.3};

    // snippet: information
    // The prior's precision and information vector.
    auto const infoPrior = Emrys::toInfo(prior);
    if (!infoPrior) {
        return;
    }
    auto filter = Emrys::InfoFilter{motion, *infoPrior};
    // Updates add to the precision, so several at one time cost little
    // and their order does not matter.
    if (!filter.update(Emrys::observe(gps, first))
        || !filter.update(Emrys::observe(gps, second))) {
        return;
    }
    Emrys::DifferenceMatrix<State> const precision =
        filter.state().infoMatrix();
    // The mean and the covariance are solved for, and fail while the
    // precision is singular.
    auto const mean = filter.state().mean();
    auto const covariance = filter.state().covariance();
    // end snippet: information

    auto reference = Emrys::KalmanFilter{motion, prior};
    ASSERT_TRUE(reference.update(Emrys::observe(gps, second)));
    ASSERT_TRUE(reference.update(Emrys::observe(gps, first)));
    ASSERT_TRUE(mean);
    ASSERT_TRUE(covariance);
    EXPECT_TRUE(mean->isApprox(reference.state().mean(), 1e-10));
    // Two fixes of unit variance on a prior of variance 10.
    EXPECT_NEAR(precision(0, 0), 2.1, 1e-12);
    EXPECT_NEAR((*covariance)(0, 0), 1.0 / 2.1, 1e-12);
}

TEST(PagesKalmanForms, RaoBlackwellized) {
    double const dt = 0.5;
    Eigen::Index const count = 500;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const prior = makePrior();
    auto const fixes = makeFixes();
    auto rng = std::mt19937_64{3};
    int taken = 0;

    // snippet: rao-blackwellized
    // Each particle holds a position and the root of its velocity's
    // covariance, from the root of the whole state's prior.
    auto const rootPrior = Emrys::toSqrt(prior);
    if (!rootPrior) {
        return;
    }
    auto filter = Emrys::RbParticleFilter{
        motion,
        Emrys::drawParticleGaussian<Position>(*rootPrior, count, rng)};
    for (auto const & fix : fixes) {
        // The propagation returns a std::expected, as a SqrtKalmanFilter's.
        if (!filter.propagate(dt, rng)
            || !filter.update(Emrys::observe(gps, fix))) {
            break;
        }
        ++taken;  // hide
    }
    // end snippet: rao-blackwellized

    EXPECT_EQ(taken, 4);
    auto const density = filter.state().toDensity();
    ASSERT_TRUE(density);
    // The filter approximates the Kalman filter, by draws that differ
    // between standard libraries, so the bound is wide.
    auto const expected = covarianceForm();
    EXPECT_LT((density->moments().mean() - expected.mean()).norm(), 0.6);
}

TEST(PagesKalmanForms, NoPrior) {
    double const dt = 0.5;
    auto const motion = makeMotion();
    auto const gps = makeGps();
    auto const fixes = makeFixes();
    int determinedAfter = 0;
    int taken = 0;

    // snippet: no-prior
    // Nothing is known of the state: a zero root of the precision.
    auto filter =
        Emrys::SqrtInfoFilter{motion, Emrys::SqrtInfoGaussianParams<State>{}};
    for (auto const & fix : fixes) {
        if (!filter.propagate(dt) || !filter.update(Emrys::observe(gps, fix))) {
            break;
        }
        // The state has a mean once the fixes determine every direction of
        // it: here after the second, which gives the velocity.
        bool const determined = filter.state().mean().has_value();
        ++taken;                                   // hide
        if (determined && determinedAfter == 0) {  // hide
            determinedAfter = taken;               // hide
        }  // hide
    }
    // The covariance form of the state, for what the information forms
    // lack: a smoother, a mixture's components, or sigma-point steps.
    auto const gaussian = Emrys::toGaussian(filter.state());
    if (!gaussian) {
        return;
    }
    auto next = Emrys::KalmanFilter{motion, *gaussian};
    // end snippet: no-prior

    EXPECT_EQ(taken, 4);
    EXPECT_EQ(determinedAfter, 2);
    // A covariance-form filter from a prior a million times wider than the
    // fixes reaches nearly the same state.
    auto wide = Emrys::KalmanFilter{
        motion,
        Emrys::GaussianParams<State>{
            Emrys::ValueVector<State>{0.0, 0.0, 0.0, 0.0},
            1e6 * Emrys::DifferenceMatrix<State>::Identity()}};
    for (auto const & fix : fixes) {
        wide.propagate(dt);
        ASSERT_TRUE(wide.update(Emrys::observe(gps, fix)));
    }
    EXPECT_TRUE(next.state().mean().isApprox(wide.state().mean(), 1e-4));
    EXPECT_LT(next.state().covarianceLower()(0, 0), 1.0);
}

}  // namespace
