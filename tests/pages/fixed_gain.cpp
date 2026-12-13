// The code that docs/fixed-gain.md shows: tools/page_snippets.py copies each
// region into the page. The steady-state gain's filter is compared with a
// Kalman filter started at the steady state's covariance, whose estimates it
// must give, and the alpha-beta filter's update with the residual it returns.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <functional>
#include <vector>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

auto makeGps() {
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Eigen::Matrix2d::Identity()));
}

std::vector<Eigen::Vector2d> makeFixes() {
    return {{0.6, 0.2}, {1.1, 0.4}, {1.4, 0.8}, {2.1, 0.9}};
}

TEST(PagesFixedGain, TheSteadyStateGainGivesTheSettledKalmanFilter) {
    double const dt = 0.5;
    auto const gps = makeGps();
    auto const fixes = makeFixes();
    Emrys::ValueVector<State> const mean{0.0, 0.0, 1.0, 0.5};

    // snippet: steady-state
    // The models the gain is computed for: a process model over a fixed
    // step, and a linear sensor with additive noise.
    auto const motion =
        Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, dt);
    auto const steady = Emrys::steadyState<State>(motion, gps);
    if (!steady) {
        // SteadyStateError: NotConverged, NotPositiveDefinite, or Unstable
        return;
    }
    auto filter = Emrys::FixedGainFilter{State{}, motion, mean};
    for (auto const & fix : fixes) {
        filter.propagate();
        // The gain and the factorization of its innovation covariance, held
        // by reference rather than copied into each measurement.
        auto const updated = filter.update(
            Emrys::observe(
                std::cref(steady->gain()),
                std::cref(steady->innovationCholesky()),
                gps,
                fix));
        // updated.accepted, updated.residual, and updated.nis
        EXPECT_TRUE(updated.accepted);  // hide
    }
    // The estimate, a vector in the filter's space.
    Emrys::ValueVector<State> const estimate = filter.state();
    // end snippet: steady-state

    // A Kalman filter whose covariance starts at the steady state's after an
    // update stays there, so its estimates are the fixed-gain filter's.
    ASSERT_TRUE(steady.has_value());
    auto kalman = Emrys::KalmanFilter{
        motion,
        Emrys::GaussianParams<State>{mean, steady->updatedCovariance()}};
    for (auto const & fix : fixes) {
        kalman.propagate();
        ASSERT_TRUE(kalman.update(Emrys::observe(gps, fix)).has_value());
    }
    EXPECT_LT((estimate - kalman.state().mean()).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(PagesFixedGain, AGainByHandReturnsTheResidual) {
    double const dt = 0.5;
    auto const gps = makeGps();
    auto const fixes = makeFixes();
    auto const motion =
        Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, dt);
    Emrys::ValueVector<State> const mean{0.0, 0.0, 1.0, 0.5};

    // snippet: gain-by-hand
    // The alpha-beta filter's gain, one matrix for each block it corrects.
    auto const gain = Emrys::alphaBeta<Position, Velocity>(
        Emrys::AlphaBetaCoefficients{.alpha = 0.5, .beta = 0.2},
        dt);
    auto filter = Emrys::FixedGainFilter{State{}, motion, mean};
    for (auto const & fix : fixes) {
        filter.propagate();
        // With no innovation covariance the update returns the residual.
        Eigen::Vector2d const residual =
            filter.update(Emrys::observe(gain, gps, fix));
        EXPECT_TRUE(residual.allFinite());  // hide
    }
    // end snippet: gain-by-hand

    EXPECT_TRUE(filter.state().allFinite());
}

}  // namespace
