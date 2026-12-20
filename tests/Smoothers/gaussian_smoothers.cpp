// The fixed-point, two-filter, and iterated smoothers of the Kalman family ([smoothing],
// [linearization-reference]). The fixed-point smoother's estimate of one past state is the
// fixed-interval smoother's over the steps so far, at every step and under any propagation method; the
// two-filter smoother, a backward InfoFilter whose information backwardInfoStep() carries through
// each recorded joint, gives the Rauch-Tung-Striebel estimates on an affine model and passes a
// backward update's error out; and smoothIterated() is the Rauch-Tung-Striebel smoother after one
// pass on an affine model, and under Linearized on range and bearing reaches a trajectory at which
// the gradient of the batch posterior, written in plain Eigen, vanishes, as Gauss-Newton's fixed
// point must, while under cubature it converges too. Headers: Smoothers/FixedPointSmoother.h,
// Smoothers/GaussianHistory.h, Smoothers/IteratedSmoother.h.

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Smoothers/FixedPointSmoother.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Smoothers/IteratedSmoother.h>
#include <EmrysFilter/Smoothers/Lag.h>

#include <gtest/gtest.h>

#include <Eigen/Cholesky>

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <iterator>
#include <numbers>
#include <optional>
#include <vector>

#include "Models/iterated_problem.h"

using Emrys::FixedPointSmoother;
using Emrys::GaussianError;
using Emrys::GaussianHistory;
using Emrys::InfoFilter;
using Emrys::InfoGaussianParams;
using Emrys::KalmanFilter;

namespace methods = Emrys::methods;

namespace
{

using namespace EmrysTest::IteratedProblem;

constexpr int stepCount = 8;

// The prior covariance of x_0 for the range-and-bearing runs, wide enough that the first
// linearization is far from the mode.
GaussianParams<State>
makeRangeBearingInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 2.0, 2.0, 0.5, 0.5;
    return {State{}, Vector4{3.6, 0.6, 1.0, 0.5}, cov};
}

// The transition matrix of the constant-velocity model over one step.
Matrix4
transitionMatrix()
{
    Matrix4 f = Matrix4::Identity();
    f.block<2, 2>(0, 2) = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

// The mean of the state at step k.
Vector4
stacked(std::vector<GaussianParams<State>> const & states, int k)
{
    return states[std::size_t(k)].mean();
}

// The smoothed estimates of a history and its latest state, oldest first.
template <typename History>
std::vector<GaussianParams<State>>
smoothedOf(History const & history, GaussianParams<State> const & latest)
{
    auto result = std::vector<GaussianParams<State>>{};
    for (auto const & step : history)
    {
        result.push_back(step.smoothed);
    }
    result.push_back(latest);
    return result;
}

// The gradient of the batch negative log-posterior of the trajectory x_0 ... x_N, the prior on x_0,
// each step x_{k+1} - F x_k ~ N(0, Q), and each range and bearing h(x_k) + v ~ N(z_k, R), at the
// means of states, by hand in plain Eigen.
Eigen::VectorXd
batchGradient(std::vector<GaussianParams<State>> const & states)
{
    int const n = int(states.size());
    auto gradient = Eigen::VectorXd{Eigen::VectorXd::Zero(4 * n)};
    GaussianParams<State> const initial = makeRangeBearingInitial();
    Matrix4 const p0Inverse = initial.covarianceLower().inverse();
    gradient.head<4>() += p0Inverse * (stacked(states, 0) - initial.mean());
    Matrix4 const qInverse =
        Emrys::FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}
            .noise()
            .inverse();
    for (int k = 0; k + 1 < n; ++k)
    {
        Vector4 const residual = stacked(states, k + 1) - transitionMatrix() * stacked(states, k);
        gradient.segment<4>(4 * (k + 1)) += qInverse * residual;
        gradient.segment<4>(4 * k) -= transitionMatrix().transpose() * qInverse * residual;
    }
    Matrix2 const rInverse = rangeBearingNoise.inverse();
    for (int k = 0; k < n; ++k)
    {
        auto const [predicted, h] = rangeBearingOf(stacked(states, k));
        Eigen::Vector2d residual = rangeBearingAt(k) - predicted;
        residual(1) = std::remainder(residual(1), 2.0 * std::numbers::pi);
        gradient.segment<4>(4 * k) -= h.transpose() * rInverse * residual;
    }
    return gradient;
}

// Runs a range-and-bearing filter by method over steps 0 to stepCount into history, linearized
// about about(k) where about is given, and returns the latest state.
template <typename Method, typename History, typename About>
GaussianParams<State>
rangeBearingPass(Method const & method, History & history, About const & about)
{
    auto filter = KalmanFilter{makeModel(), makeRangeBearingInitial(), method};
    EXPECT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(0), method), about(0)));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.propagateJoint(timeStep, about(k - 1)));
        EXPECT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(k), method), about(k)));
    }
    return filter.state();
}

template <typename Method, typename History>
GaussianParams<State>
rangeBearingPass(Method const & method, History & history)
{
    auto filter = KalmanFilter{makeModel(), makeRangeBearingInitial(), method};
    EXPECT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(0), method)));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        EXPECT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(k), method)));
    }
    return filter.state();
}

void
expectNear(GaussianParams<State> const & actual, GaussianParams<State> const & expected, double tolerance, int k)
{
    EXPECT_LT((actual.mean() - expected.mean()).norm(), tolerance) << "step " << k;
    EXPECT_LT((actual.covarianceLower() - expected.covarianceLower()).norm(), tolerance) << "step " << k;
}

}  // namespace

// For each fixed step j, a fixed-point smoother made from the filter's state before the update at
// j gives that update's posterior, and after every later step gives the estimate of x_j that the
// fixed-interval smoother over the steps so far gives, to rounding: the gains depend on the filtering
// results alone (Särkkä 2013, Algorithm 10.6). The run mixes range-and-bearing updates under
// Linearized with Unscented propagations, so it holds for a nonlinear measurement and any method.
TEST(FixedPointSmoother, EqualsTheFixedIntervalSmootherAtEveryStep)
{
    auto const unscented = methods::unscented();
    for (int j = 0; j <= 4; j += 2)
    {
        auto filter = KalmanFilter{makeModel(), makeRangeBearingInitial(), unscented};
        auto history = GaussianHistory<State>{};
        for (int k = 0; k < j; ++k)
        {
            ASSERT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(k), methods::linearized())));
            history.push(filter.propagateJoint(timeStep));
        }
        GaussianParams<State> const before = filter.state();
        auto point = FixedPointSmoother{before};
        ASSERT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(j), methods::linearized())));
        expectNear(point.smoothed(filter.state()), filter.state(), 1e-14, j);
        for (int k = j + 1; k <= stepCount; ++k)
        {
            auto const joint = filter.propagateJoint(timeStep);
            history.push(joint);
            point.push(joint);
            ASSERT_TRUE(filter.update(makeRangeBearing(rangeBearingAt(k), methods::linearized())));
            auto smoothedHistory = history;
            smoothedHistory.smooth(filter.state());
            auto const expected = std::next(smoothedHistory.begin(), j)->smoothed;
            expectNear(point.smoothed(filter.state()), expected, 1e-10, k);
        }
        EXPECT_EQ(point.steps(), stepCount - j);
        EXPECT_EQ(point.fixed().mean(), before.mean());
    }
}

// The two-filter smoother over a forward Kalman pass and a backward InfoFilter that takes the same
// position fixes, two at one time, gives the Rauch-Tung-Striebel estimates on this affine model to
// rounding; the backward filter starts with no information, so its first updates are taken at its
// reference.
TEST(TwoFilterSmoother, EqualsRauchTungStriebelOnAnAffineModel)
{
    auto const fixes = [](int k) {
        return std::array<Eigen::Vector2d, 2>{fixAt(k), fixAt(k) + Eigen::Vector2d{0.3, -0.2}};
    };
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto history = GaussianHistory<State>{};
    auto const take = [&](int k) {
        for (auto const & z : fixes(k))
        {
            ASSERT_TRUE(filter.update(makeFix(z)));
        }
    };
    take(0);
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        take(k);
    }
    auto rts = history;
    rts.smooth(filter.state());

    auto backward = InfoFilter{makeModel(), InfoGaussianParams<State>{}};
    auto calls = std::vector<Eigen::Index>{};
    auto const smoothed = history.smoothByTwoFilters(
        filter.state(),
        backward,
        [&](auto & b, Eigen::Index k) -> std::expected<void, GaussianError> {
            calls.push_back(k);
            for (auto const & z : fixes(int(k)))
            {
                if (auto const updated = b.update(makeFix(z)); !updated)
                {
                    return std::unexpected{updated.error()};
                }
            }
            return {};
        }
    );
    ASSERT_TRUE(smoothed);
    ASSERT_EQ(calls.size(), std::size_t(stepCount));
    EXPECT_EQ(calls.front(), stepCount);
    EXPECT_EQ(calls.back(), 1);
    auto expected = rts.begin();
    int k = 0;
    for (auto const & step : history)
    {
        expectNear(step.smoothed, expected->smoothed, 1e-9, k);
        ++expected;
        ++k;
    }
}

// The backward step with no information gives none, and with information only on the position it
// carries it to the velocity through the transition; a backward update that fails stops the pass
// with its error, the steps it had not reached left as they were, and so does a step whose filtered
// estimate has no information form.
TEST(TwoFilterSmoother, StepsNoInformationAndPassesAnErrorOut)
{
    auto const joint = Emrys::propagateJoint(methods::linearized(), makeInitial(), makeModel(), timeStep);
    auto const none = Emrys::backwardInfoStep(
        joint,
        InfoGaussianParams<State>{State{}, joint.propagated.mean(), Matrix4::Zero(), Vector4::Zero()}
    );
    EXPECT_EQ(none.infoMatrix(), Matrix4::Zero());
    EXPECT_EQ(none.infoVector(), Vector4::Zero());
    EXPECT_EQ(none.reference(), joint.filtered.mean());
    Matrix4 positionOnly = Matrix4::Zero();
    positionOnly.topLeftCorner<2, 2>() = fixNoise.inverse();
    auto const carried = Emrys::backwardInfoStep(
        joint,
        InfoGaussianParams<State>{State{}, joint.propagated.mean(), positionOnly, Vector4::Zero()}
    );
    Matrix4 const carriedInfo = carried.infoMatrix();
    EXPECT_GT(carriedInfo.bottomRightCorner(2, 2).trace(), 0.0);

    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto history = GaussianHistory<State>{};
    ASSERT_TRUE(filter.update(makeFix(fixAt(0))));
    for (int k = 1; k <= 4; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        ASSERT_TRUE(filter.update(makeFix(fixAt(k))));
    }
    auto backward = InfoFilter{makeModel(), InfoGaussianParams<State>{}};
    auto const failed = history.smoothByTwoFilters(filter.state(), backward, [&](auto &, Eigen::Index k) {
        return k == 2 ? std::expected<void, GaussianError>{std::unexpected{GaussianError::NotPositiveDefinite}}
                      : std::expected<void, GaussianError>{};
    });
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error(), GaussianError::NotPositiveDefinite);
    EXPECT_EQ(history.front().smoothed.mean(), history.front().joint.filtered.mean());

    // A fold that fails at the latest state stops the pass before its first step.
    auto const atLatest = history.smoothByTwoFilters(filter.state(), backward, [&](auto &, Eigen::Index k) {
        return k == 4 ? std::expected<void, GaussianError>{std::unexpected{GaussianError::Singular}}
                      : std::expected<void, GaussianError>{};
    });
    ASSERT_FALSE(atLatest);
    EXPECT_EQ(atLatest.error(), GaussianError::Singular);

    // A step whose filtered estimate has no covariance has no information form to combine.
    auto certain = GaussianHistory<State>{};
    auto const exact = GaussianParams<State>{State{}, makeInitial().mean(), Matrix4::Zero()};
    certain.push(Emrys::propagateJoint(methods::linearized(), exact, makeModel(), timeStep));
    auto const unsmoothed = certain.smoothByTwoFilters(filter.state(), backward, [](auto &, Eigen::Index) {});
    EXPECT_FALSE(unsmoothed);
}

// On an affine model one more pass linearized about the smoothed estimates is the same pass, so the
// iteration stops after it, converged, with the Rauch-Tung-Striebel estimates to rounding.
TEST(IteratedSmoother, OnePassOnAnAffineModelIsRauchTungStriebel)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto history = GaussianHistory<State>{};
    ASSERT_TRUE(filter.update(makeFix(fixAt(0))));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.propagateJoint(timeStep));
        ASSERT_TRUE(filter.update(makeFix(fixAt(k))));
    }
    auto rts = history;
    rts.smooth(filter.state());
    auto const result = Emrys::smoothIterated(history, filter.state(), [](auto & next, auto const & about) {
        auto pass = KalmanFilter{makeModel(), makeInitial()};
        EXPECT_TRUE(pass.update(makeFix(fixAt(0)), about(0)));
        for (int k = 1; k <= stepCount; ++k)
        {
            next.push(pass.propagateJoint(timeStep, about(k - 1)));
            EXPECT_TRUE(pass.update(makeFix(fixAt(k)), about(k)));
        }
        return pass.state();
    });
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->converged);
    EXPECT_EQ(result->iterations, 1U);
    expectNear(result->latest, filter.state(), 1e-10, stepCount);
    auto expected = rts.begin();
    int k = 0;
    for (auto const & step : history)
    {
        expectNear(step.smoothed, expected->smoothed, 1e-10, k);
        ++expected;
        ++k;
    }
}

// Under Linearized on range and bearing the iteration is Gauss-Newton on the trajectory's posterior
// (Bell 1994): it converges to a trajectory at which the gradient of the batch negative
// log-posterior, by hand, vanishes to rounding, where the extended smoother's first pass leaves it
// far from zero.
TEST(IteratedSmoother, GaussNewtonReachesAStationaryPointOfTheBatchPosterior)
{
    auto history = GaussianHistory<State>{};
    GaussianParams<State> const first = rangeBearingPass(methods::linearized(), history);
    auto once = history;
    once.smooth(first);
    double const before = batchGradient(smoothedOf(once, first)).norm();
    auto const result = Emrys::smoothIterated(
        history,
        first,
        [](auto & next, auto const & about) {
            return rangeBearingPass(methods::linearized(), next, about);
        },
        {.tolerance = 1e-10, .maxIterations = 30}
    );
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->converged);
    EXPECT_GT(result->iterations, 1U);
    double const after = batchGradient(smoothedOf(history, result->latest)).norm();
    EXPECT_GT(before, 1e-2);
    EXPECT_LT(after, 1e-7);
}

// A history with a lag records the passes again with that lag, and a run stopped by maxIterations
// before the tolerance says it did not converge: one Gauss-Newton pass leaves the smoothed means
// moving, as above.
TEST(IteratedSmoother, KeepsTheLagAndSaysWhenItStoppedShort)
{
    auto history = GaussianHistory<State>{Emrys::Lag{1000}};
    GaussianParams<State> const first = rangeBearingPass(methods::linearized(), history);
    auto const recorded = history.size();
    auto const result = Emrys::smoothIterated(
        history,
        first,
        [](auto & next, auto const & about) {
            return rangeBearingPass(methods::linearized(), next, about);
        },
        {.tolerance = 1e-10, .maxIterations = 1}
    );
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->converged);
    EXPECT_EQ(result->iterations, 1U);
    EXPECT_EQ(history.lag(), std::optional<Eigen::Index>{1000});
    EXPECT_EQ(history.size(), recorded);
}

// Under cubature each pass takes the statistical linear regressions over the smoothed Gaussians,
// the iterated posterior linearization smoother (García-Fernández, Svensson, and Särkkä 2017); on
// range and bearing it converges, near the Gauss-Newton trajectory; a pass that fails stops the
// iteration with its error.
TEST(IteratedSmoother, PosteriorLinearizationConvergesAndAFailedPassStopsIt)
{
    auto const cubature = methods::cubature();
    auto history = GaussianHistory<State>{};
    GaussianParams<State> const first = rangeBearingPass(cubature, history);
    auto const result = Emrys::smoothIterated(history, first, [&](auto & next, auto const & about) {
        return rangeBearingPass(cubature, next, about);
    });
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->converged);
    EXPECT_GT(result->iterations, 1U);
    EXPECT_LE(result->iterations, 10U);
    EXPECT_LT(batchGradient(smoothedOf(history, result->latest)).norm(), 1.0);

    auto const failed = Emrys::smoothIterated(history, result->latest, [](auto &, auto const &) {
        return std::expected<GaussianParams<State>, GaussianError>{std::unexpected{GaussianError::Singular}};
    });
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error(), GaussianError::Singular);
}
