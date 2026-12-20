// linearizedAbout() of Models/Transform.h: a transform, a propagation (Models/ProcessModel.h), and an update
// (Models/Measurement.h) linearized about a point or a distribution other than their input (decisions.md
// [linearization-reference]). About the input itself each step is the step without a reference; about a point,
// Linearized is the affine model there, by hand; about an update's posterior, the update is an Iterated update's next
// iteration, by Linearized and by Cubature; and an affine model propagates the same about any point. The forms are in
// linearized_about_forms.cpp, linearized_about_quaternion.cpp, and linearized_about_cubature.cpp, and mixture noise, a
// unit quaternion, and the Kalman filter in linearized_about_filters.cpp.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include "Models/linearized_about_problem.h"
#include "Models/iterated_problem.h"

using namespace EmrysTest::IteratedProblem;
using Emrys::linearizedAbout;

namespace methods = Emrys::methods;
using namespace EmrysTest::LinearizedAbout;

namespace
{

// The range and bearing of a state's position, as a transform's function of the whole state.
auto const rangeBearingOfState = []<typename T>(auto const & x) {
    return Eigen::Matrix<T, 2, 1>{
        Eigen::numext::sqrt(T(x.template head<2>().squaredNorm())),
        Eigen::numext::atan2(T(x(1)), T(x(0)))
    };
};

}  // namespace

// About the input itself, by its mean for Linearized and by the whole distribution for every method, a
// transform is the transform without a reference: its affine model at the input, applied to the input,
// gives back the moments it came from. The tolerance is rounding through the regression's solve. The
// two marks on the input, linearizedAbout() and withCross(), are taken in either order.
TEST(LinearizedAbout, TransformAboutTheInputIsTheTransform)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const check = [&](auto const & method, auto const & reference, double tolerance) {
        auto const plain =
            Emrys::transform(method, rangeBearingOfState, Emrys::outputSpace(RangeBearingSpace{}), withCross(prior));
        auto const moved = Emrys::transform(
            method,
            rangeBearingOfState,
            Emrys::outputSpace(RangeBearingSpace{}),
            linearizedAbout(reference, withCross(prior))
        );
        expectSameGaussian(moved.output(), plain.output(), tolerance);
        EXPECT_LT((moved.crossCovariance() - plain.crossCovariance()).norm(), tolerance);
        auto const outside = Emrys::transform(
            method,
            rangeBearingOfState,
            Emrys::outputSpace(RangeBearingSpace{}),
            withCross(linearizedAbout(reference, prior))
        );
        expectSameGaussian(outside.output(), moved.output(), 0.0);
        EXPECT_EQ(outside.crossCovariance(), moved.crossCovariance());
    };
    check(methods::linearized(), prior.mean(), 1e-12);
    check(methods::linearized(), prior, 1e-12);
    check(methods::cubature(), prior, 1e-10);
    check(methods::unscented(), prior, 1e-10);
}

// About a point, Linearized is the affine model there applied to the input, by hand from the Jacobian
// rangeBearingOf() writes out: mean h(p) + H (mu - p), covariance H P H^T, cross-covariance P H^T. With
// no withCross() mark the result is the Gaussian alone, the same one.
TEST(LinearizedAbout, TransformAboutAPointIsTheAffineModelThere)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const [h, jacobian] = rangeBearingOf(nearTarget);
    Eigen::Vector2d const mean = h + jacobian * (prior.mean() - nearTarget);
    Eigen::Matrix2d const cov = jacobian * prior.covarianceLower() * jacobian.transpose();
    Eigen::Matrix<double, 4, 2> const cross = prior.covarianceLower() * jacobian.transpose();
    auto const moved = Emrys::transform(
        methods::linearized(),
        rangeBearingOfState,
        Emrys::outputSpace(RangeBearingSpace{}),
        linearizedAbout(nearTarget, withCross(prior))
    );
    EXPECT_LT((moved.output().mean() - mean).norm(), 1e-12);
    EXPECT_LT((moved.output().covarianceLower() - cov).norm(), 1e-12);
    EXPECT_LT((moved.crossCovariance() - cross).norm(), 1e-12);
    auto const unmarked = Emrys::transform(
        methods::linearized(),
        rangeBearingOfState,
        Emrys::outputSpace(RangeBearingSpace{}),
        linearizedAbout(nearTarget, prior)
    );
    expectSameGaussian(unmarked, moved.output(), 0.0);
}

// About the prior, by its mean for Linearized and by the whole prior for Cubature, an update is the
// update without a reference, with additive noise and with noise passed through the function.
TEST(LinearizedAbout, UpdateAboutThePriorIsTheUpdate)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const check = [&](auto const & measurement, auto const & about, double tolerance) {
        auto const plain = Emrys::update(prior, measurement);
        auto const moved = Emrys::update(prior, measurement, about);
        ASSERT_TRUE(plain && moved);
        expectSameGaussian(moved->branches.front().posterior, plain->branches.front().posterior, tolerance);
        EXPECT_NEAR(moved->logLikelihood(), plain->logLikelihood(), tolerance);
    };
    check(makeRangeBearing(rangeAndBearing, methods::linearized()), linearizedAbout(prior.mean()), 1e-12);
    check(makeRangeBearing(rangeAndBearing, methods::cubature()), linearizedAbout(prior), 1e-10);
    check(makeRangeBearingWithInputNoise(rangeAndBearing, methods::linearized()), linearizedAbout(prior.mean()), 1e-12);
    check(makeRangeBearingWithInputNoise(rangeAndBearing, methods::cubature()), linearizedAbout(prior), 1e-10);
}

// About a point, the Linearized update is the Kalman update of the prior under the affine model at that
// point, the linearized Kalman filter's (Gelb 1974, chapter 6), in plain Eigen: z_hat = h(p) + H (mu - p),
// S = H P H^T + R, K = P H^T S^-1, and the posterior mu + K (z - z_hat), P - K S K^T.
TEST(LinearizedAbout, UpdateAboutAPointIsTheLinearizedKalmanUpdate)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const [h, jacobian] = rangeBearingOf(nearTarget);
    Eigen::Vector2d const predicted = h + jacobian * (prior.mean() - nearTarget);
    Matrix2 const s = jacobian * prior.covarianceLower() * jacobian.transpose() + rangeBearingNoise;
    Eigen::Matrix<double, 4, 2> const gain = prior.covarianceLower() * jacobian.transpose() * s.inverse();
    Vector4 const mean = prior.mean() + gain * (rangeAndBearing - predicted);
    Matrix4 const cov = prior.covarianceLower() - gain * s * gain.transpose();

    auto const updated =
        Emrys::update(prior, makeRangeBearing(rangeAndBearing, methods::linearized()), linearizedAbout(nearTarget));
    ASSERT_TRUE(updated);
    EXPECT_LT((updated->branches.front().posterior.mean() - mean).norm(), 1e-12);
    EXPECT_LT((updated->branches.front().posterior.covarianceLower() - cov).norm(), 1e-12);
}

// About the posterior of an update, the update is the second linearization of an Iterated one, whose
// iterate is that posterior: by Linearized at its mean, the iterated EKF's step (Bell and Cathey 1993),
// and by Cubature over it, the iterated posterior linearization filter's (García-Fernández et al. 2015).
// Both are the same arithmetic as Iterated's second pass, so the tolerance is rounding.
TEST(LinearizedAbout, UpdateAboutThePosteriorIsTheNextIteration)
{
    GaussianParams<State> const prior = makePoorPrior();
    auto const check = [&](auto const & method, double tolerance) {
        auto const once = Emrys::update(prior, makeRangeBearing(rangeAndBearing, method));
        ASSERT_TRUE(once);
        auto const & first = once->branches.front().posterior;
        auto const moved = Emrys::update(prior, makeRangeBearing(rangeAndBearing, method), linearizedAbout(first));
        auto const twice = Emrys::update(
            prior,
            makeRangeBearing(rangeAndBearing, methods::iterated(method, {.tolerance = 0.0, .maxIterations = 2}))
        );
        ASSERT_TRUE(moved && twice);
        expectSameGaussian(moved->branches.front().posterior, twice->branches.front().posterior, tolerance);
        EXPECT_NEAR(moved->logLikelihood(), twice->logLikelihood(), tolerance);
    };
    check(methods::linearized(), 1e-12);
    check(methods::cubature(), 1e-10);
}

// The iterated EKF written with transforms and no measurement object:
// each pass linearizes the range and bearing at the current mean, applies that to the prior, and
// conditions the prior on the observation through condition(); n passes are the Iterated
// update capped at n linearizations, to rounding.
TEST(LinearizedAbout, TransformLoopIsTheIteratedUpdate)
{
    GaussianParams<State> const prior = makePoorPrior();
    GaussianParams<State> current = prior;
    // The noise as additive noise, which the propagation keeps apart as its N.
    auto const noise = GaussianParams<Emrys::Linear<2>>{Eigen::Vector2d::Zero(), rangeBearingNoise};
    for (int i = 0; i < 3; ++i)
    {
        auto const predicted = Emrys::transform(
            methods::linearized(),
            rangeBearingOfState,
            Emrys::outputSpace(RangeBearingSpace{}),
            Emrys::additiveNoise(noise),
            linearizedAbout(current.mean(), withCross(prior))
        );
        auto const updated = Emrys::condition(prior, predicted, rangeAndBearing);
        ASSERT_TRUE(updated);
        current = updated->posterior;
    }
    auto const iterated = Emrys::update(
        prior,
        makeRangeBearing(
            rangeAndBearing,
            methods::iterated(methods::linearized(), {.tolerance = 0.0, .maxIterations = 3})
        )
    );
    ASSERT_TRUE(iterated);
    expectSameGaussian(current, iterated->branches.front().posterior, 1e-12);
}

// An affine model propagates the same about any point and about any distribution: its affine model is
// itself, so f(p) + F (mu - p) = F mu. The propagation and its cross-covariance with the prior match the
// propagation without a reference to rounding.
TEST(LinearizedAbout, AnAffineModelPropagatesTheSameAboutAnyPoint)
{
    GaussianParams<State> const prior = makeInitial();
    auto const model = makeModel();
    auto const plain = Emrys::propagateJoint(methods::linearized(), prior, model, timeStep);
    auto const elsewhere = GaussianParams<State>{State{}, nearTarget, 0.5 * Matrix4::Identity()};
    auto const check = [&](auto const & method, auto const & about) {
        auto const moved = Emrys::propagateJoint(method, prior, model, timeStep, about);
        expectSameGaussian(moved.propagated, plain.propagated, 1e-12);
        EXPECT_LT((moved.cross - plain.cross).norm(), 1e-12);
        expectSameGaussian(Emrys::propagate(method, prior, model, timeStep, about), plain.propagated, 1e-12);
    };
    check(methods::linearized(), linearizedAbout(nearTarget));
    check(methods::linearized(), linearizedAbout(elsewhere));
    check(methods::cubature(), linearizedAbout(elsewhere));
    check(methods::unscented(), linearizedAbout(prior));
}
