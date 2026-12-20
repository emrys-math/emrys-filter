// A Gaussian mixture filter updates by sigma points through a batched function in one call over its components
// (#66; [batched-functions]), with an uncertain input, and with affine coordinates factored out, each component as a
// Kalman filter updates it alone.
#include "relative_difference.h"
#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;
using EmrysTest::agreesToRounding;

// A Gaussian mixture filter updates its three components by a sigma-point method through a batched range model in one
// call over every component's points, 3 * (2 * 2 + 1) columns for the unscented transform over the position and
// 3 * 2 * 2 for cubature, under Sequential and in parallel; each component, its weight, and the update's
// log-likelihood are, to within rounding, those of the update that evaluates each component's points in calls of its
// own, batched(1), and each posterior component is the one a Kalman filter gives it alone.
TEST(BatchedAcross, MixtureFilterUpdatesBySigmaPointsInOneCallOverItsComponents)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const check = [&](auto const & method, int points) {
        auto const run = [&](Emrys::Batched batched, auto const & policy) {
            auto filter = Emrys::GaussianMixtureFilter{turnModel(batched), makeMixture(), method};
            resetCalls();
            auto const updated = filter.update(policy, observe(method, rangeModel(batched), z));
            EXPECT_TRUE(updated.has_value());
            return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
        };
        auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
        EXPECT_EQ(calls, 3 * points);
        auto const compare = [&](auto const & policy) {
            auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
            EXPECT_EQ(calls, 1);
            EXPECT_EQ(calledColumns, 3 * points);
            EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
            for (Eigen::Index i = 0; i < whole.state().size(); ++i)
            {
                EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
                EXPECT_TRUE(agreesToRounding(whole.state()[i].component.mean(), single.state()[i].component.mean()))
                    << i;
                EXPECT_TRUE(agreesToRounding(
                    whole.state()[i].component.covarianceLower(),
                    single.state()[i].component.covarianceLower()
                )) << i;
            }
        };
        compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        compare(std::execution::par);
#endif
        auto const mixture = makeMixture();
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone = Emrys::KalmanFilter{turnModel(Emrys::batched()), mixture[i].component, method};
            ASSERT_TRUE(alone.update(observe(method, rangeModel(Emrys::batched()), z)).has_value());
            EXPECT_TRUE(agreesToRounding(single.state()[i].component.mean(), alone.state().mean())) << i;
            EXPECT_TRUE(
                agreesToRounding(single.state()[i].component.covarianceLower(), alone.state().covarianceLower())
            ) << i;
        }
    };
    check(methods::unscented(), 5);
    check(methods::cubature(), 4);
    check(methods::dividedDifference<1>(), 5);
    check(methods::dividedDifference<2>(), 5);
}

// With an uncertain input of the measurement, a range's scale error, the mixture's components are updated by the
// unscented transform over the position and the scale in one call, 3 * (2 * 3 + 1) columns, under Sequential and in
// parallel; the components, their weights, and the log-likelihood are, to within rounding, those of the update that
// evaluates each component's points in calls of its own.
TEST(BatchedAcross, MixtureFilterUpdatesBySigmaPointsWithAnUncertainInputInOneCall)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::GaussianMixtureFilter{turnModel(batched), makeMixture(), methods::unscented()};
        resetCalls();
        auto const updated =
            filter.update(policy, observe(methods::unscented(), scaledRangeModel(batched), z, scaleInput()));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    EXPECT_EQ(calls, 3 * 7);
    auto const compare = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 3 * 7);
        EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_TRUE(agreesToRounding(whole.state()[i].logWeight, single.state()[i].logWeight)) << i;
            EXPECT_TRUE(agreesToRounding(whole.state()[i].component.mean(), single.state()[i].component.mean())) << i;
            EXPECT_TRUE(agreesToRounding(
                whole.state()[i].component.covarianceLower(),
                single.state()[i].component.covarianceLower()
            )) << i;
        }
    };
    compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    compare(std::execution::par);
#endif
}

// With the position in affine(), the mixture's components are propagated by the unscented transform over the velocity
// alone, with the step's Jacobian in the position, in one call of 3 * (2 * 2 + 1) columns, and updated by a
// measurement linear in the position, with the position in its affine() too, in one more; each component is, to within
// rounding, the one a Kalman filter gives it alone.
TEST(BatchedAcross, MixtureFilterStagesSigmaPointsWithAffineCoordinatesFactoredOut)
{
    auto const mixture = makeMixture();
    auto const z = Eigen::Matrix<double, 1, 1>{1.5};
    auto const affinePosition = Emrys::affine(Emrys::path<Position>);
    auto filter =
        Emrys::GaussianMixtureFilter{turnModel(Emrys::batched(), affinePosition), mixture, methods::unscented()};
    resetCalls();
    filter.propagate(timeStep);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3 * 5);
    resetCalls();
    ASSERT_TRUE(filter.update(observe(methods::unscented(), affineSightModel(Emrys::batched()), z)).has_value());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3 * 5);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{
            turnModel(Emrys::batched(), affinePosition),
            mixture[i].component,
            methods::unscented()
        };
        alone.propagate(timeStep);
        ASSERT_TRUE(alone.update(observe(methods::unscented(), affineSightModel(Emrys::batched()), z)).has_value());
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}
