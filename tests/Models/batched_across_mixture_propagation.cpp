// A Gaussian mixture filter propagates by sigma points through a batched function in one call over its components
// (#66; [batched-functions]), over a fixed step, with an uncertain input, and over sizes given at run time, each
// component as a Kalman filter propagates it alone.
#include "relative_difference.h"
#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;
using EmrysTest::agreesToRounding;

// A Gaussian mixture filter propagates its three components by a sigma-point or divided-difference method through a
// batched model in one call over every component's points, 3 * (2 * 4 + 1) columns for the unscented transform, DD1,
// and DD2, and 3 * 2 * 4 for cubature, and in calls of at most five columns at batched(5), which take points of two
// components; each component is, to within rounding, the one a Kalman filter propagates alone.
TEST(BatchedAcross, MixtureFilterPropagatesBySigmaPointsInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    auto const check = [&](auto const & method, int points) {
        for (auto const & [batched, expectedCalls] :
             {std::pair{Emrys::batched(), 1}, std::pair{Emrys::batched(5), (3 * points + 4) / 5}})
        {
            auto filter = Emrys::GaussianMixtureFilter{turnModel(batched), mixture, method};
            resetCalls();
            filter.propagate(timeStep);
            EXPECT_EQ(calls, expectedCalls);
            EXPECT_EQ(calledColumns, 3 * points);
            for (Eigen::Index i = 0; i < mixture.size(); ++i)
            {
                auto alone = Emrys::KalmanFilter{turnModel(Emrys::batched()), mixture[i].component, method};
                alone.propagate(timeStep);
                EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
                EXPECT_TRUE(
                    agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower())
                ) << i;
            }
        }
    };
    check(methods::unscented(), 9);
    check(methods::cubature(), 8);
    check(methods::spread(methods::unscented(), Emrys::roots::principal()), 9);
    check(methods::dividedDifference<1>(), 9);
    check(methods::dividedDifference<2>(), 9);
}

// Over a fixed step, and under a policy that runs in parallel, the mixture's components are propagated by the
// unscented transform in one call likewise, each as a Kalman filter over the same step propagates it alone.
TEST(BatchedAcross, MixtureFilterPropagatesBySigmaPointsOverAFixedStepInOneCall)
{
    auto const mixture = makeMixture();
    auto const step = [] {
        return Emrys::fixedStep(turnModel(Emrys::batched()), timeStep, methods::unscented());
    };
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::GaussianMixtureFilter{step(), mixture};
        resetCalls();
        filter.propagate(policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 27);
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone = Emrys::KalmanFilter{step(), mixture[i].component};
            alone.propagate();
            EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
            EXPECT_TRUE(
                agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower())
            ) << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// With an uncertain input, a wind, the mixture's components are propagated by the unscented transform over the state
// and the wind in one call, 3 * (2 * 6 + 1) columns, each as a Kalman filter propagates it alone.
TEST(BatchedAcross, MixtureFilterPropagatesBySigmaPointsWithAnUncertainInputInOneCall)
{
    auto const mixture = makeMixture();
    auto filter = Emrys::GaussianMixtureFilter{windTurnModel(Emrys::batched()), mixture, methods::unscented()};
    resetCalls();
    filter.propagate(timeStep, windInput());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3 * 13);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{windTurnModel(Emrys::batched()), mixture[i].component, methods::unscented()};
        alone.propagate(timeStep, windInput());
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}

// Over a state and a measurement space whose sizes are given at run time, the mixture's components are propagated by
// the unscented transform in one call, 3 * (2 * 4 + 1) columns, with no call to size an output, and updated in one call
// over every component's points, 3 * 9 columns, and one of a column that sizes the measurement space; each component
// is, to within rounding, the one a Kalman filter gives it alone.
TEST(BatchedAcross, MixtureFilterOverSizesGivenAtRunTimeStagesSigmaPoints)
{
    auto const mixture = makeResizableMixture();
    auto const z = Eigen::Vector2d{3.0, 0.5};
    auto filter = Emrys::GaussianMixtureFilter{
        Emrys::FixedStepModel{
            resizableTurnModel(Emrys::batched()),
            Resizable{4},
            timeStep,
            methods::unscented(),
            Emrys::stepCaches<Emrys::StepCaches::Noise>
        },
        mixture
    };
    resetCalls();
    filter.propagate();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3 * 9);
    resetCalls();
    ASSERT_TRUE(filter.update(observe(methods::unscented(), resizableRangeModel(Emrys::batched()), z)).has_value());
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(calledColumns, 1 + 3 * 9);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{
            Emrys::FixedStepModel{
                resizableTurnModel(Emrys::batched()),
                Resizable{4},
                timeStep,
                methods::unscented(),
                Emrys::stepCaches<Emrys::StepCaches::Noise>
            },
            mixture[i].component
        };
        alone.propagate();
        ASSERT_TRUE(alone.update(observe(methods::unscented(), resizableRangeModel(Emrys::batched()), z)).has_value());
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}
