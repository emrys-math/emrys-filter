// A batched function called across a Gaussian mixture filter's components (#66; [batched-functions]): the filter
// propagates and updates by Linearized through the Jacobians a batched model writes in one call over its components,
// by sigma points, over a fixed step, with an uncertain input, by the iterated update in rounds, over sizes given at
// run time, and with affine coordinates factored out, each as a Kalman filter propagates or updates it alone.

#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;

// A Gaussian mixture filter propagates its three components by Linearized through the Jacobians a batched model
// writes in one call of a column per component, and in calls of at most two columns at batched(2); each component is,
// bitwise, the one a Kalman filter propagates alone.
TEST(BatchedAcross, MixtureFilterPropagatesByLinearizedInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    for (auto const & [batched, expectedCalls] :
         {std::pair{Emrys::batched(), 1}, std::pair{Emrys::batched(2), 2}, std::pair{Emrys::batched(1), 3}})
    {
        auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(batched), mixture, methods::linearized()};
        resetCalls();
        filter.propagate(timeStep);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(calledColumns, 3);
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto alone =
                Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            alone.propagate(timeStep);
            EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
            EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
        }
    }
}

// Over a fixed step, the mixture's components are propagated in one call likewise, each as a Kalman filter over the
// same step propagates it alone.
TEST(BatchedAcross, MixtureFilterPropagatesOverAFixedStepInOneCallOverItsComponents)
{
    auto const mixture = makeMixture();
    auto const step = [] {
        return Emrys::fixedStep(quadraticDragModel(Emrys::batched()), timeStep, methods::linearized());
    };
    auto filter = Emrys::GaussianMixtureFilter{step(), mixture};
    resetCalls();
    filter.propagate();
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 3);
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone = Emrys::KalmanFilter{step(), mixture[i].component};
        alone.propagate();
        EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}

// A Gaussian mixture filter updates its three components by Linearized through the Jacobians a batched range model
// writes in one call of a column per component, under Sequential and in parallel; each component, its weight, and the
// update's log-likelihood are, bitwise, those of the update that evaluates the model at each component, batched(1).
TEST(BatchedAcross, MixtureFilterUpdatesByLinearizedInOneCallOverItsComponents)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::GaussianMixtureFilter{quadraticDragModel(batched), makeMixture(), methods::linearized()};
        resetCalls();
        auto const updated = filter.update(policy, observe(methods::linearized(), rangeModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    EXPECT_EQ(calls, 3);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 3);
        EXPECT_EQ(logLikelihood, singleLogLikelihood);
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state()[i].logWeight, single.state()[i].logWeight) << i;
            EXPECT_EQ(whole.state()[i].component.mean(), single.state()[i].component.mean()) << i;
            EXPECT_EQ(whole.state()[i].component.covarianceLower(), single.state()[i].component.covarianceLower()) << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
    // Each posterior component is the one a Kalman filter that evaluates the model at its mean gives it.
    auto const mixture = makeMixture();
    for (Eigen::Index i = 0; i < mixture.size(); ++i)
    {
        auto alone =
            Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
        ASSERT_TRUE(alone.update(observe(methods::linearized(), rangeModel(Emrys::batched()), z)).has_value());
        EXPECT_EQ(single.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(single.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}

// A Gaussian mixture filter propagates its three components by a sigma-point or divided-difference method through a
// batched model in one call over every component's points, 3 * (2 * 4 + 1) columns for the unscented transform, DD1,
// and DD2, and 3 * 2 * 4 for cubature, and in calls of at most five columns at batched(5), which take points of two
// components; each component is, bitwise, the one a Kalman filter propagates alone.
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
                EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
                EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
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
            EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
            EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// A Gaussian mixture filter updates its three components by a sigma-point method through a batched range model in one
// call over every component's points, 3 * (2 * 2 + 1) columns for the unscented transform over the position and
// 3 * 2 * 2 for cubature, under Sequential and in parallel; each component, its weight, and the update's
// log-likelihood are, bitwise, those of the update that evaluates each component's points in calls of its own,
// batched(1), and each posterior component is the one a Kalman filter gives it alone.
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
            EXPECT_EQ(logLikelihood, singleLogLikelihood);
            for (Eigen::Index i = 0; i < whole.state().size(); ++i)
            {
                EXPECT_EQ(whole.state()[i].logWeight, single.state()[i].logWeight) << i;
                EXPECT_EQ(whole.state()[i].component.mean(), single.state()[i].component.mean()) << i;
                EXPECT_EQ(whole.state()[i].component.covarianceLower(), single.state()[i].component.covarianceLower())
                    << i;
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
            EXPECT_EQ(single.state()[i].component.mean(), alone.state().mean()) << i;
            EXPECT_EQ(single.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
        }
    };
    check(methods::unscented(), 5);
    check(methods::cubature(), 4);
    check(methods::dividedDifference<1>(), 5);
    check(methods::dividedDifference<2>(), 5);
}

// A Gaussian mixture filter updates by an Iterated method in rounds over its components: each round one call of the
// batched range model at the iterates of the components still iterating, and a last one at every component's last
// iterate, so as many calls as the most evaluations one component's update makes alone, and as many columns, times
// the points, as all of theirs; under Sequential and in parallel; at batched(1), a call per evaluation, the
// components and the log-likelihood are the same bitwise, and each component is the one a Kalman filter gives it.
TEST(BatchedAcross, MixtureFilterUpdatesByIteratedInRoundsOverItsComponents)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const check = [&](auto const & method, int points) {
        // The calls each component's update makes alone, and the components it gives.
        auto const mixture = makeMixture();
        int most = 0;
        int all = 0;
        auto alone = std::vector<GaussianParams<State>>{};
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            auto filter =
                Emrys::KalmanFilter{quadraticDragModel(Emrys::batched()), mixture[i].component, methods::linearized()};
            resetCalls();
            ASSERT_TRUE(filter.update(observe(method, rangeModel(Emrys::batched()), z)).has_value());
            most = std::max(most, calls);
            all += calls;
            alone.push_back(filter.state());
        }
        EXPECT_GT(most, 2);
        auto const run = [&](Emrys::Batched batched, auto const & policy) {
            auto filter =
                Emrys::GaussianMixtureFilter{quadraticDragModel(batched), makeMixture(), methods::linearized()};
            resetCalls();
            auto const updated = filter.update(policy, observe(method, rangeModel(batched), z));
            EXPECT_TRUE(updated.has_value());
            return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
        };
        auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
        EXPECT_EQ(calls, all * points);
        auto const compare = [&](auto const & policy) {
            auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
            EXPECT_EQ(calls, most);
            EXPECT_EQ(calledColumns, all * points);
            EXPECT_EQ(logLikelihood, singleLogLikelihood);
            for (Eigen::Index i = 0; i < whole.state().size(); ++i)
            {
                EXPECT_EQ(whole.state()[i].logWeight, single.state()[i].logWeight) << i;
                EXPECT_EQ(whole.state()[i].component.mean(), single.state()[i].component.mean()) << i;
                EXPECT_EQ(whole.state()[i].component.covarianceLower(), single.state()[i].component.covarianceLower())
                    << i;
            }
        };
        compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        compare(std::execution::par);
#endif
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            EXPECT_EQ(single.state()[i].component.mean(), alone[std::size_t(i)].mean()) << i;
            EXPECT_EQ(single.state()[i].component.covarianceLower(), alone[std::size_t(i)].covarianceLower()) << i;
        }
    };
    check(methods::iterated(methods::linearized(), {.tolerance = 1e-9, .maxIterations = 8}), 1);
    check(methods::iterated(methods::unscented(), {.tolerance = 1e-9, .maxIterations = 8}), 5);
    check(methods::iterated(methods::cubature(), {.tolerance = 1e-9, .maxIterations = 3}), 4);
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
        EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}

// With an uncertain input of the measurement, a range's scale error, the mixture's components are updated by the
// unscented transform over the position and the scale in one call, 3 * (2 * 3 + 1) columns, under Sequential and in
// parallel; the components, their weights, and the log-likelihood are, bitwise, those of the update that evaluates
// each component's points in calls of its own.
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
        EXPECT_EQ(logLikelihood, singleLogLikelihood);
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state()[i].logWeight, single.state()[i].logWeight) << i;
            EXPECT_EQ(whole.state()[i].component.mean(), single.state()[i].component.mean()) << i;
            EXPECT_EQ(whole.state()[i].component.covarianceLower(), single.state()[i].component.covarianceLower()) << i;
        }
    };
    compare(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    compare(std::execution::par);
#endif
}

// Over a state and a measurement space whose sizes are given at run time, the mixture's components are propagated by
// the unscented transform in one call, 3 * (2 * 4 + 1) columns, with no call to size an output, and updated in one call
// over every component's points, 3 * 9 columns, and one of a column that sizes the measurement space; each component
// is, bitwise, the one a Kalman filter gives it alone.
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
        EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}

// With the position in affine(), the mixture's components are propagated by the unscented transform over the velocity
// alone, with the step's Jacobian in the position, in one call of 3 * (2 * 2 + 1) columns, and updated by a
// measurement linear in the position, with the position in its affine() too, in one more; each component is, bitwise,
// the one a Kalman filter gives it alone.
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
        EXPECT_EQ(filter.state()[i].component.mean(), alone.state().mean()) << i;
        EXPECT_EQ(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()) << i;
    }
}
