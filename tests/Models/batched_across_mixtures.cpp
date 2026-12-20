// A batched function called across a Gaussian mixture filter's components (#66; [batched-functions]): the filter
// propagates and updates by Linearized through the Jacobians a batched model writes in one call over its components,
// over a fixed step, and by the iterated update in rounds, each as a Kalman filter propagates or updates it alone.
// The sigma-point propagations are in batched_across_mixture_propagation.cpp and the sigma-point updates in
// batched_across_mixture_updates.cpp.
#include "relative_difference.h"
#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;
using EmrysTest::agreesToRounding;

// A Gaussian mixture filter propagates its three components by Linearized through the Jacobians a batched model
// writes in one call of a column per component, and in calls of at most two columns at batched(2); each component is,
// to within rounding, the one a Kalman filter propagates alone.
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
            EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
            EXPECT_TRUE(
                agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower())
            ) << i;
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
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(filter.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}

// A Gaussian mixture filter updates its three components by Linearized through the Jacobians a batched range model
// writes in one call of a column per component, under Sequential and in parallel; each component, its weight, and the
// update's log-likelihood are, to within rounding, those of the update that evaluates the model at each component,
// batched(1).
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
        EXPECT_TRUE(agreesToRounding(single.state()[i].component.mean(), alone.state().mean())) << i;
        EXPECT_TRUE(agreesToRounding(single.state()[i].component.covarianceLower(), alone.state().covarianceLower()))
            << i;
    }
}

// A Gaussian mixture filter updates by an Iterated method in rounds over its components: each round one call of the
// batched range model at the iterates of the components still iterating, and a last one at every component's last
// iterate, so as many calls as the most evaluations one component's update makes alone, and as many columns, times
// the points, as all of theirs; under Sequential and in parallel; at batched(1), a call per evaluation, the
// components and the log-likelihood agree to within rounding, and each component is the one a Kalman filter gives it.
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
        for (Eigen::Index i = 0; i < mixture.size(); ++i)
        {
            EXPECT_TRUE(agreesToRounding(single.state()[i].component.mean(), alone[std::size_t(i)].mean())) << i;
            EXPECT_TRUE(
                agreesToRounding(single.state()[i].component.covarianceLower(), alone[std::size_t(i)].covarianceLower())
            ) << i;
        }
    };
    check(methods::iterated(methods::linearized(), {.tolerance = 1e-9, .maxIterations = 8}), 1);
    check(methods::iterated(methods::unscented(), {.tolerance = 1e-9, .maxIterations = 8}), 5);
    check(methods::iterated(methods::cubature(), {.tolerance = 1e-9, .maxIterations = 3}), 4);
}
