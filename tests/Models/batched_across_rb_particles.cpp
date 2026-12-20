// A batched function called across a Rao-Blackwellized particle filter's particles (#66; [batched-functions]): with a
// shared covariance it moves every particle's mean in one call of a batched process model and updates every mean in
// one call of a batched measurement model, and with covariances per particle it propagates and updates by Linearized
// and by sigma points, with an uncertain input too, each to within rounding of what the same function gives called
// at one point a call, batched(1).
#include "relative_difference.h"
#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;
using EmrysTest::agreesToRounding;

// With a shared covariance, a propagation conditions every particle's rest by one transform at the most probable
// particle, the unscented transform's 2 * 2 + 1 points over the velocity in one call, and moves every particle's
// mean in one more call of 40 columns; an update takes its gain from one transform too, and each particle's
// predicted measurement in one more call. At batched(1) each of those is a call of one column, and the particles,
// their Gaussians, and the update's log-likelihoods agree to within rounding.
TEST(BatchedAcross, RbParticleFilterWithASharedCovarianceCallsOncePerBatchOfParticles)
{
    auto const make = [](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        return Emrys::RbParticleFilter{
            turnModel(batched),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng),
            methods::unscented()
        };
    };
    auto const z = Eigen::Matrix<double, 1, 1>{0.4};
    auto whole = make(Emrys::batched());
    auto single = make(Emrys::batched(1));
    auto first = std::mt19937_64{7};
    auto second = std::mt19937_64{7};

    resetCalls();
    whole.propagate(timeStep, first);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(calledColumns, 5 + particleCount);
    resetCalls();
    single.propagate(timeStep, second);
    EXPECT_EQ(calls, 5 + particleCount);

    resetCalls();
    auto const update = whole.update(observe(methods::unscented(), rangeRateModel(Emrys::batched()), z));
    ASSERT_TRUE(update);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(calledColumns, 5 + particleCount);
    resetCalls();
    auto const singleUpdate = single.update(observe(methods::unscented(), rangeRateModel(Emrys::batched(1)), z));
    ASSERT_TRUE(singleUpdate);
    EXPECT_EQ(calls, 5 + particleCount);

    EXPECT_TRUE(agreesToRounding(whole.state().particles().states(), single.state().particles().states()));
    EXPECT_TRUE(agreesToRounding(whole.state().particles().logWeights(), single.state().particles().logWeights()));
    EXPECT_TRUE(agreesToRounding(update->logLikelihoods(), singleUpdate->logLikelihoods()));
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean())) << i;
    }
    EXPECT_TRUE(agreesToRounding(
        whole.state().conditional(0).covarianceLower(),
        single.state().conditional(0).covarianceLower()
    ));
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own updates every particle's
// Gaussian by Linearized through the Jacobians a batched range model writes in one call of a column per particle; at
// batched(1) the particles' weights and Gaussians and the update's log-likelihoods agree to within rounding.
TEST(BatchedAcross, RbParticleFilterWithCovariancesPerParticleUpdatesByLinearizedInOneCall)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const run = [&](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        auto filter = Emrys::RbParticleFilter{
            turnModel(Emrys::batched()),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
            methods::unscented()
        };
        resetCalls();
        auto const updated = filter.update(observe(methods::linearized(), rangeModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), *updated};
    };
    auto const [single, singleUpdate] = run(Emrys::batched(1));
    EXPECT_EQ(calls, particleCount);
    auto const [whole, update] = run(Emrys::batched());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, particleCount);
    EXPECT_TRUE(agreesToRounding(update.logLikelihoods(), singleUpdate.logLikelihoods()));
    EXPECT_TRUE(agreesToRounding(whole.state().particles().logWeights(), single.state().particles().logWeights()));
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean())) << i;
        EXPECT_TRUE(agreesToRounding(
            whole.state().conditional(i).covarianceLower(),
            single.state().conditional(i).covarianceLower()
        )) << i;
    }
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own propagates by Linearized
// through the Jacobians a batched model writes, which a model that takes plain doubles alone may: one call of a column
// per particle, each at its whole state, the rest's Jacobian the model's columns of it. At batched(1), a call per
// particle, the particles and their Gaussians agree to within rounding.
TEST(BatchedAcross, RbParticleFilterWithCovariancesPerParticlePropagatesByLinearizedInOneCall)
{
    auto const run = [&](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        auto filter = Emrys::RbParticleFilter{
            quadraticDragModel(batched),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
            methods::linearized()
        };
        resetCalls();
        filter.propagate(timeStep, rng);
        return filter;
    };
    auto const single = run(Emrys::batched(1));
    EXPECT_EQ(calls, particleCount);
    auto const whole = run(Emrys::batched());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, particleCount);
    EXPECT_TRUE(agreesToRounding(whole.state().particles().states(), single.state().particles().states()));
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean())) << i;
        EXPECT_TRUE(agreesToRounding(
            whole.state().conditional(i).covarianceLower(),
            single.state().conditional(i).covarianceLower()
        )) << i;
    }
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own updates every particle's
// Gaussian by the unscented transform, DD1, or DD2 through a batched range model in one call over every particle's
// points, 40 * (2 * 2 + 1) columns, each at the particle's position, under Sequential and in parallel; at batched(1),
// a call per point, the particles' weights and Gaussians and the update's log-likelihoods agree to within rounding.
TEST(BatchedAcross, RbParticleFilterWithCovariancesPerParticleUpdatesBySigmaPointsInOneCall)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const checkMethod = [&](auto const & method) {
        auto const run = [&](Emrys::Batched batched, auto const & policy) {
            auto rng = std::mt19937_64{5};
            auto filter = Emrys::RbParticleFilter{
                turnModel(Emrys::batched()),
                Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
                method
            };
            resetCalls();
            auto const updated = filter.update(policy, observe(method, rangeModel(batched), z));
            EXPECT_TRUE(updated.has_value());
            return std::pair{std::move(filter), *updated};
        };
        auto const [single, singleUpdate] = run(Emrys::batched(1), Emrys::execution::sequential);
        EXPECT_EQ(calls, 5 * particleCount);
        auto const check = [&](auto const & policy) {
            auto const [whole, update] = run(Emrys::batched(), policy);
            EXPECT_EQ(calls, 1);
            EXPECT_EQ(calledColumns, 5 * particleCount);
            EXPECT_TRUE(agreesToRounding(update.logLikelihoods(), singleUpdate.logLikelihoods()));
            EXPECT_TRUE(
                agreesToRounding(whole.state().particles().logWeights(), single.state().particles().logWeights())
            );
            for (Eigen::Index i = 0; i < particleCount; ++i)
            {
                EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean()))
                    << i;
                EXPECT_TRUE(agreesToRounding(
                    whole.state().conditional(i).covarianceLower(),
                    single.state().conditional(i).covarianceLower()
                )) << i;
            }
        };
        check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        check(std::execution::par);
#endif
    };
    checkMethod(methods::unscented());
    checkMethod(methods::dividedDifference<1>());
    checkMethod(methods::dividedDifference<2>());
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own propagates every particle's
// whole state by the unscented transform, DD1, or DD2 over its rest in one call over every particle's points, 40 *
// (2 * 2 + 1) columns, each the rest at a point with the particle's position; at batched(1), a call per point, the
// particles and their Gaussians agree to within rounding.
TEST(BatchedAcross, RbParticleFilterWithCovariancesPerParticlePropagatesBySigmaPointsInOneCall)
{
    auto const checkMethod = [&](auto const & method) {
        auto const run = [&](Emrys::Batched batched) {
            auto rng = std::mt19937_64{5};
            auto filter = Emrys::RbParticleFilter{
                turnModel(batched),
                Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
                method
            };
            resetCalls();
            filter.propagate(timeStep, rng);
            return filter;
        };
        auto const single = run(Emrys::batched(1));
        EXPECT_EQ(calls, 5 * particleCount);
        auto const whole = run(Emrys::batched());
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 5 * particleCount);
        EXPECT_TRUE(agreesToRounding(whole.state().particles().states(), single.state().particles().states()));
        for (Eigen::Index i = 0; i < particleCount; ++i)
        {
            EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean()))
                << i;
            EXPECT_TRUE(agreesToRounding(
                whole.state().conditional(i).covarianceLower(),
                single.state().conditional(i).covarianceLower()
            )) << i;
        }
    };
    checkMethod(methods::unscented());
    checkMethod(methods::dividedDifference<1>());
    checkMethod(methods::dividedDifference<2>());
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own propagates with an
// uncertain wind by the unscented transform over the rest and the wind in one call, 40 * (2 * 4 + 1) columns; at
// batched(1), a call per point, the particles and their Gaussians agree to within rounding.
TEST(BatchedAcross, RbParticleFilterPropagatesBySigmaPointsWithAnUncertainInputInOneCall)
{
    auto const run = [&](Emrys::Batched batched) {
        auto rng = std::mt19937_64{5};
        auto filter = Emrys::RbParticleFilter{
            windTurnModel(batched),
            Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Emrys::PerPointCovariance{}),
            methods::unscented()
        };
        resetCalls();
        filter.propagate(timeStep, rng, windInput());
        return filter;
    };
    auto const single = run(Emrys::batched(1));
    EXPECT_EQ(calls, 9 * particleCount);
    auto const whole = run(Emrys::batched());
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(calledColumns, 9 * particleCount);
    EXPECT_TRUE(agreesToRounding(whole.state().particles().states(), single.state().particles().states()));
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean())) << i;
        EXPECT_TRUE(agreesToRounding(
            whole.state().conditional(i).covarianceLower(),
            single.state().conditional(i).covarianceLower()
        )) << i;
    }
}
