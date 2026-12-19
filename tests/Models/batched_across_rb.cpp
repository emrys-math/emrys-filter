// A batched function called across points and repetitions (#66; [batched-functions]): a Rao-Blackwellized particle
// filter with a shared covariance moves every particle's mean in one call of a batched process model and updates
// every mean in one call of a batched measurement model, as a Rao-Blackwellized point-mass filter does over its cells,
// with covariances per particle or cell and kernels too, and each gives, bitwise, what the same function gives called
// at one point a call, batched(1); and onEach() calls a batched model once over every repetition's columns, with and
// without the Jacobians it writes, except where it shares a Jacobian and reads an input with a value per repetition.

#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;

// With a shared covariance, a propagation conditions every particle's rest by one transform at the most probable
// particle, the unscented transform's 2 * 2 + 1 points over the velocity in one call, and moves every particle's
// mean in one more call of 40 columns; an update takes its gain from one transform too, and each particle's
// predicted measurement in one more call. At batched(1) each of those is a call of one column, and the particles,
// their Gaussians, and the update's log-likelihoods are the same bitwise.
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

    EXPECT_EQ(whole.state().particles().states(), single.state().particles().states());
    EXPECT_TRUE((whole.state().particles().logWeights() == single.state().particles().logWeights()).all());
    EXPECT_TRUE((update->logLikelihoods() == singleUpdate->logLikelihoods()).all());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
    }
    EXPECT_EQ(whole.state().conditional(0).covarianceLower(), single.state().conditional(0).covarianceLower());
}

// A Rao-Blackwellized point-mass filter with a shared covariance over 25 cells of the position, none at the origin,
// propagates the most probable cell's Gaussian by one transform of five points over the velocity in one call and
// every cell's mean in one more call of 25 columns, and updates likewise; at batched(1) each is a call of one
// column, and the cells' weights and Gaussians are the same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithASharedCovarianceCallsOncePerBatchOfCells)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const make = [&](Emrys::Batched batched) {
        return Emrys::RbPointMassFilter{
            velocityTurnModel(batched),
            grid,
            rest,
            Emrys::SharedCovariance{},
            methods::unscented()
        };
    };
    auto const z = Eigen::Matrix<double, 1, 1>{0.4};
    auto whole = make(Emrys::batched());
    auto single = make(Emrys::batched(1));

    resetCalls();
    whole.propagate(timeStep);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(calledColumns, 5 + 25);
    resetCalls();
    single.propagate(timeStep);
    EXPECT_EQ(calls, 5 + 25);

    resetCalls();
    ASSERT_TRUE(whole.update(observe(methods::unscented(), rangeRateModel(Emrys::batched()), z)));
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(calledColumns, 5 + 25);
    ASSERT_TRUE(single.update(observe(methods::unscented(), rangeRateModel(Emrys::batched(1)), z)));

    EXPECT_TRUE((whole.state().logWeights() == single.state().logWeights()).all());
    for (Eigen::Index i = 0; i < whole.state().size(); ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
    }
    EXPECT_EQ(whole.state().conditional(0).covarianceLower(), single.state().conditional(0).covarianceLower());
}

// onEach() over four escorts calls a batched model once over every escort's columns of the unscented transform's
// 2 * 16 + 1 points, after one call of a column per escort at the mean that sizes the output, which the escorts'
// run-time count needs. Given writesJacobians(), the model's affine() names both blocks, so the factored transform
// spreads no point and takes the Jacobians at the mean: one call of a column per escort after the sizing call; and
// Linearized, which needs no sizing call, makes that one call alone. The propagation is, bitwise, batched(1)'s, one
// column a call.
TEST(BatchedAcross, OnEachCallsOnceOverItsRepetitions)
{
    auto const prior = escortsPrior();
    auto const check = [&](auto const & method, auto const & make, int expectedCalls, int expectedColumns) {
        auto const placed = Emrys::onEach<Escorts>(make(Emrys::batched()));
        auto const single = Emrys::onEach<Escorts>(make(Emrys::batched(1)));
        resetCalls();
        auto const propagated = Emrys::propagate(method, prior, placed, timeStep);
        EXPECT_EQ(calls, expectedCalls);
        EXPECT_EQ(calledColumns, expectedColumns);
        auto const expected = Emrys::propagate(method, prior, single, timeStep);
        EXPECT_EQ(propagated.mean(), expected.mean());
        EXPECT_EQ(propagated.covarianceLower(), expected.covarianceLower());
    };
    auto const values = [](Emrys::Batched batched) {
        return velocityModel(batched);
    };
    auto const writing = [](Emrys::Batched batched) {
        return velocityModel(batched, Emrys::writesJacobians());
    };
    check(methods::unscented(), values, 2, 4 + 4 * 33);
    check(methods::unscented(), writing, 2, 4 + 4);
    check(methods::linearized(), writing, 1, 4);
}

// A model that shares its Jacobian and reads a drag with a value per escort is called once per escort, since its
// Jacobian differs from one escort to the next, and propagates as its per-point form does: Linearized calls it at
// the mean alone.
TEST(BatchedAcross, OnEachCallsOncePerRepetitionWhereASharedJacobianReadsARepeatedInput)
{
    auto const prior = escortsPrior();
    Eigen::Vector4d const drag{0.1, 0.2, 0.3, 0.4};
    auto const drags = Emrys::sure(Drags{Drag{}, 4}, Eigen::VectorXd{drag});
    auto const placed = Emrys::onEach<Escorts>(dragModel(), Emrys::on<Drags>(Emrys::path<Drag>));
    auto const byPoint = Emrys::onEach<Escorts>(pointDragModel(), Emrys::on<Drags>(Emrys::path<Drag>));
    resetCalls();
    auto const propagated = Emrys::propagate(methods::linearized(), prior, placed, timeStep, drags);
    EXPECT_EQ(calls, 4);
    auto const expected = Emrys::propagate(methods::linearized(), prior, byPoint, timeStep, drags);
    EXPECT_LT((propagated.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((propagated.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
}

// A Rao-Blackwellized point-mass filter whose 25 cells each have a covariance of their own propagates every cell's
// Gaussian by Linearized through the Jacobians a batched model of the velocity writes in one call of 25 columns,
// under Sequential and in parallel; at batched(1), a call per cell, the cells' Gaussians are the same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithCovariancesPerCellPropagatesByLinearizedInOneCall)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const make = [&](Emrys::Batched batched) {
        return Emrys::RbPointMassFilter{
            velocityDragModel(batched),
            grid,
            rest,
            Emrys::PerPointCovariance{},
            methods::linearized()
        };
    };
    auto single = make(Emrys::batched(1));
    resetCalls();
    single.propagate(timeStep);
    EXPECT_EQ(calls, 25);
    auto const check = [&](auto const & policy) {
        auto whole = make(Emrys::batched());
        resetCalls();
        whole.propagate(policy, timeStep);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 25);
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
            EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower())
                << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own updates every particle's
// Gaussian by Linearized through the Jacobians a batched range model writes in one call of a column per particle; at
// batched(1) the particles' weights and Gaussians and the update's log-likelihoods are the same bitwise.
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
    EXPECT_TRUE((update.logLikelihoods() == singleUpdate.logLikelihoods()).all());
    EXPECT_TRUE((whole.state().particles().logWeights() == single.state().particles().logWeights()).all());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
        EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower()) << i;
    }
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own propagates by Linearized
// through the Jacobians a batched model writes, which a model that takes plain doubles alone may: one call of a column
// per particle, each at its whole state, the rest's Jacobian the model's columns of it. At batched(1), a call per
// particle, the particles and their Gaussians are the same bitwise.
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
    EXPECT_EQ(whole.state().particles().states(), single.state().particles().states());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
        EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower()) << i;
    }
}

// A Rao-Blackwellized point-mass filter whose 25 cells each have a covariance of their own propagates every cell's
// Gaussian by the unscented transform through a batched model of the velocity in one call of 25 * 5 columns, under
// Sequential and in parallel; at batched(1), a call per point, the cells' Gaussians are the same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithCovariancesPerCellPropagatesBySigmaPointsInOneCall)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const make = [&](Emrys::Batched batched) {
        return Emrys::RbPointMassFilter{
            velocityTurnModel(batched),
            grid,
            rest,
            Emrys::PerPointCovariance{},
            methods::unscented()
        };
    };
    auto single = make(Emrys::batched(1));
    resetCalls();
    single.propagate(timeStep);
    EXPECT_EQ(calls, 125);
    auto const check = [&](auto const & policy) {
        auto whole = make(Emrys::batched());
        resetCalls();
        whole.propagate(policy, timeStep);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 125);
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
            EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower())
                << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own updates every particle's
// Gaussian by the unscented transform, DD1, or DD2 through a batched range model in one call over every particle's
// points, 40 * (2 * 2 + 1) columns, each at the particle's position, under Sequential and in parallel; at batched(1),
// a call per point, the particles' weights and Gaussians and the update's log-likelihoods are the same bitwise.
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
            EXPECT_TRUE((update.logLikelihoods() == singleUpdate.logLikelihoods()).all());
            EXPECT_TRUE((whole.state().particles().logWeights() == single.state().particles().logWeights()).all());
            for (Eigen::Index i = 0; i < particleCount; ++i)
            {
                EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
                EXPECT_EQ(
                    whole.state().conditional(i).covarianceLower(),
                    single.state().conditional(i).covarianceLower()
                ) << i;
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
// particles and their Gaussians are the same bitwise.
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
        EXPECT_EQ(whole.state().particles().states(), single.state().particles().states());
        for (Eigen::Index i = 0; i < particleCount; ++i)
        {
            EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
            EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower())
                << i;
        }
    };
    checkMethod(methods::unscented());
    checkMethod(methods::dividedDifference<1>());
    checkMethod(methods::dividedDifference<2>());
}

// A Rao-Blackwellized particle filter whose particles each have a covariance of their own propagates with an
// uncertain wind by the unscented transform over the rest and the wind in one call, 40 * (2 * 4 + 1) columns; at
// batched(1), a call per point, the particles and their Gaussians are the same bitwise.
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
    EXPECT_EQ(whole.state().particles().states(), single.state().particles().states());
    for (Eigen::Index i = 0; i < particleCount; ++i)
    {
        EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
        EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower()) << i;
    }
}

// A Rao-Blackwellized point-mass filter whose 25 cells each have a covariance of their own and a kernel, a
// covariance about the cell's center, updates every cell's Gaussian by the unscented transform over the velocity and
// the kernel in one call, 25 * (2 * 4 + 1) columns, under Sequential and in parallel; at batched(1), a call per point,
// the cells' weights, Gaussians, and the update's log-likelihood are the same bitwise.
TEST(BatchedAcross, RbPointMassFilterWithKernelsUpdatesBySigmaPointsInOneCall)
{
    auto const grid = Emrys::regularGrid<State, Position>(
        Eigen::Vector2d{-3, -3},
        Eigen::Vector2d{2, 2},
        {5, 5},
        Eigen::Matrix2d{{0.3, 0.05}, {0.05, 0.2}}
    );
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const z = Eigen::Matrix<double, 1, 1>{0.8};
    auto const run = [&](Emrys::Batched batched, auto const & policy) {
        auto filter = Emrys::RbPointMassFilter{
            velocityTurnModel(Emrys::batched()),
            grid,
            rest,
            Emrys::PerPointCovariance{},
            methods::unscented()
        };
        resetCalls();
        auto const updated = filter.update(policy, observe(methods::unscented(), rangeRateModel(batched), z));
        EXPECT_TRUE(updated.has_value());
        return std::pair{std::move(filter), updated.has_value() ? updated->logLikelihood() : 0.0};
    };
    auto const [single, singleLogLikelihood] = run(Emrys::batched(1), Emrys::execution::sequential);
    EXPECT_EQ(calls, 25 * 9);
    auto const check = [&](auto const & policy) {
        auto const [whole, logLikelihood] = run(Emrys::batched(), policy);
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(calledColumns, 25 * 9);
        EXPECT_EQ(logLikelihood, singleLogLikelihood);
        EXPECT_TRUE((whole.state().logWeights() == single.state().logWeights()).all());
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
        {
            EXPECT_EQ(whole.state().conditional(i).mean(), single.state().conditional(i).mean()) << i;
            EXPECT_EQ(whole.state().conditional(i).covarianceLower(), single.state().conditional(i).covarianceLower())
                << i;
        }
    };
    check(Emrys::execution::sequential);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
    check(std::execution::par);
#endif
}
