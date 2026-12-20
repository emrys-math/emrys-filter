// A batched function called across points and repetitions (#66; [batched-functions]): a Rao-Blackwellized point-mass
// filter with a shared covariance moves every cell's mean in one call of a batched process model and updates every
// mean in one call of a batched measurement model, with covariances per cell and kernels too, and each gives, to
// within rounding, what the same function gives called at one point a call, batched(1); and onEach() calls a batched
// model once over every repetition's columns, with and without the Jacobians it writes, except where it shares a
// Jacobian and reads an input with a value per repetition. The Rao-Blackwellized particle filter is in
// batched_across_rb_particles.cpp.
#include "relative_difference.h"
#include "Models/batched_across_problem.h"

using namespace EmrysTest::BatchedAcross;
using EmrysTest::agreesToRounding;

// A Rao-Blackwellized point-mass filter with a shared covariance over 25 cells of the position, none at the origin,
// propagates the most probable cell's Gaussian by one transform of five points over the velocity in one call and
// every cell's mean in one more call of 25 columns, and updates likewise; at batched(1) each is a call of one
// column, and the cells' weights and Gaussians agree to within rounding.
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

    EXPECT_TRUE(agreesToRounding(whole.state().logWeights(), single.state().logWeights()));
    for (Eigen::Index i = 0; i < whole.state().size(); ++i)
    {
        EXPECT_TRUE(agreesToRounding(whole.state().conditional(i).mean(), single.state().conditional(i).mean())) << i;
    }
    EXPECT_TRUE(agreesToRounding(
        whole.state().conditional(0).covarianceLower(),
        single.state().conditional(0).covarianceLower()
    ));
}

// onEach() over four escorts calls a batched model once over every escort's columns of the unscented transform's
// 2 * 16 + 1 points, after one call of a column per escort at the mean that sizes the output, which the escorts'
// run-time count needs. Given writesJacobians(), the model's affine() names both blocks, so the factored transform
// spreads no point and takes the Jacobians at the mean: one call of a column per escort after the sizing call; and
// Linearized, which needs no sizing call, makes that one call alone. The propagation is, to within rounding,
// batched(1)'s, one column a call.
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
        EXPECT_TRUE(agreesToRounding(propagated.mean(), expected.mean()));
        EXPECT_TRUE(agreesToRounding(propagated.covarianceLower(), expected.covarianceLower()));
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
// under Sequential and in parallel; at batched(1), a call per cell, the cells' Gaussians agree to within rounding.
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
}

// A Rao-Blackwellized point-mass filter whose 25 cells each have a covariance of their own propagates every cell's
// Gaussian by the unscented transform through a batched model of the velocity in one call of 25 * 5 columns, under
// Sequential and in parallel; at batched(1), a call per point, the cells' Gaussians agree to within rounding.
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
}

// A Rao-Blackwellized point-mass filter whose 25 cells each have a covariance of their own and a kernel, a
// covariance about the cell's center, updates every cell's Gaussian by the unscented transform over the velocity and
// the kernel in one call, 25 * (2 * 4 + 1) columns, under Sequential and in parallel; at batched(1), a call per point,
// the cells' weights, Gaussians, and the update's log-likelihood agree to within rounding.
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
        EXPECT_TRUE(agreesToRounding(logLikelihood, singleLogLikelihood));
        EXPECT_TRUE(agreesToRounding(whole.state().logWeights(), single.state().logWeights()));
        for (Eigen::Index i = 0; i < whole.state().size(); ++i)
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
}
