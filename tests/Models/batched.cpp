// Batched functions in the transforms ([batched-functions]; Models/Batched.h, Models/Transform.h): BatchedOutput lays
// out the Jacobians it is given storage for by block, only the blocks wanted; and the sigma-point transforms, the
// factored one and the iterated posterior linearization filter's included, call a batched model once over their
// points, and match the per-point form under each kind of method. The updates are in batched_updates.cpp, the
// compositions and placements in batched_placement.cpp, and the filters that weight by a likelihood in
// batched_particles.cpp.

#include "Models/batched_problem.h"

using namespace EmrysTest::Batched;

static_assert(!Emrys::internal::BatchedFunction<int>::GivesJacobians);
static_assert(Emrys::internal::BatchedFunction<int, Emrys::internal::PerColumn>::GivesJacobians);

// BatchedOutput gives each wanted block of the input its columns of the storage, side by side, once per
// column under writesJacobians() and once under shared(), and a block not wanted none: the input here is
// Position (2), Heading (1), Velocity (2), with Position and Velocity wanted.
TEST(Batched, OutputLaysOutTheWantedJacobiansByBlock)
{
    using In = Composite<Position, Heading, Velocity>;
    auto const inSpace = In{};
    auto values = Eigen::Matrix<double, 3, 2>{};
    auto storage = Eigen::Matrix<double, 3, 8>{Eigen::Matrix<double, 3, 8>::Zero()};
    using PerColumn = Emrys::BatchedOutput<In, Linear<3>, double, Emrys::internal::PerColumn>;
    auto y = PerColumn{
        PerColumn::ValuesType{values.data(), 3, 2},
        PerColumn::JacobiansType{storage.data(), 3, 8},
        inSpace,
        {true, false, true}
    };
    EXPECT_TRUE(Emrys::wantsJacobian<Position>(y));
    EXPECT_FALSE(Emrys::wantsJacobian<Heading>(y));
    EXPECT_TRUE(Emrys::wantsJacobian<Velocity>(y));
    static_assert(decltype(Emrys::jacobian<Position>(y, 0))::ColsAtCompileTime == 2);
    Emrys::jacobian<Position>(y, 1).setConstant(1.0);
    Emrys::jacobian<Velocity>(y, 1).setConstant(2.0);
    Emrys::jacobian<Velocity>(y, 0).setConstant(3.0);
    Emrys::values(y).setConstant(4.0);
    auto expected = Eigen::Matrix<double, 3, 8>{};
    expected << Eigen::Matrix<double, 3, 2>::Zero(), Eigen::Matrix<double, 3, 2>::Constant(3.0),
        Eigen::Matrix<double, 3, 2>::Constant(1.0), Eigen::Matrix<double, 3, 2>::Constant(2.0);
    EXPECT_EQ(storage, expected);
    EXPECT_EQ(values, (Eigen::Matrix<double, 3, 2>::Constant(4.0)));
    EXPECT_EQ(Emrys::values(std::as_const(y)).data(), values.data());

    // A block whose Jacobian the model shares is written once, into storage for one column.
    auto shared = Eigen::Matrix<double, 3, 1>{Eigen::Matrix<double, 3, 1>::Zero()};
    auto perColumn = Eigen::Matrix<double, 3, 2>{Eigen::Matrix<double, 3, 2>::Zero()};
    using Shared = Emrys::BatchedOutput<In, Linear<3>, double, Emrys::internal::PerColumn>;
    auto z = Shared{
        Shared::ValuesType{values.data(), 3, 2},
        Shared::JacobiansType{perColumn.data(), 3, 2},
        Shared::JacobiansType{shared.data(), 3, 1},
        inSpace,
        {false, true, false},
        {false, true, false}
    };
    EXPECT_FALSE(Emrys::wantsJacobian<Position>(z));
    Emrys::jacobian<Heading>(z).setConstant(5.0);
    EXPECT_EQ(shared, (Eigen::Matrix<double, 3, 1>::Constant(5.0)));
}

// A batched measurement model updates as its per-point form does under every method: Linearized and
// the iterated update by autodiff over a batch of one column, or with the Jacobian it writes per
// column; the sigma-point methods and the iterated posterior linearization filter at their points.
TEST(Batched, MeasurementModelMatchesItsPerPointFormUnderEachKindOfMethod)
{
    auto const prior = makePrior();
    auto const z = Eigen::Matrix<double, 1, 1>{3.9};
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::update(prior, observe(method, rangeModel(), z));
        ASSERT_TRUE(expected);
        auto const compare = [&](auto const & model) {
            auto const updated = Emrys::update(prior, observe(method, model, z));
            ASSERT_TRUE(updated);
            expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
            EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-12);
        };
        compare(batchedRangeModel());
        compare(batchedRangeModel(Emrys::batched(), Emrys::writesJacobians()));
    };
    check(Emrys::methods::linearized());
    check(Emrys::methods::iterated());
    check(Emrys::methods::unscented());
    check(Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 1e-9, .maxIterations = 4}));
}

// A sigma-point method calls a batched measurement model once over its points: the range reads the
// two coordinates of Position, so the unscented transform has 2 * 2 + 1 points; transform() of the model
// calls it once too. The rules share the batched call and differ only in their points.
TEST(Batched, SigmaPointMethodsCallAMeasurementModelOncePerTransform)
{
    auto const prior = makePrior();
    auto const z = Eigen::Matrix<double, 1, 1>{3.9};
    auto const check = [&](auto const & method, int points) {
        rangeCalls = 0;
        rangeColumns = 0;
        ASSERT_TRUE(Emrys::update(prior, observe(method, batchedRangeModel(), z)));
        EXPECT_EQ(rangeCalls, 1);
        EXPECT_EQ(rangeColumns, points);
    };
    check(Emrys::methods::unscented(), 5);
    rangeCalls = 0;
    rangeColumns = 0;
    auto const position = prior.marginal<Position>();
    auto const propagated = Emrys::transform(Emrys::methods::unscented(), batchedRangeModel(), position);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 5);
    expectSameGaussian(propagated, Emrys::transform(Emrys::methods::unscented(), rangeModel(), position));
}

// The iterated posterior linearization filter calls a batched measurement model once per iteration,
// over the four cubature points of each.
TEST(Batched, IteratedPosteriorLinearizationCallsAMeasurementModelOncePerIteration)
{
    rangeCalls = 0;
    rangeColumns = 0;
    auto const method = Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 1e-9, .maxIterations = 4});
    ASSERT_TRUE(Emrys::update(makePrior(), observe(method, batchedRangeModel(), Eigen::Matrix<double, 1, 1>{3.9})));
    EXPECT_GE(rangeCalls, 1);
    EXPECT_LE(rangeCalls, 4);
    EXPECT_EQ(rangeColumns, 4 * rangeCalls);
}

// A sigma-point method calls a batched process model once over its points: the state has four
// coordinates, so the unscented transform has 2 * 4 + 1 points.
TEST(Batched, SigmaPointMethodsCallAProcessModelOncePerPropagation)
{
    auto const prior = makePrior();
    auto const check = [&](auto const & method, int points) {
        stepCalls = 0;
        stepColumns = 0;
        auto const propagated = Emrys::propagate(method, prior, batchedVelocityModel(), 0.5);
        EXPECT_EQ(stepCalls, 1);
        EXPECT_EQ(stepColumns, points);
        expectSameGaussian(propagated, Emrys::propagate(method, prior, velocityModel(), 0.5));
    };
    check(Emrys::methods::unscented(), 9);
}

// The factored transform calls a batched function once over its points, differentiated in dual numbers
// seeded on the coordinates it factors out, and propagates as the per-point form does: with Velocity and
// the specific force factored, the points spread the two coordinates of Position, 2 * 2 + 1 for the
// unscented transform.
TEST(Batched, FactoredTransformCallsAProcessModelOncePerPropagation)
{
    auto const prior = makePrior();
    auto const affine = Emrys::affine(Emrys::path<Velocity>, Emrys::path<SpecificForce>);
    auto const check = [&](auto const & method, int points) {
        stepCalls = 0;
        stepColumns = 0;
        auto const propagated =
            Emrys::propagate(method, prior, batchedForcedModel(affine), 0.5, accelerometerReading());
        EXPECT_EQ(stepCalls, 1);
        EXPECT_EQ(stepColumns, points);
        expectSameGaussian(
            propagated,
            Emrys::propagate(method, prior, forcedModel(affine), 0.5, accelerometerReading())
        );
    };
    check(Emrys::methods::unscented(), 5);
}

// The factored transform takes the Jacobians a batched function writes once for the blocks its affine()
// names shared(path<Name>), in one call with the factored blocks wanted, and propagates as the per-point form does: the
// identity on Velocity, which the step reads, factors out, and writes, comes from the function's rows.
TEST(Batched, FactoredTransformTakesTheJacobiansAFunctionWrites)
{
    auto const prior = makePrior();
    auto const affine = Emrys::affine(Emrys::path<Velocity>, Emrys::path<SpecificForce>);
    auto const shared = Emrys::affine(Emrys::shared(Emrys::path<Velocity>), Emrys::shared(Emrys::path<SpecificForce>));
    auto const check = [&](auto const & method) {
        stepCalls = 0;
        auto const propagated =
            Emrys::propagate(method, prior, batchedForcedModelWithJacobians(shared), 0.5, accelerometerReading());
        EXPECT_EQ(stepCalls, 1);
        expectSameGaussian(
            propagated,
            Emrys::propagate(method, prior, forcedModel(affine), 0.5, accelerometerReading())
        );
    };
    check(Emrys::methods::unscented());
}

// A batched process model propagates as its per-point form does under every method, by autodiff and
// with the shared Jacobian of a linear function.
TEST(Batched, ProcessModelMatchesItsPerPointFormUnderEachKindOfMethod)
{
    auto const prior = makePrior();
    auto const check = [&](auto const & method) {
        auto const expected = Emrys::propagate(method, prior, velocityModel(), 0.5);
        expectSameGaussian(Emrys::propagate(method, prior, batchedVelocityModel(), 0.5), expected);
        expectSameGaussian(
            Emrys::propagate(method, prior, batchedVelocityModel(Emrys::batched(), Emrys::writesJacobians()), 0.5),
            expected
        );
    };
    check(Emrys::methods::linearized());
    check(Emrys::methods::unscented());
}
