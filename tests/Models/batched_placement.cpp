// Batched functions composed and placed ([batched-functions], [model-placement]): a composition calls its batched
// part once per transform and onEach() a batched model once over its repetitions, both forwarding their parts'
// Jacobians, a model that shares its Jacobians is placed on each repetition, and a placed measurement model calls its
// function once.

#include "Models/batched_problem.h"

using namespace EmrysTest::Batched;

namespace
{

// A Gaussian over a state of n coordinates, its covariance with the correlations of makePrior()'s.
template <typename S>
GaussianParams<S>
spreadPrior(S const & space)
{
    Eigen::Index const n = Emrys::valueDimension(space);
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    Eigen::MatrixXd cov = 0.5 * Eigen::MatrixXd::Identity(n, n);
    for (Eigen::Index i = 0; i + 1 < n; ++i)
    {
        cov(i, i + 1) = cov(i + 1, i) = 0.1;
    }
    return GaussianParams<S>{space, mean, cov};
}

}  // namespace

// A blockwise model calls a batched part once over its rows of the unscented transform's points and its
// other part at each point: the formation has eight coordinates, so 2 * 8 + 1 points, and propagates as
// the blockwise model of per-point parts does.
TEST(Batched, ACompositionCallsItsBatchedPartOncePerTransform)
{
    auto const prior = spreadPrior(Formation{});
    auto const byPoint = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::on<Wing>(velocityModel()));
    auto const byBatch = Emrys::blockwise(Emrys::on<Lead>(batchedVelocityModel()), Emrys::on<Wing>(velocityModel()));
    auto const expected = Emrys::propagate(Emrys::methods::unscented(), prior, byPoint, 0.5);
    stepCalls = 0;
    stepColumns = 0;
    auto const propagated = Emrys::propagate(Emrys::methods::unscented(), prior, byBatch, 0.5);
    EXPECT_EQ(stepCalls, 1);
    EXPECT_EQ(stepColumns, 17);
    expectSameGaussian(propagated, expected);
}

// A blockwise model of batched parts that write their Jacobians forwards them ([batched-functions]): it is
// never differentiated, under Linearized or the factored unscented transform, and propagates as the
// blockwise model of per-point parts does, whether its parts write each block once, shared, or at each
// column.
TEST(Batched, ACompositionForwardsItsPartsJacobians)
{
    auto const prior = spreadPrior(Formation{});
    auto const byPoint = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::on<Wing>(velocityModel()));
    auto const check = [&](auto const & byBatch) {
        static_assert(std::is_same_v<
                      Emrys::internal::BatchMark<typename std::remove_cvref_t<decltype(byBatch)>::FunctionType>,
                      Emrys::internal::PerColumn>);
        auto const method = [&](auto const & m, char const * name) {
            SCOPED_TRACE(name);
            dualStepCalls = 0;
            auto const propagated = Emrys::propagate(m, prior, byBatch, 0.5);
            EXPECT_EQ(dualStepCalls, 0);
            expectSameGaussian(propagated, Emrys::propagate(m, prior, byPoint, 0.5));
        };
        method(Emrys::methods::linearized(), "linearized");
        method(Emrys::methods::unscented(), "unscented");
    };
    {
        SCOPED_TRACE("shared");
        check(
            Emrys::blockwise(
                Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(), Emrys::writesJacobians())),
                Emrys::on<Wing>(batchedVelocityModel(Emrys::batched(), Emrys::writesJacobians()))
            )
        );
    }
    {
        SCOPED_TRACE("per column");
        check(Emrys::blockwise(Emrys::on<Lead>(columnVelocityModel()), Emrys::on<Wing>(columnVelocityModel())));
    }
}

// onEach() calls a batched model once over every repetition's columns of the transform's points: three escorts
// and a lead, sixteen coordinates, so one call of 3 * (2 * 16 + 1) columns. The flight's size is a run-time count,
// so the transform first sizes its output by the function at the mean, a call of one column per repetition, in
// one call too.
TEST(Batched, OnEachCallsABatchedModelOnceOverItsRepetitions)
{
    auto const flight = Flight{Lead{}, Escorts{Craft{}, 3}};
    auto const prior = spreadPrior(flight);
    auto const byPoint = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::onEach<Escorts>(velocityModel()));
    auto const byBatch =
        Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::onEach<Escorts>(batchedVelocityModel()));
    auto const expected = Emrys::propagate(Emrys::methods::unscented(), prior, byPoint, 0.5);
    stepCalls = 0;
    stepColumns = 0;
    auto const propagated = Emrys::propagate(Emrys::methods::unscented(), prior, byBatch, 0.5);
    EXPECT_EQ(stepCalls, 1 + 1);
    EXPECT_EQ(stepColumns, 3 * 33 + 3);
    expectSameGaussian(propagated, expected);
}

// onEach() forwards the Jacobians its batched model writes, each repetition's into its rows of the
// repeated block ([batched-functions]): the flight is never differentiated, and propagates as the
// per-point models do.
TEST(Batched, OnEachForwardsItsModelsJacobians)
{
    auto const flight = Flight{Lead{}, Escorts{Craft{}, 3}};
    auto const prior = spreadPrior(flight);
    auto const byPoint = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::onEach<Escorts>(velocityModel()));
    auto const byBatch =
        Emrys::blockwise(Emrys::on<Lead>(columnVelocityModel()), Emrys::onEach<Escorts>(columnVelocityModel()));
    static_assert(
        std::is_same_v<Emrys::internal::BatchMark<typename decltype(byBatch)::FunctionType>, Emrys::internal::PerColumn>
    );
    auto const check = [&](auto const & method, char const * name) {
        SCOPED_TRACE(name);
        dualStepCalls = 0;
        auto const propagated = Emrys::propagate(method, prior, byBatch, 0.5);
        EXPECT_EQ(dualStepCalls, 0);
        expectSameGaussian(propagated, Emrys::propagate(method, prior, byPoint, 0.5));
    };
    check(Emrys::methods::linearized(), "linearized");
    check(Emrys::methods::unscented(), "unscented");
}

// onEach() of a batched model whose affine() names the velocity alone: the factored unscented transform spreads its
// points over the positions and asks each repetition for the Jacobian of its velocity alone, so the calls at the points
// do not ask for its position's, and the linear model propagates as the per-point models do.
TEST(Batched, OnEachAsksForTheJacobiansOfTheAffineBlocksAlone)
{
    auto const flight = Flight{Lead{}, Escorts{Craft{}, 3}};
    auto const prior = spreadPrior(flight);
    int positionUnasked = 0;
    auto const velocityAffine = Emrys::processModel(
        [&positionUnasked](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
            Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
            velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
            velocity.bottomRows<2>().setIdentity();
            Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
            position.topRows<2>().setIdentity();
            positionUnasked += Emrys::wantsJacobian<Position>(y) ? 0 : 1;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y, j) = position.cast<T>();
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y, j) = velocity.cast<T>();
                }
            }
        },
        Emrys::batched(),
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        Emrys::affine(Emrys::path<Velocity>)
    );
    auto const byPoint = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::onEach<Escorts>(velocityModel()));
    auto const byBatch = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::onEach<Escorts>(velocityAffine));
    auto const propagated = Emrys::propagate(Emrys::methods::unscented(), prior, byBatch, 0.5);
    EXPECT_GT(positionUnasked, 0);
    expectSameGaussian(propagated, Emrys::propagate(Emrys::methods::unscented(), prior, byPoint, 0.5));
}

// onEach() places a model whose affine() names shared(path<Name>) ([affine-coordinates]): the model
// shares the Jacobian of every block of a repetition, so the placed model shares the repeated block's,
// which each repetition writes once; the flight is never differentiated, and propagates as the per-point
// models do.
TEST(Batched, OnEachPlacesAModelThatSharesItsJacobians)
{
    auto const flight = Flight{Lead{}, Escorts{Craft{}, 3}};
    auto const prior = spreadPrior(flight);
    auto const placed = Emrys::onEach<Escorts>(batchedVelocityModel(Emrys::batched(), Emrys::writesJacobians()));
    using Shared =
        typename decltype(placed)::template NamedArgumentType<Emrys::internal::NamedArgumentKind::sharedJacobians>;
    static_assert(Emrys::internal::sharedNames<Shared, Escorts>);
    auto const byPoint = Emrys::blockwise(Emrys::on<Lead>(velocityModel()), Emrys::onEach<Escorts>(velocityModel()));
    auto const byBatch =
        Emrys::blockwise(Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(), Emrys::writesJacobians())), placed);
    auto const check = [&](auto const & method, char const * name) {
        SCOPED_TRACE(name);
        dualStepCalls = 0;
        auto const propagated = Emrys::propagate(method, prior, byBatch, 0.5);
        EXPECT_EQ(dualStepCalls, 0);
        expectSameGaussian(propagated, Emrys::propagate(method, prior, byPoint, 0.5));
    };
    check(Emrys::methods::linearized(), "linearized");
    check(Emrys::methods::unscented(), "unscented");
}

// A measurement model placed on a block calls its batched function once over the transform's points,
// reading the lead's position, two coordinates, so 2 * 2 + 1 points.
TEST(Batched, APlacedMeasurementModelCallsItsFunctionOnce)
{
    auto const prior = spreadPrior(Formation{});
    auto const z = Eigen::Matrix<double, 1, 1>{2.4};
    auto const expected = Emrys::update(prior, observe(Emrys::methods::unscented(), Emrys::on<Lead>(rangeModel()), z));
    ASSERT_TRUE(expected);
    rangeCalls = 0;
    rangeColumns = 0;
    auto const updated =
        Emrys::update(prior, observe(Emrys::methods::unscented(), Emrys::on<Lead>(batchedRangeModel()), z));
    ASSERT_TRUE(updated);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 5);
    expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
}
