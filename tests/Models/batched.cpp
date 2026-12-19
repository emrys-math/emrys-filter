// Batched functions in the transforms ([batched-functions]; Models/Batched.h, Models/Transform.h): BatchedOutput lays
// out the Jacobians it is given storage for by block, only the blocks wanted; and the sigma-point transforms, the
// factored one and the iterated posterior linearization filter's included, call a batched model once over their
// points, with constant items, given a block, in a hybrid particle's mode, in a composition and under onEach(), which
// forward their parts' Jacobians, and placed. The filters that weight by a likelihood are in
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

// The likelihood at points of a batched function with an uncertain input it is affine in calls it once
// over the points, with its Jacobian in the input by autodiff or as it writes it, and widens the noise
// by the input's covariance as the per-point linearization does.
TEST(Batched, LikelihoodsWithAnUncertainInputCallTheFunctionOnce)
{
    using Biased = Composite<Position, Velocity>;
    auto const particles = makeParticles(200, 29);
    auto const z = Eigen::Matrix<double, 1, 1>{3.2};
    auto const bias = GaussianParams<RangeBias>{Eigen::Matrix<double, 1, 1>{0.1}, Eigen::Matrix<double, 1, 1>{0.04}};
    Eigen::ArrayXd const expected =
        Emrys::logLikelihoods(observe(biasedRangeModel(), z, bias), Biased{}, particles.states());
    auto const check = [&](auto const & model) {
        rangeCalls = 0;
        rangeColumns = 0;
        Eigen::ArrayXd const batched = Emrys::logLikelihoods(observe(model, z, bias), Biased{}, particles.states());
        EXPECT_EQ(rangeCalls, 1);
        EXPECT_EQ(rangeColumns, 200);
        EXPECT_LT((batched - expected).abs().maxCoeff(), 1e-12);
    };
    check(batchedBiasedRangeModel());
    check(batchedBiasedRangeModel(Emrys::batched(), Emrys::writesJacobians()));
}

// A Kalman update by a sigma-point method factors the bias out of a batched function in one call,
// with the Jacobian in it by autodiff or as the function writes it, as the per-point form does.
TEST(Batched, FactoredMeasurementUpdateCallsTheFunctionOnce)
{
    auto const prior = makePrior();
    auto const z = Eigen::Matrix<double, 1, 1>{3.9};
    auto const bias = GaussianParams<RangeBias>{Eigen::Matrix<double, 1, 1>{0.1}, Eigen::Matrix<double, 1, 1>{0.04}};
    auto const expected = Emrys::update(prior, observe(Emrys::methods::unscented(), biasedRangeModel(), z, bias));
    ASSERT_TRUE(expected);
    auto const check = [&](auto const & model) {
        rangeCalls = 0;
        rangeColumns = 0;
        auto const updated = Emrys::update(prior, observe(Emrys::methods::unscented(), model, z, bias));
        ASSERT_TRUE(updated);
        EXPECT_EQ(rangeCalls, 1);
        EXPECT_EQ(rangeColumns, 5);
        expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
    };
    check(batchedBiasedRangeModel());
    check(batchedBiasedRangeModel(Emrys::batched(), Emrys::writesJacobians()));
}

// A batched function takes constant items in affine() ([affine-coordinates], [batched-functions]):
// the range alone, batched, with on<RangeBias>(1), updates as the range plus its bias per point, in one
// call of the batch under a sigma-point method, with and without the Jacobians it writes, and under
// Linearized.
TEST(Batched, ABatchedFunctionTakesConstantItems)
{
    auto const prior = makePrior();
    auto const z = Eigen::Matrix<double, 1, 1>{3.9};
    auto const bias = GaussianParams<RangeBias>{Eigen::Matrix<double, 1, 1>{0.1}, Eigen::Matrix<double, 1, 1>{0.04}};
    auto const check = [&](auto const & model, auto const & method, bool once) {
        auto const expected = Emrys::update(prior, observe(method, biasedRangeModel(), z, bias));
        ASSERT_TRUE(expected);
        rangeCalls = 0;
        auto const updated = Emrys::update(prior, observe(method, model, z, bias));
        ASSERT_TRUE(updated);
        if (once)
        {
            EXPECT_EQ(rangeCalls, 1);
        }
        expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
    };
    check(constantBiasRangeModel(), Emrys::methods::unscented(), true);
    check(constantBiasRangeModel(Emrys::batched(), Emrys::writesJacobians()), Emrys::methods::unscented(), true);
    check(constantBiasRangeModel(), Emrys::methods::linearized(), false);
    check(constantBiasRangeModel(Emrys::batched(), Emrys::writesJacobians()), Emrys::methods::linearized(), false);
}

// An update given a block, as a Rao-Blackwellized filter's conditional Gaussian takes it, calls a
// batched measurement model once over the transform's points: the rest is Velocity, two coordinates,
// so the unscented transform has 2 * 2 + 1 points.
TEST(Batched, AnUpdateGivenABlockCallsAMeasurementModelOnce)
{
    using Rest = Emrys::ParticleGaussianParams<State, Position>::RestSpace;
    auto const prior =
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, -0.2}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const z = Eigen::Matrix<double, 1, 1>{3.1};
    auto const known = Eigen::Vector2d{3.0, 1.0};
    auto const position = Emrys::given<Position>(State{}, known);
    auto const expected = Emrys::update(prior, observe(Emrys::methods::unscented(), rangeModel(), z), position);
    ASSERT_TRUE(expected);
    rangeCalls = 0;
    rangeColumns = 0;
    auto const updated = Emrys::update(prior, observe(Emrys::methods::unscented(), batchedRangeModel(), z), position);
    ASSERT_TRUE(updated);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 5);
    expectSameGaussian(updated->branches.front().posterior, expected->branches.front().posterior);
    EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-12);
}

namespace
{

struct Steady
{};

struct Drifting
{};

// Two modes of one dynamics, so that a batched switching model can be matched against a per-point one.
struct Mode : Emrys::Named<Steady, Drifting>
{};

}  // namespace

// Under a switching model of batched modes, a Rao-Blackwellized particle filter propagates each
// particle's hybrid by one call per mode and particle over the unscented transform's points, the rest
// being Velocity's two coordinates, and moves the particles and their hybrids as the per-point modes
// do from the same generator.
TEST(Batched, HybridParticlesCallABatchedModeOncePerTransform)
{
    using Rest = Emrys::ParticleGaussianParams<State, Position>::RestSpace;
    auto const hybrid = Emrys::HybridGaussianParams<Rest, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.6, 0.4}),
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, -0.2}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}}
    };
    auto const positions = Eigen::Matrix<double, 2, 5>{{-3, 0, 2, 5, -1}, {1, -2, 0, 3, 4}};
    auto const state = Emrys::particleGaussian<Position>(State{}, ParticleSet<Position>{positions}, hybrid);
    auto const chain = Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.2);
    auto byPoint = Emrys::RbParticleFilter{
        chain,
        Emrys::byMode<Mode>(Emrys::when<Steady>(velocityModel()), Emrys::when<Drifting>(velocityModel())),
        state,
        Emrys::methods::unscented()
    };
    auto byBatch = Emrys::RbParticleFilter{
        chain,
        Emrys::byMode<Mode>(Emrys::when<Steady>(batchedVelocityModel()), Emrys::when<Drifting>(batchedVelocityModel())),
        state,
        Emrys::methods::unscented()
    };
    auto first = std::mt19937_64{31};
    auto second = std::mt19937_64{31};
    ASSERT_TRUE(byPoint.propagate(0.5, first));
    stepCalls = 0;
    stepColumns = 0;
    ASSERT_TRUE(byBatch.propagate(0.5, second));
    EXPECT_EQ(stepCalls, 2 * 5);
    EXPECT_EQ(stepColumns, 2 * 5 * 5);
    for (Eigen::Index i = 0; i < 5; ++i)
    {
        EXPECT_TRUE(byBatch.state().particle(i).isApprox(byPoint.state().particle(i), 1e-12)) << i;
        auto const batched = byBatch.state().conditional(i).toDensity()->collapsed();
        auto const pointwise = byPoint.state().conditional(i).toDensity()->collapsed();
        expectSameGaussian(batched, pointwise);
    }
}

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
