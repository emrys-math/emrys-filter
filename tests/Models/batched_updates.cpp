// Batched functions in the updates ([batched-functions]; Models/Batched.h): the likelihoods with an uncertain input
// and the factored measurement update call the function once, with constant items, given a block, and in a hybrid
// particle's mode, once per transform.

#include "Models/batched_problem.h"

using namespace EmrysTest::Batched;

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
