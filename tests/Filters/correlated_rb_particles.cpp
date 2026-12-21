// RbParticleFilter::step() with an uncertain input, carried in each particle's Gaussian over the rest
// (decisions.md [carried-inputs], [filled-in-details]): the position is sampled and the velocity Gaussian, and the
// step equals, to rounding, the step of a Rao-Blackwellized filter built by hand over the state with the input
// appended as a block of the rest, from the same draws: the odometry that drives the velocity and enters the
// measurement, and the process noise correlated with the measurement's, under both covariance forms, and a
// fixed-step model whose noise is kept. Over many particles the step approaches the Kalman filter that carries the
// input. Headers under test: Filters/RbParticleFilter.h, Filters/CarriedInputs.h.

#include "correlated_inputs_problem.h"

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>

#include <gtest/gtest.h>

#include <random>

using namespace EmrysTest::CorrelatedInputs;

using Emrys::drawParticleGaussian;
using Emrys::FixedStepModel;
using Emrys::PerPointCovariance;
using Emrys::RbParticleFilter;
using Emrys::SharedCovariance;

namespace
{

// The prior with the input appended, independent of the state: the state the filter built by hand starts from.
template <typename Input>
GaussianParams<Composite<Position, Velocity, typename Input::SpaceType>>
appendedPrior(Input const & input)
{
    using Appended = Composite<Position, Velocity, typename Input::SpaceType>;
    auto const prior = makePrior();
    Eigen::Index const n = input.differenceDimension();
    Eigen::VectorXd mean(2 + n);
    mean << prior.mean(), input.mean();
    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(2 + n, 2 + n);
    cov.topLeftCorner<2, 2>() = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    cov.bottomRightCorner(n, n) = input.covarianceLower().template selfadjointView<Eigen::Lower>();
    return {Appended{}, mean, cov};
}

// The filter that carries input and the one built by hand over the state with it appended agree after one step from
// the same draws: the particles, their weights, each particle's Gaussian over the velocity, and the log-likelihood.
template <typename Carried, typename ByHand, typename Stepped, typename SteppedByHand>
void
expectSameStep(
    Carried const & carried,
    ByHand const & byHand,
    Stepped const & stepped,
    SteppedByHand const & steppedByHand,
    char const * name
)
{
    ASSERT_TRUE(stepped.has_value()) << name;
    ASSERT_TRUE(steppedByHand.has_value()) << name;
    EXPECT_NEAR(stepped->logLikelihood(), steppedByHand->logLikelihood(), 1e-9) << name;
    auto const & state = carried.state();
    auto const & appended = byHand.state();
    ASSERT_EQ(state.size(), appended.size()) << name;
    EXPECT_LT((state.logWeights() - appended.logWeights()).abs().maxCoeff(), 1e-9) << name;
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        EXPECT_NEAR(state.particle(i)(0), appended.particle(i)(0), 1e-9) << name << ", particle " << i;
        auto const conditional = state.conditional(i);
        auto const joint = appended.conditional(i);
        EXPECT_NEAR(conditional.mean()(0), joint.mean()(0), 1e-9) << name << ", particle " << i;
        EXPECT_NEAR(conditional.covarianceLower()(0, 0), joint.covarianceLower()(0, 0), 1e-9)
            << name << ", particle " << i;
    }
}

// One step of the filter carrying input through model, against the filter built by hand over the appended state with
// byHandModel, under the covariance form Covariance, from the same seed.
template <typename Covariance, typename Model, typename ByHandModel, typename Measurement, typename Input>
void
expectStepAsByHand(
    Model const & model,
    ByHandModel const & byHandModel,
    Measurement const & measurement,
    Input const & input,
    char const * name
)
{
    auto carriedRng = std::mt19937_64{11};
    auto byHandRng = std::mt19937_64{11};
    auto carried = RbParticleFilter{model, drawParticleGaussian<Position, Covariance>(makePrior(), 50, carriedRng)};
    auto byHand =
        RbParticleFilter{byHandModel, drawParticleGaussian<Position, Covariance>(appendedPrior(input), 50, byHandRng)};
    if constexpr (Emrys::isFixedStep<Model>)
    {
        auto const stepped = carried.step(measurement, carriedRng, input);
        auto const steppedByHand = byHand.step(measurement, byHandRng);
        expectSameStep(carried, byHand, stepped, steppedByHand, name);
    }
    else
    {
        auto const stepped = carried.step(timeStep, measurement, carriedRng, input);
        auto const steppedByHand = byHand.step(timeStep, measurement, byHandRng);
        expectSameStep(carried, byHand, stepped, steppedByHand, name);
    }
}

template <typename Covariance>
void
expectEveryStepAsByHand(char const * form)
{
    auto const guided = Emrys::observe(methods::linearized(), slip, reading);
    // The filter built by hand holds each input constant over the step, as the carrying step does.
    auto const holding = [](auto const & model, auto tag) {
        return Emrys::blockwise(model, Emrys::Constant<decltype(tag)>{});
    };
    expectStepAsByHand<Covariance>(driven, holding(driven, Odometry{}), guided, odometry, form);
    expectStepAsByHand<Covariance>(
        processNoisy,
        holding(processNoisy, ProcessNoise{}),
        Emrys::observe(methods::linearized(), regressedFix(), reading),
        processNoise(),
        form
    );
    Eigen::Matrix2d const q{{0.02, 0.005}, {0.005, 0.03}};
    using Appended = Composite<Position, Velocity, Odometry>;
    expectStepAsByHand<Covariance>(
        FixedStepModel{drivenWith(q), State{}, timeStep},
        FixedStepModel{holding(drivenWith(q), Odometry{}), Appended{}, timeStep},
        guided,
        odometry,
        form
    );
}

}  // namespace

TEST(CorrelatedRbParticles, TheStepIsTheFilterOverTheStateWithTheInputAppended)
{
    expectEveryStepAsByHand<SharedCovariance>("shared covariance");
    expectEveryStepAsByHand<PerPointCovariance>("per-point covariance");
}

// Over many particles the step approaches the Kalman filter on the state augmented with the odometry.
TEST(CorrelatedRbParticles, TheStepApproachesTheKalmanFilter)
{
    auto rng = std::mt19937_64{12};
    auto filter = RbParticleFilter{driven, drawParticleGaussian<Position>(makePrior(), 5000, rng)};
    auto const stepped = filter.step(timeStep, Emrys::observe(methods::linearized(), slip, reading), rng, odometry);
    ASSERT_TRUE(stepped.has_value());
    ASSERT_TRUE(stepped->accepted);
    auto const density = filter.state().toDensity();
    ASSERT_TRUE(density.has_value());
    auto const moments = density->collapsed().moments();
    auto const expected = augmentedReference();
    Eigen::Vector2d const mean = moments.mean();
    Eigen::Matrix2d const cov = moments.covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const expectedCov = expected.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((mean - expected.mean()).cwiseAbs().maxCoeff(), 0.05) << mean.transpose();
    EXPECT_LT((cov - expectedCov).cwiseAbs().maxCoeff(), 0.05) << cov;
}
