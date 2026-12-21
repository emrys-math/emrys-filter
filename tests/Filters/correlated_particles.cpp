// ParticleFilter::step() with an uncertain input, carried in each particle's draws (decisions.md [carried-inputs]):
// with a measurement affine in the state and the input and Gaussian noise, the guided proposal over the draws of the
// process noise and the input is the optimal one of Saha and Gustafsson (2012), Corollary 4, so a particle's weight is
// the predictive likelihood of the reading given the state it moved from, computed here in plain Eigen, for an
// odometry reading that drives the velocity and enters the measurement, for process noise correlated with the
// measurement's, and under a fixed-step model with noise of its own. Over many particles, the guided and the prior
// proposal (their Corollary 3) both approach the Kalman filter on the state with the input appended, and the filter
// whose gain takes the noises' cross-covariance. Headers under test: Filters/ParticleFilter.h,
// Filters/CarriedInputs.h.

#include "correlated_inputs_problem.h"

#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ParticleFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

using namespace EmrysTest::CorrelatedInputs;

using Emrys::ParticleFilter;
using Emrys::ParticleSet;

namespace
{

ParticleSet<State>
drawParticles(int count, std::mt19937_64 & rng)
{
    auto const prior = makePrior();
    return ParticleSet<State>{Emrys::drawSamples(prior.toDensity().value(), count, rng)};
}

// The log of N(z; mean, variance) for a scalar z.
double
logNormal(double z, double mean, double variance)
{
    double const offset = z - mean;
    return -0.5 * offset * offset / variance - 0.5 * std::log(2 * std::numbers::pi * variance);
}

// The weights after a guided step from before, when each particle's predictive reading is N(f(x) + offset, variance)
// with f(x) the position moved without noise: the log-likelihood is the log of their mean, and each log-weight the
// predictive's less it.
template <typename Filter, typename Result>
void
expectPredictiveWeights(
    Filter const & filter,
    Result const & stepped,
    ParticleSet<State> const & before,
    double offset,
    double variance,
    char const * name
)
{
    ASSERT_TRUE(stepped.has_value()) << name;
    ASSERT_TRUE(stepped->accepted) << name;
    Eigen::ArrayXd expected(before.size());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        Eigen::Vector2d const x = before.state(i);
        expected(i) = logNormal(reading(0), x(0) + timeStep * x(1) + offset, variance);
    }
    double const logMean = std::log(expected.exp().mean());
    EXPECT_NEAR(stepped->logLikelihood(), logMean, 1e-9) << name;
    Eigen::ArrayXd const weights = expected - logMean - std::log(double(before.size()));
    EXPECT_LT((filter.state().logWeights() - weights).abs().maxCoeff(), 1e-9) << name;
}

// The particles' weighted moments near expected, to within what count particles allow.
template <typename Filter>
void
expectMomentsNear(Filter const & filter, GaussianParams<State> const & expected, char const * name)
{
    auto const moments = filter.state().moments();
    ASSERT_TRUE(moments.has_value()) << name;
    Eigen::Vector2d const mean = moments->mean();
    Eigen::Matrix2d const cov = moments->covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const expectedCov = expected.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_LT((mean - expected.mean()).cwiseAbs().maxCoeff(), 0.05) << name << "\n" << mean.transpose();
    EXPECT_LT((cov - expectedCov).cwiseAbs().maxCoeff(), 0.05) << name << "\n" << cov;
}

}  // namespace

// The odometry drives the velocity and not the position the reading sees, so a particle's predictive reading is its
// position moved, plus half the odometry and the sensor's noise: N(f(x) + 0.5 * 0.25, 0.25 * 0.4 + 0.2).
TEST(CorrelatedParticles, TheGuidedStepWeighsByThePredictiveOfTheStateMovedFrom)
{
    auto seed = std::mt19937_64{1};
    auto const before = drawParticles(300, seed);
    auto filter = ParticleFilter{driven, before};
    auto rng = std::mt19937_64{2};
    auto const stepped = filter.step(timeStep, Emrys::observe(methods::linearized(), slip, reading), rng, odometry);
    expectPredictiveWeights(filter, stepped, before, 0.125, 0.25 * 0.4 + 0.2, "odometry");
}

// With the noises taken apart by regressedFix(), the reading is the position moved plus w_0 + S^T Q^{-1} w and the
// sensor's own noise, whose variance is Q_00 + 2 S_0 + R, the predictive of the correlated noises.
TEST(CorrelatedParticles, TheGuidedStepWeighsCorrelatedNoisesByTheirPredictive)
{
    auto seed = std::mt19937_64{3};
    auto const before = drawParticles(300, seed);
    auto filter = ParticleFilter{processNoisy, before};
    auto rng = std::mt19937_64{4};
    auto const stepped =
        filter.step(timeStep, Emrys::observe(methods::linearized(), regressedFix(), reading), rng, processNoise());
    double const variance = processCovariance()(0, 0) + 2 * crossCovariance()(0) + fixVariance();
    expectPredictiveWeights(filter, stepped, before, 0.0, variance, "correlated noises");
}

// A fixed-step model with noise of its own adds that noise's position variance to the predictive.
TEST(CorrelatedParticles, AFixedStepModelAddsItsNoiseToThePredictive)
{
    Eigen::Matrix2d const q{{0.02, 0.005}, {0.005, 0.03}};
    auto seed = std::mt19937_64{5};
    auto const before = drawParticles(300, seed);
    auto filter = ParticleFilter{Emrys::fixedStep(drivenWith(q), timeStep), before};
    auto rng = std::mt19937_64{6};
    auto const stepped = filter.step(Emrys::observe(methods::linearized(), slip, reading), rng, odometry);
    expectPredictiveWeights(filter, stepped, before, 0.125, q(0, 0) + 0.25 * 0.4 + 0.2, "fixed step");
}

// Over many particles both proposals approach the Kalman filter that carries the input: the odometry's, against the
// filter on the state augmented with it, and the correlated noises', against the filter whose gain takes their
// cross-covariance.
TEST(CorrelatedParticles, BothProposalsApproachTheKalmanFilter)
{
    int const count = 20000;
    auto const check = [&](auto const & model,
                           auto const & measurement,
                           auto const & input,
                           auto const & expected,
                           char const * name) {
        auto seed = std::mt19937_64{7};
        auto filter = ParticleFilter{model, drawParticles(count, seed)};
        auto rng = std::mt19937_64{8};
        auto const stepped = filter.step(timeStep, measurement, rng, input);
        ASSERT_TRUE(stepped.has_value()) << name;
        ASSERT_TRUE(stepped->accepted) << name;
        expectMomentsNear(filter, expected, name);
    };
    check(driven, Emrys::observe(methods::linearized(), slip, reading), odometry, augmentedReference(), "guided");
    check(driven, Emrys::observe(slip, reading), odometry, augmentedReference(), "prior");
    check(
        processNoisy,
        Emrys::observe(methods::linearized(), regressedFix(), reading),
        processNoise(),
        crossCovarianceReference(),
        "correlated noises, guided"
    );
    check(
        processNoisy,
        Emrys::observe(regressedFix(), reading),
        processNoise(),
        crossCovarianceReference(),
        "correlated noises, prior"
    );
}
