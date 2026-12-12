// methods::dividedDifference() in the particle filters ([divided-difference-methods], [published-compositions]). DD1
// over a function quadratic in the inputs is Linearized, its central differences being the Jacobian at the mean, so a
// Rao-Blackwellized update by a fix quadratic in the rest equals Linearized's per particle, with its log-likelihoods; a
// Rao-Blackwellized propagation through a process model quadratic in the rest moves the particles and their Gaussians
// as Linearized's does from the same draws, and under DD2 differs from it by the curvature; and a particle filter's
// step guided by the quadratic fix under DD1 is the Linearized step, while one guided by it under DD2 runs. Headers
// under test: Filters/ParticleFilter.h and Filters/RbParticleFilter.h, through Models/Measurement.h and
// Models/ProcessModel.h.

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "Models/second_order_problem.h"

using namespace EmrysTest::SecondOrderProblem;

using Emrys::drawParticleGaussian;
using Emrys::ParticleFilter;
using Emrys::ParticleSet;
using Emrys::PerPointCovariance;
using Emrys::RbParticleFilter;

namespace methods = Emrys::methods;

// With the velocity sampled, the fix quadratic in the position is quadratic in the rest, and each particle's Gaussian
// takes Linearized's update under DD1.
TEST(DividedDifferenceParticles, ARaoBlackwellizedUpdateByDd1IsLinearizedPerParticle)
{
    Eigen::Vector2d const z{3.0, -1.0};
    auto rng = std::mt19937_64{4};
    auto const prior = drawParticleGaussian<Velocity, PerPointCovariance>(makeInitial(), 5, rng);
    auto first = RbParticleFilter{makeModel(), prior};
    auto linearized = RbParticleFilter{makeModel(), prior};
    auto const byFirst = first.update(observe(methods::dividedDifference<1>(), quadraticFixModel(), z));
    auto const byLinearized = linearized.update(observe(methods::linearized(), quadraticFixModel(), z));
    ASSERT_TRUE(byFirst && byLinearized);
    for (Eigen::Index i = 0; i < 5; ++i)
    {
        EXPECT_NEAR(byFirst->logLikelihoods()(i), byLinearized->logLikelihoods()(i), 1e-12) << i;
        EXPECT_LT((first.state().conditional(i).mean() - linearized.state().conditional(i).mean()).norm(), 1e-12) << i;
        EXPECT_LT(
            (first.state().conditional(i).covarianceLower() - linearized.state().conditional(i).covarianceLower())
                .norm(),
            1e-12
        ) << i;
    }
}

// With the position sampled, the drift quadratic in the velocity is quadratic in the rest: from the same draws the
// propagation by DD1 is Linearized's, and DD2's Gaussians differ from it by the curvature.
TEST(DividedDifferenceParticles, ARaoBlackwellizedPropagationTakesTheDifferences)
{
    auto const run = [](auto const & method) {
        auto seed = std::mt19937_64{5};
        auto filter = RbParticleFilter{
            quadraticDrift(),
            drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 20, seed),
            method
        };
        auto rng = std::mt19937_64{6};
        filter.propagate(timeStep, rng);
        filter.propagate(timeStep, rng);
        return filter.state();
    };
    auto const first = run(methods::dividedDifference<1>());
    auto const second = run(methods::dividedDifference<2>());
    auto const linearized = run(methods::linearized());
    EXPECT_TRUE(first.particles().states().isApprox(linearized.particles().states(), 1e-10));
    double difference = 0;
    for (Eigen::Index i = 0; i < first.size(); ++i)
    {
        EXPECT_LT((first.conditional(i).mean() - linearized.conditional(i).mean()).norm(), 1e-10) << i;
        EXPECT_LT((first.conditional(i).covarianceLower() - linearized.conditional(i).covarianceLower()).norm(), 1e-10)
            << i;
        difference += (second.conditional(i).covarianceLower() - linearized.conditional(i).covarianceLower()).norm();
    }
    EXPECT_GT(difference, 1e-6);
}

namespace
{

ParticleSet<State>
drawParticles(int count, std::mt19937_64 & rng)
{
    auto const initial = makeInitial();
    return ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), count, rng)};
}

}  // namespace

// A particle filter's step guided by the quadratic fix under DD1 proposes as Linearized does, so the same draws give
// the same particles and log-likelihood; under DD2 it runs and keeps its particles finite.
TEST(DividedDifferenceParticles, AParticleFilterProposesByTheDifferences)
{
    auto seed = std::mt19937_64{7};
    auto const particles = drawParticles(200, seed);
    auto first = ParticleFilter{makeModel(), particles};
    auto linearized = ParticleFilter{makeModel(), particles};
    auto a = std::mt19937_64{8};
    auto b = std::mt19937_64{8};
    auto const byFirst =
        first.step(timeStep, observe(methods::dividedDifference<1>(), quadraticFixModel(), fixAt(1)), a);
    auto const byLinearized =
        linearized.step(timeStep, observe(methods::linearized(), quadraticFixModel(), fixAt(1)), b);
    ASSERT_TRUE(byFirst && byLinearized);
    EXPECT_NEAR(byFirst->logLikelihood(), byLinearized->logLikelihood(), 1e-10);
    EXPECT_TRUE(first.state().states().isApprox(linearized.state().states(), 1e-10));

    auto second = ParticleFilter{makeModel(), particles};
    auto const bySecond =
        second.step(timeStep, observe(methods::dividedDifference<2>(), quadraticFixModel(), fixAt(2)), a);
    ASSERT_TRUE(bySecond);
    EXPECT_TRUE(std::isfinite(bySecond->logLikelihood()));
    EXPECT_TRUE(second.state().states().allFinite());
}
