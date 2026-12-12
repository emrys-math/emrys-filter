// methods::secondOrder() in the particle filters ([second-order-methods], [published-compositions]): a
// Rao-Blackwellized update by a fix quadratic in the rest gives each particle the closed-form second-order update of
// its Gaussian, with its log-likelihood, whether the fix's Hessians are differentiated or written; a Rao-Blackwellized
// propagation through a process model quadratic in the rest moves the particles and their Gaussians alike whether the
// step's Hessians are differentiated or written; and a particle filter's step guided by a fix that is a function affine
// in the position, whose Hessians are zero, is the Linearized step, while one guided by the quadratic fix runs. Headers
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
// over the position takes the closed-form second-order update, from the Hessians differentiated or written.
TEST(SecondOrderParticles, ARaoBlackwellizedUpdateIsTheClosedFormPerParticle)
{
    Eigen::Vector2d const z{3.0, -1.0};
    auto const check = [&](auto const & model) {
        auto rng = std::mt19937_64{4};
        auto filter =
            RbParticleFilter{makeModel(), drawParticleGaussian<Velocity, PerPointCovariance>(makeInitial(), 5, rng)};
        auto const prior = filter.state();
        auto const result = filter.update(observe(methods::secondOrder(), model, z));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->accepted);
        for (Eigen::Index i = 0; i < 5; ++i)
        {
            auto const conditional = prior.conditional(i);
            Vector4 mu = Vector4::Zero();
            mu.head<2>() = conditional.mean();
            Matrix4 p = Matrix4::Zero();
            p.topLeftCorner<2, 2>() = conditional.covarianceLower().selfadjointView<Eigen::Lower>();
            auto const expected = quadraticFixUpdate(mu, p, z);
            Eigen::Matrix2d const posterior =
                filter.state().conditional(i).covarianceLower().template selfadjointView<Eigen::Lower>();
            EXPECT_NEAR(result->logLikelihoods()(i), expected.logLikelihood, 1e-12) << i;
            EXPECT_LT((filter.state().conditional(i).mean() - expected.mean.head<2>()).norm(), 1e-12) << i;
            EXPECT_LT((posterior - expected.covariance.topLeftCorner<2, 2>()).norm(), 1e-12) << i;
            EXPECT_EQ(filter.state().particle(i), prior.particle(i));
        }
    };
    check(quadraticFixModel());
    check(writtenQuadraticFixModel());
}

// With the position sampled, the drift quadratic in the velocity is quadratic in the rest: the propagation by the
// second-order method moves the particles and their Gaussians to rounding alike from the same draws, whether the
// step's Hessians are differentiated or written, and its Gaussians differ from Linearized's by the curvature.
TEST(SecondOrderParticles, ARaoBlackwellizedPropagationTakesEitherSourceOfHessians)
{
    auto const run = [](auto const & model, auto const & method) {
        auto seed = std::mt19937_64{5};
        auto filter = RbParticleFilter{
            model,
            drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), 20, seed),
            method
        };
        auto rng = std::mt19937_64{6};
        filter.propagate(timeStep, rng);
        filter.propagate(timeStep, rng);
        return filter.state();
    };
    auto const automatic = run(quadraticDrift(), methods::secondOrder());
    auto const written = run(writtenQuadraticDrift(), methods::secondOrder());
    auto const linearized = run(quadraticDrift(), methods::linearized());
    EXPECT_TRUE(written.particles().states().isApprox(automatic.particles().states(), 1e-10));
    double difference = 0;
    for (Eigen::Index i = 0; i < automatic.size(); ++i)
    {
        EXPECT_LT((written.conditional(i).mean() - automatic.conditional(i).mean()).norm(), 1e-10) << i;
        EXPECT_LT((written.conditional(i).covarianceLower() - automatic.conditional(i).covarianceLower()).norm(), 1e-10)
            << i;
        difference += (automatic.conditional(i).covarianceLower() - linearized.conditional(i).covarianceLower()).norm();
    }
    EXPECT_GT(difference, 1e-6);
}

namespace
{

// A position fix written as a function, which the second-order method expands with zero Hessians.
auto
affineFixModel()
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{block<Position>(inSpace, x)};
        },
        reads(path<Position>),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), fixNoise})
    );
}

ParticleSet<State>
drawParticles(int count, std::mt19937_64 & rng)
{
    auto const initial = makeInitial();
    return ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), count, rng)};
}

}  // namespace

// A particle filter's step guided by a fix affine in the position proposes as Linearized does, since the Hessians
// are zero, so the same draws give the same particles and log-likelihood; guided by the quadratic fix it runs and
// keeps its particles finite.
TEST(SecondOrderParticles, AParticleFilterProposesByTheSecondOrderMoments)
{
    auto seed = std::mt19937_64{7};
    auto const particles = drawParticles(200, seed);
    auto secondOrder = ParticleFilter{makeModel(), particles};
    auto linearized = ParticleFilter{makeModel(), particles};
    auto a = std::mt19937_64{8};
    auto b = std::mt19937_64{8};
    auto const bySecondOrder =
        secondOrder.step(timeStep, observe(methods::secondOrder(), affineFixModel(), fixAt(1)), a);
    auto const byLinearized = linearized.step(timeStep, observe(methods::linearized(), affineFixModel(), fixAt(1)), b);
    ASSERT_TRUE(bySecondOrder && byLinearized);
    EXPECT_NEAR(bySecondOrder->logLikelihood(), byLinearized->logLikelihood(), 1e-12);
    EXPECT_TRUE(secondOrder.state().states().isApprox(linearized.state().states(), 1e-12));

    auto const quadratic =
        secondOrder.step(timeStep, observe(methods::secondOrder(), quadraticFixModel(), fixAt(2)), a);
    ASSERT_TRUE(quadratic);
    EXPECT_TRUE(std::isfinite(quadratic->logLikelihood()));
    EXPECT_TRUE(secondOrder.state().states().allFinite());
}
