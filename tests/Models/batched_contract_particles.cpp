// The contract of a batched function (#66; [batched-functions]) through the particle filter, the Rao-Blackwellized
// particle filter with a shared covariance and with one per particle, the IMM filter, and the Rao-Blackwellized
// point-mass filter: each gives the results of the per-point forms, and no call holds more than three columns.

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include "Models/batched_contract_problem.h"

#include <algorithm>
#include <atomic>
#include <random>
#include <type_traits>

using Emrys::GaussianParams;
namespace methods = Emrys::methods;
using namespace EmrysTest::BatchedContract;

namespace
{

struct Steady
{};

struct Drifting
{};

// Two modes of one dynamics, so that a switching model of batched modes can be matched against a per-point one.
struct Mode : Emrys::Named<Steady, Drifting>
{};

// The rate of the range from the origin, the velocity along the position, per point.
auto
rangeRateModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            auto const p = Emrys::block<Position>(inSpace, x);
            y(0) = p.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(p.squaredNorm()));
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The same rate batched at columnBound, assuming of its columns only that each stands alone.
auto
batchedRangeRateModel()
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            countColumns(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p.col(j).dot(v.col(j)) / Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        Emrys::batched(columnBound),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

}  // namespace

// The particle filter, whose batches of particles are at most columnBound, from the same generator.
TEST(BatchedContract, ParticleFilter)
{
    auto const particles = [] {
        auto rng = std::mt19937_64{5};
        auto const initial = makeInitial();
        return Emrys::ParticleSet<State>{Emrys::drawSamples(initial.toDensity().value(), 20, rng)};
    };
    auto perPoint = Emrys::ParticleFilter{turnModel(), particles()};
    auto batched = Emrys::ParticleFilter{batchedTurnModel(), particles()};
    auto first = std::mt19937_64{7};
    auto second = std::mt19937_64{7};
    resetColumns();
    perPoint.propagate(timeStep, first);
    batched.propagate(timeStep, second);
    ASSERT_TRUE(perPoint.update(observe(rangeModel(), rangeReading)));
    ASSERT_TRUE(batched.update(observe(batchedRangeModel(), rangeReading)));
    expectWithinTheBound();
    EXPECT_LT((batched.state().states() - perPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((batched.state().logWeights() - perPoint.state().logWeights()).abs().maxCoeff(), 1e-12);
}

// The Rao-Blackwellized particle filter over the position, with the velocity's Gaussian shared by the particles and
// with one per particle, from the same generator.
TEST(BatchedContract, RbParticleFilter)
{
    auto const check = []<typename Covariance>() {
        auto const make = [](auto model) {
            auto rng = std::mt19937_64{5};
            return Emrys::RbParticleFilter{
                model,
                Emrys::drawParticleGaussian<Position, Covariance>(makeInitial(), 10, rng)
            };
        };
        auto perPoint = make(turnModel());
        auto batched = make(batchedTurnModel());
        auto first = std::mt19937_64{7};
        auto second = std::mt19937_64{7};
        resetColumns();
        for (int k = 0; k < 2; ++k)
        {
            perPoint.propagate(timeStep, first);
            batched.propagate(timeStep, second);
            ASSERT_TRUE(perPoint.update(observe(methods::unscented(), rangeModel(), rangeReading)));
            ASSERT_TRUE(batched.update(observe(methods::unscented(), batchedRangeModel(), rangeReading)));
        }
        expectWithinTheBound();
        auto const & expected = perPoint.state();
        auto const & actual = batched.state();
        EXPECT_LT((actual.particles().states() - expected.particles().states()).cwiseAbs().maxCoeff(), 1e-10);
        for (Eigen::Index i = 0; i < actual.size(); ++i)
        {
            EXPECT_LT((actual.conditional(i).mean() - expected.conditional(i).mean()).norm(), 1e-10) << i;
        }
    };
    check.template operator()<Emrys::SharedCovariance>();
    check.template operator()<Emrys::PerPointCovariance>();
}

// An IMM filter of two modes of batched models, each mode's transform in calls of at most three.
TEST(BatchedContract, ImmFilter)
{
    auto const chain = Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.2);
    auto const initial = Emrys::HybridGaussianParams<State, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.6, 0.4}),
        makeInitial()
    };
    auto perPoint = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Mode>(Emrys::when<Steady>(turnModel()), Emrys::when<Drifting>(turnModel())),
        initial,
        methods::unscented()
    };
    auto batched = Emrys::ImmFilter{
        chain,
        Emrys::byMode<Mode>(Emrys::when<Steady>(batchedTurnModel()), Emrys::when<Drifting>(batchedTurnModel())),
        initial,
        methods::unscented()
    };
    resetColumns();
    for (int k = 0; k < 2; ++k)
    {
        propagateOnce(perPoint);
        propagateOnce(batched);
        ASSERT_TRUE(perPoint.update(observe(methods::unscented(), rangeModel(), rangeReading)));
        ASSERT_TRUE(batched.update(observe(methods::unscented(), batchedRangeModel(), rangeReading)));
    }
    expectWithinTheBound();
    auto const expected = perPoint.state().toDensity()->collapsed();
    auto const actual = batched.state().toDensity()->collapsed();
    EXPECT_LT((actual.mean() - expected.mean()).norm(), 1e-12);
    EXPECT_LT((actual.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
}

// A Rao-Blackwellized point-mass filter over 25 cells of the position, none at the origin, with the velocity's Gaussian
// per cell, updated by the range rate, which reads both, in calls of at most three: each cell's unscented transform
// over the velocity has five points.
TEST(BatchedContract, RbPointMassFilter)
{
    auto const grid = Emrys::regularGrid<State, Position>(Eigen::Vector2d{-3, -3}, Eigen::Vector2d{2, 2}, {5, 5});
    auto const rest =
        GaussianParams<Velocity>{Velocity{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}};
    auto const rate = Eigen::Matrix<double, 1, 1>{0.4};
    auto perPoint = Emrys::RbPointMassFilter{
        Emrys::RandomWalk<Velocity>{0.1},
        Emrys::GridGaussianParams{grid, rest, Emrys::PerPointCovariance{}}
    };
    auto batched = Emrys::RbPointMassFilter{
        Emrys::RandomWalk<Velocity>{0.1},
        Emrys::GridGaussianParams{grid, rest, Emrys::PerPointCovariance{}}
    };
    resetColumns();
    ASSERT_TRUE(perPoint.update(observe(methods::unscented(), rangeRateModel(), rate)));
    ASSERT_TRUE(batched.update(observe(methods::unscented(), batchedRangeRateModel(), rate)));
    expectWithinTheBound();
    EXPECT_LT((batched.state().logWeights() - perPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
    for (Eigen::Index i = 0; i < grid.size(); ++i)
    {
        EXPECT_LT((batched.state().conditional(i).mean() - perPoint.state().conditional(i).mean()).norm(), 1e-10) << i;
    }
}
