// Batched functions ([batched-functions]), in Models/Batched.h, Models/Likelihood.h, and the
// particle and point-mass filters that weight by a likelihood: a batched logLikelihood() is called once
// per particle set under Sequential and once per chunk under another policy, and gives the per-point
// function's weights; a point-mass filter calls it once over its cells; a single point is a batch of one;
// BatchedOutput lays out the Jacobians it is given storage for by block, only the blocks wanted; and the
// sigma-point transforms in Models/Transform.h, the factored one and the iterated posterior linearization
// filter's included, call a batched model once over their points.

#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>


#include <array>
#include <atomic>
#include <cmath>
#include <numbers>
#include <random>
#include <type_traits>

#include "../user_policies.h"

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::ParticleSet;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Heading : Linear<1>
{};

using State = Composite<Position, Velocity>;

constexpr double rangeDeviation = 0.5;

// The log-density of a range residual r under Gaussian noise of rangeDeviation.
double
rangeLogDensity(double r)
{
    double const s = r / rangeDeviation;
    return -0.5 * s * s - std::log(rangeDeviation * std::sqrt(2 * std::numbers::pi));
}

// A range from the origin, known by its likelihood at one point, which takes the scalar of x as its
// template parameter (decisions.md [function-scalars]).
auto
pointRange(double z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([]<typename T>(auto const & inSpace, auto const & x, auto const & observed) {
                return T(rangeLogDensity(observed(0) - Emrys::block<Position>(inSpace, x).norm()));
            })
        ),
        Eigen::Matrix<double, 1, 1>{z}
    );
}

// The same range as a batched likelihood, every point a column of X, counting its calls and the
// columns it was given.
auto
batchedRange(double z, std::atomic<int> * calls, std::atomic<int> * columns)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood(
                [calls, columns](auto const & inSpace, auto const & x, auto const & observed, auto & y) {
                    ++*calls;
                    *columns += int(x.cols());
                    auto const r =
                        (observed(0) - Emrys::block<Position>(inSpace, x).colwise().norm().array()) / rangeDeviation;
                    Emrys::values(y) =
                        (-0.5 * r.square() - std::log(rangeDeviation * std::sqrt(2 * std::numbers::pi))).matrix();
                },
                Emrys::batched()
            )
        ),
        Eigen::Matrix<double, 1, 1>{z}
    );
}

ParticleSet<State>
makeParticles(Eigen::Index count, unsigned seed)
{
    auto rng = std::mt19937_64{seed};
    Eigen::Vector4d const variances{9.0, 9.0, 1.0, 1.0};
    auto const prior =
        GaussianParams<State>{State{}, Eigen::Vector4d{2.0, 1.0, 0.0, 0.0}, Eigen::Matrix4d{variances.asDiagonal()}};
    return ParticleSet<State>{State{}, Emrys::drawSamples(prior.toDensity().value(), count, rng)};
}

struct Range : Linear<1>
{};

// A specific force measured by an accelerometer, an uncertain input of a propagation.
struct SpecificForce : Linear<2>
{};

// The calls of the batched range and step functions, and the columns they were given.
std::atomic<int> rangeCalls{0};
std::atomic<int> rangeColumns{0};
std::atomic<int> stepCalls{0};
std::atomic<int> stepColumns{0};
std::atomic<int> dualStepCalls{0};  // calls of a batched step in dual numbers, by a method differentiating it

// The additive noise of a range.
GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// A range from the origin to the position, per point.
auto
rangeModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = Eigen::numext::sqrt(T(Emrys::block<Position>(inSpace, x).squaredNorm()));
            return y;
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The same range batched, without Jacobians or, given writesJacobians() after batched, with each column's.
template <typename... Extra>
auto
batchedRangeModel(Emrys::Batched batched = Emrys::batched(), Extra... extra)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++rangeCalls;
            rangeColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const r = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
                Emrys::values(y)(0, j) = r;
                if constexpr ((std::is_same_v<Extra, Emrys::WritesJacobians> || ...))
                {
                    if (Emrys::wantsJacobian<Position>(y))
                    {
                        Emrys::jacobian<Position>(y, j) = p.col(j).transpose() / r;
                    }
                }
            }
        },
        batched,
        extra...,
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// Constant velocity written by hand, per point, with continuous noise on the velocity.
auto
velocityModel()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The same model batched, without Jacobians or, given writesJacobians() after batched, with the one Jacobian
// of the linear step, written once: the model's affine() names both blocks shared(path<Name>).
template <typename... Extra>
auto
batchedVelocityModel(Emrys::Batched batched = Emrys::batched(), Extra... extra)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++stepCalls;
            stepColumns += int(x.cols());
            if constexpr (!std::is_same_v<T, double>)
            {
                ++dualStepCalls;
            }
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
            if constexpr ((std::is_same_v<Extra, Emrys::WritesJacobians> || ...))
            {
                Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
                position.topRows<2>().setIdentity();
                Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
                velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
                velocity.bottomRows<2>().setIdentity();
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y) = position.cast<T>();
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y) = velocity.cast<T>();
                }
            }
        },
        batched,
        extra...,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        [] {
            if constexpr ((std::is_same_v<Extra, Emrys::WritesJacobians> || ...))
            {
                return Emrys::affine(Emrys::shared(Emrys::path<Position>), Emrys::shared(Emrys::path<Velocity>));
            }
            else
            {
                return Emrys::affine();
            }
        }()
    );
}

// The same model batched with writesJacobians(), writing its Jacobian at each column: affine()
// names its blocks without shared().
auto
columnVelocityModel()
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            if constexpr (!std::is_same_v<T, double>)
            {
                ++dualStepCalls;
            }
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
            Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
            position.topRows<2>().setIdentity();
            Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
            velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
            velocity.bottomRows<2>().setIdentity();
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
        Emrys::affine(Emrys::path<Position>, Emrys::path<Velocity>)
    );
}

// Velocity driven by a measured specific force, an uncertain input, per point and batched, with any
// further named arguments, such as affine().
template <typename... NamedArguments>
auto
forcedModel(NamedArguments... namedArguments)
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a = Emrys::block<SpecificForce>(inSpace, x);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        namedArguments...
    );
}

template <typename... NamedArguments>
auto
batchedForcedModel(NamedArguments... namedArguments)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++stepCalls;
            stepColumns += int(x.cols());
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) =
                Emrys::block<Velocity>(inSpace, x) + T(dt) * Emrys::block<SpecificForce>(inSpace, x);
        },
        Emrys::batched(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        namedArguments...
    );
}

// The forced model batched with the one Jacobian of its linear step, given writesJacobians() and
// written once for the blocks the affine() it is given names shared(path<Name>), each block's written
// where it is wanted.
template <typename... NamedArguments>
auto
batchedForcedModelWithJacobians(NamedArguments... namedArguments)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++stepCalls;
            stepColumns += int(x.cols());
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) =
                Emrys::block<Velocity>(inSpace, x) + T(dt) * Emrys::block<SpecificForce>(inSpace, x);
            Eigen::Matrix<double, 4, 2> top = Eigen::Matrix<double, 4, 2>::Zero();
            top.topRows<2>().setIdentity();
            Eigen::Matrix<double, 4, 2> bottom = Eigen::Matrix<double, 4, 2>::Zero();
            bottom.bottomRows<2>().setIdentity();
            if (Emrys::wantsJacobian<Position>(y))
            {
                Emrys::jacobian<Position>(y) = top.cast<T>();
            }
            if (Emrys::wantsJacobian<Velocity>(y))
            {
                Emrys::jacobian<Velocity>(y) = (dt * top + bottom).cast<T>();
            }
            if (Emrys::wantsJacobian<SpecificForce>(y))
            {
                Emrys::jacobian<SpecificForce>(y) = (dt * bottom).cast<T>();
            }
        },
        Emrys::batched(),
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        namedArguments...
    );
}

// A bias added to a range, an uncertain input the range is affine in.
struct RangeBias : Linear<1>
{};

// The range plus its bias, per point.
auto
biasedRangeModel()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto y = Emrys::zeros<T>(outSpace);
            y(0) = Eigen::numext::sqrt(T(Emrys::block<Position>(inSpace, x).squaredNorm()))
                 + Emrys::block<RangeBias>(inSpace, x)(0);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<RangeBias>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::path<RangeBias>)
    );
}

// The same batched, without Jacobians or, given writesJacobians() after batched, with each column's.
template <typename... Extra>
auto
batchedBiasedRangeModel(Emrys::Batched batched = Emrys::batched(), Extra... extra)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++rangeCalls;
            rangeColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const r = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
                Emrys::values(y)(0, j) = r + Emrys::block<RangeBias>(inSpace, x)(0, j);
                if constexpr ((std::is_same_v<Extra, Emrys::WritesJacobians> || ...))
                {
                    if (Emrys::wantsJacobian<Position>(y))
                    {
                        Emrys::jacobian<Position>(y, j) = p.col(j).transpose() / r;
                    }
                    if (Emrys::wantsJacobian<RangeBias>(y))
                    {
                        Emrys::jacobian<RangeBias>(y, j).setOnes();
                    }
                }
            }
        },
        batched,
        extra...,
        Emrys::reads(Emrys::path<Position>, Emrys::path<RangeBias>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::path<RangeBias>)
    );
}

// The range alone batched, without Jacobians or, given writesJacobians() after batched, with each column's, and
// its bias a constant item of affine(), on<RangeBias>(1).
template <typename... Extra>
auto
constantBiasRangeModel(Emrys::Batched batched = Emrys::batched(), Extra... extra)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++rangeCalls;
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const r = Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
                Emrys::values(y)(0, j) = r;
                if constexpr ((std::is_same_v<Extra, Emrys::WritesJacobians> || ...))
                {
                    if (Emrys::wantsJacobian<Position>(y))
                    {
                        Emrys::jacobian<Position>(y, j) = p.col(j).transpose() / r;
                    }
                }
            }
        },
        batched,
        extra...,
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::on<RangeBias>(Eigen::Matrix<double, 1, 1>{1.0}))
    );
}

// The accelerometer's reading of the specific force, an uncertain input.
GaussianParams<SpecificForce>
accelerometerReading()
{
    return {Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
}

GaussianParams<State>
makePrior()
{
    Eigen::Matrix4d cov = Eigen::Vector4d{4.0, 3.0, 1.0, 0.5}.asDiagonal();
    cov(0, 1) = 0.8;
    cov(1, 0) = 0.8;
    return GaussianParams<State>{State{}, Eigen::Vector4d{3.0, 2.0, 0.5, -0.2}, cov};
}

// Expects two Gaussians to agree to 1e-12 in mean and covariance.
template <typename A, typename B>
void
expectSameGaussian(A const & a, B const & b)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), 1e-12);
    EXPECT_LT((a.covarianceLower() - b.covarianceLower()).norm(), 1e-12);
}

}  // namespace

static_assert(!Emrys::internal::BatchedFunction<int>::GivesJacobians);
static_assert(Emrys::internal::BatchedFunction<int, Emrys::internal::PerColumn>::GivesJacobians);

// The particle filter's update by a batched likelihood gives the per-point likelihood's log-likelihood and
// weights, to rounding (the batch computes the norms column by column as the point does, in a different
// expression), calling the function once over every particle under Sequential.
TEST(Batched, ParticleFilterCallsALikelihoodOncePerSet)
{
    auto calls = std::atomic<int>{0};
    auto columns = std::atomic<int>{0};
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto byPoint = Emrys::ParticleFilter{model, makeParticles(3000, 7)};
    auto byBatch = Emrys::ParticleFilter{model, makeParticles(3000, 7)};
    auto const expected = byPoint.update(pointRange(3.0));
    auto const update = byBatch.update(batchedRange(3.0, &calls, &columns));
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, 3000);
    EXPECT_TRUE(update->accepted);
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-10);
    EXPECT_LT((byBatch.state().logWeights() - byPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
}

// Under a policy other than Sequential the function is called once per chunk of 1024 particles,
// three for 3000, each over its own columns, and the weights are Sequential's: each entry is
// written by one call over the same column, so the order the chunks run in changes nothing.
TEST(Batched, ParticleFilterCallsALikelihoodOncePerChunkUnderAPolicy)
{
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto sequentialCalls = std::atomic<int>{0};
    auto sequentialColumns = std::atomic<int>{0};
    auto sequential = Emrys::ParticleFilter{model, makeParticles(3000, 11)};
    auto const expected = sequential.update(batchedRange(2.5, &sequentialCalls, &sequentialColumns));
    auto const check = [&](auto const & policy) {
        auto calls = std::atomic<int>{0};
        auto columns = std::atomic<int>{0};
        auto filter = Emrys::ParticleFilter{model, makeParticles(3000, 11)};
        auto const update = filter.update(policy, batchedRange(2.5, &calls, &columns));
        EXPECT_EQ(calls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(columns, 3000);
        EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-12);
        EXPECT_LT((filter.state().logWeights() - sequential.state().logWeights()).abs().maxCoeff(), 1e-12);
    };
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}

// logLikelihoods() over a matrix of states calls the batched function once and gives the per-point
// values; logLikelihood() at one point is a batch of one column.
TEST(Batched, LikelihoodsAtStatesAndAtAPoint)
{
    auto calls = std::atomic<int>{0};
    auto columns = std::atomic<int>{0};
    auto const particles = makeParticles(40, 3);
    auto const batched = Emrys::logLikelihoods<State>(batchedRange(1.5, &calls, &columns), particles.states());
    auto const pointwise = Emrys::logLikelihoods<State>(pointRange(1.5), particles.states());
    EXPECT_EQ(calls, 1);
    EXPECT_LT((batched - pointwise).abs().maxCoeff(), 1e-12);
    Eigen::Vector4d const x = particles.states().col(5);
    EXPECT_NEAR(Emrys::logLikelihood<State>(batchedRange(1.5, &calls, &columns), x), pointwise(5), 1e-12);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(columns, 41);
}

// A point-mass filter weights its cells by a batched likelihood in one call over every cell, with the
// per-point likelihood's evidence and weights.
TEST(Batched, PointMassFilterCallsALikelihoodOnceOverItsCells)
{
    auto const grid =
        Emrys::regularGrid<Composite<Position>, Position>(Eigen::Vector2d{-10, -10}, Eigen::Vector2d{1, 1}, {21, 21});
    auto calls = std::atomic<int>{0};
    auto columns = std::atomic<int>{0};
    auto byPoint = Emrys::PointMassFilter{grid, Emrys::SharedCovariance{}};
    auto byBatch = Emrys::PointMassFilter{grid, Emrys::SharedCovariance{}};
    auto const expected = byPoint.update(pointRange(4.0));
    auto const update = byBatch.update(batchedRange(4.0, &calls, &columns));
    ASSERT_TRUE(expected);
    ASSERT_TRUE(update);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(columns, 21 * 21);
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-10);
    ASSERT_EQ(byBatch.state().size(), byPoint.state().size());
    EXPECT_LT((byBatch.state().logWeights() - byPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
}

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
TEST(Batched, MeasurementModelMatchesItsPerPointFormUnderEveryMethod)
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
    check(Emrys::methods::cubature());
    check(Emrys::methods::iterated(Emrys::methods::cubature(), {.tolerance = 1e-9, .maxIterations = 4}));
}

// A sigma-point method calls a batched measurement model once over its points: the range reads the
// two coordinates of Position, so the unscented transform has 2 * 2 + 1 points, cubature 2 * 2, and a
// third-order Gauss-Hermite rule 3^2; transform() of the model calls it once too.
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
    check(Emrys::methods::cubature(), 4);
    check(Emrys::methods::gaussHermite<3>(), 9);
    rangeCalls = 0;
    rangeColumns = 0;
    auto const position = prior.marginal<Position>();
    auto const propagated = Emrys::transform(Emrys::methods::cubature(), batchedRangeModel(), position);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 4);
    expectSameGaussian(propagated, Emrys::transform(Emrys::methods::cubature(), rangeModel(), position));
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
// coordinates, so the unscented transform has 2 * 4 + 1 points and cubature 2 * 4.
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
    check(Emrys::methods::cubature(), 8);
}

// The factored transform calls a batched function once over its points, differentiated in dual numbers
// seeded on the coordinates it factors out, and propagates as the per-point form does: with Velocity and
// the specific force factored, the points spread the two coordinates of Position, 2 * 2 + 1 for the
// unscented transform and 2 * 2 for cubature.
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
    check(Emrys::methods::cubature(), 4);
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
    check(Emrys::methods::cubature());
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

// One craft's position and velocity, placed as a lead, a wingman, and a fleet of escorts.
struct Craft : Composite<Position, Velocity>
{};

struct Lead : Craft
{};

struct Wing : Craft
{};

struct Escorts : Emrys::Repeated<Craft, 4>
{
    using Repeated::Repeated;
};

using Formation = Composite<Lead, Wing>;
using Flight = Composite<Lead, Escorts>;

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
TEST(Batched, ProcessModelMatchesItsPerPointFormUnderEveryMethod)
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
    check(Emrys::methods::cubature());
}

// A particle filter moves its particles and weights them by batched models as by their per-point
// forms: the same draws give the same particles, and the additive noise's density the same weights.
TEST(Batched, ParticleFilterMatchesThePerPointModels)
{
    auto byPoint = Emrys::ParticleFilter{velocityModel(), makeParticles(500, 5)};
    auto byBatch = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(500, 5)};
    auto first = std::mt19937_64{9};
    auto second = std::mt19937_64{9};
    byPoint.propagate(0.5, first);
    byBatch.propagate(0.5, second);
    EXPECT_LT((byBatch.state().states() - byPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto const expected = byPoint.update(observe(rangeModel(), z));
    auto const update = byBatch.update(observe(batchedRangeModel(), z));
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-10);
    EXPECT_LT((byBatch.state().logWeights() - byPoint.state().logWeights()).abs().maxCoeff(), 1e-10);
}

// The particle filter calls a batched process model once per propagation and a batched measurement
// model under additive noise once per update under Sequential, and once per chunk under another
// policy, with every particle a column of one call; the particles and weights are Sequential's.
TEST(Batched, ParticleFilterCallsBatchedModelsOncePerSetOrChunk)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto sequential = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 13)};
    auto rng = std::mt19937_64{17};
    stepCalls = 0;
    stepColumns = 0;
    rangeCalls = 0;
    rangeColumns = 0;
    sequential.propagate(0.5, rng);
    auto const expected = sequential.update(observe(batchedRangeModel(), z));
    EXPECT_EQ(stepCalls, 1);
    EXPECT_EQ(stepColumns, 3000);
    EXPECT_EQ(rangeCalls, 1);
    EXPECT_EQ(rangeColumns, 3000);
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 13)};
        auto same = std::mt19937_64{17};
        stepCalls = 0;
        stepColumns = 0;
        rangeCalls = 0;
        filter.propagate(policy, 0.5, same);
        auto const update = filter.update(policy, observe(batchedRangeModel(), z));
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(stepColumns, 3000);
        EXPECT_EQ(rangeCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(filter.state().states(), sequential.state().states());
        EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-12);
    };
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}

// batched(n) bounds the points of a call: under Sequential the particle filter calls a batched
// process model of batched(1000) three times over 3000 particles and a batched measurement model of
// batched(700) five times, each point in one call, with the particles and log-likelihood of one call
// over all of them; under another policy the batches are also at most a chunk, so batched(500)
// gives six.
TEST(Batched, ParticleFilterCallsBatchedModelsOncePerBatchOfTheirSize)
{
    auto const z = Eigen::Matrix<double, 1, 1>{3.0};
    auto whole = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 29)};
    auto rng = std::mt19937_64{31};
    whole.propagate(0.5, rng);
    auto const expected = whole.update(observe(batchedRangeModel(), z));
    auto bounded = Emrys::ParticleFilter{batchedVelocityModel(Emrys::batched(1000)), makeParticles(3000, 29)};
    auto same = std::mt19937_64{31};
    stepCalls = 0;
    stepColumns = 0;
    rangeCalls = 0;
    rangeColumns = 0;
    bounded.propagate(0.5, same);
    auto const update = bounded.update(observe(batchedRangeModel(Emrys::batched(700)), z));
    EXPECT_EQ(stepCalls, 3);
    EXPECT_EQ(stepColumns, 3000);
    EXPECT_EQ(rangeCalls, 5);
    EXPECT_EQ(rangeColumns, 3000);
    EXPECT_EQ(bounded.state().states(), whole.state().states());
    EXPECT_NEAR(update->logLikelihood(), expected->logLikelihood(), 1e-12);

    auto parallel = Emrys::ParticleFilter{batchedVelocityModel(Emrys::batched(500)), makeParticles(3000, 29)};
    auto again = std::mt19937_64{31};
    stepCalls = 0;
    parallel.propagate(EmrysTest::ThreadsPolicy{}, 0.5, again);
    EXPECT_EQ(stepCalls, 6);
    EXPECT_EQ(parallel.state().states(), whole.state().states());
}

// A batched function's size is a run-time value, batched(n), 65536 by default; a placed model
// keeps its model's, and a blockwise model takes the smallest of its batched parts'.
TEST(Batched, BatchSizeIsKeptThroughPlacementAndComposition)
{
    EXPECT_EQ(Emrys::batched(8).size, 8);
    EXPECT_EQ(Emrys::batched().size, 65536);
    auto const marked = batchedVelocityModel(Emrys::batched(8), Emrys::writesJacobians());
    EXPECT_EQ(Emrys::internal::batchSizeOf(marked.function()), 8);
    EXPECT_EQ(Emrys::internal::batchSizeOf(batchedVelocityModel().function()), 65536);
    auto const lead = Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(300)));
    EXPECT_EQ(Emrys::internal::batchSizeOf(lead.function()), 300);
    auto const formation = Emrys::blockwise(
        Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(300))),
        Emrys::on<Wing>(batchedVelocityModel(Emrys::batched(200)))
    );
    EXPECT_EQ(Emrys::internal::batchSizeOf(formation.function()), 200);
    auto const mixed =
        Emrys::blockwise(Emrys::on<Lead>(batchedVelocityModel(Emrys::batched(300))), Emrys::on<Wing>(velocityModel()));
    EXPECT_EQ(Emrys::internal::batchSizeOf(mixed.function()), 300);
}

// A fixed-step model over a batched function moves the particles as the continuous model does over the
// step, from the same draws, with the cached factor of the noise and the step's time passed to the one
// call: one call under Sequential, one per chunk under another policy, and the particles are
// Sequential's.
TEST(Batched, ParticleFilterOfAFixedStepModelCallsTheBatchedFunctionLikeTheContinuousOne)
{
    auto continuous = Emrys::ParticleFilter{batchedVelocityModel(), makeParticles(3000, 13)};
    auto rng = std::mt19937_64{17};
    continuous.propagate(0.5, rng);
    auto const check = [&](auto const & policy) {
        auto filter =
            Emrys::ParticleFilter{Emrys::FixedStepModel{batchedVelocityModel(), State{}, 0.5}, makeParticles(3000, 13)};
        auto same = std::mt19937_64{17};
        stepCalls = 0;
        stepColumns = 0;
        filter.propagate(policy, same);
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(stepColumns, 3000);
        EXPECT_LT((filter.state().states() - continuous.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    };
    {
        auto filter =
            Emrys::ParticleFilter{Emrys::FixedStepModel{batchedVelocityModel(), State{}, 0.5}, makeParticles(3000, 13)};
        auto same = std::mt19937_64{17};
        stepCalls = 0;
        filter.propagate(same);
        EXPECT_EQ(stepCalls, 1);
        EXPECT_LT((filter.state().states() - continuous.state().states()).cwiseAbs().maxCoeff(), 1e-12);
    }
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}

// A batched process model with an uncertain input moves the particles as its per-point form does
// from the same generator: each particle's draws, its noise and then its input, are taken in the
// same order before the one call.
TEST(Batched, ParticleFilterDrawsInputsForABatchedModelAsPerPoint)
{
    auto const accelerometer = accelerometerReading();
    auto byPoint = Emrys::ParticleFilter{forcedModel(), makeParticles(200, 19)};
    auto byBatch = Emrys::ParticleFilter{batchedForcedModel(), makeParticles(200, 19)};
    auto first = std::mt19937_64{23};
    auto second = std::mt19937_64{23};
    stepCalls = 0;
    byPoint.propagate(0.5, first, accelerometer);
    byBatch.propagate(0.5, second, accelerometer);
    EXPECT_EQ(stepCalls, 1);
    EXPECT_LT((byBatch.state().states() - byPoint.state().states()).cwiseAbs().maxCoeff(), 1e-12);
}

// Under a policy other than Sequential, a batched model with an uncertain input, continuous or
// fixed-step, draws each particle's noise and then its input as Sequential does and calls the function once
// per chunk, so the particles are Sequential's bitwise.
TEST(Batched, ParticleFilterDrawsInputsForABatchedModelUnderAPolicy)
{
    auto const accelerometer = accelerometerReading();
    auto sequential = Emrys::ParticleFilter{batchedForcedModel(), makeParticles(3000, 19)};
    auto sequentialRng = std::mt19937_64{23};
    sequential.propagate(0.5, sequentialRng, accelerometer);
    auto fixedSequential =
        Emrys::ParticleFilter{Emrys::FixedStepModel{batchedForcedModel(), State{}, 0.5}, makeParticles(3000, 19)};
    auto fixedRng = std::mt19937_64{23};
    fixedSequential.propagate(fixedRng, accelerometer);
    EXPECT_EQ(fixedSequential.state().states(), sequential.state().states());
    auto const check = [&](auto const & policy) {
        auto filter = Emrys::ParticleFilter{batchedForcedModel(), makeParticles(3000, 19)};
        auto rng = std::mt19937_64{23};
        stepCalls = 0;
        filter.propagate(policy, 0.5, rng, accelerometer);
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(filter.state().states(), sequential.state().states());
        auto fixed =
            Emrys::ParticleFilter{Emrys::FixedStepModel{batchedForcedModel(), State{}, 0.5}, makeParticles(3000, 19)};
        auto fixedPolicyRng = std::mt19937_64{23};
        stepCalls = 0;
        fixed.propagate(policy, fixedPolicyRng, accelerometer);
        EXPECT_EQ(stepCalls, Emrys::internal::chunkCount(3000));
        EXPECT_EQ(fixed.state().states(), sequential.state().states());
    };
    check(EmrysTest::ReversedPolicy{});
    check(EmrysTest::ThreadsPolicy{});
}
