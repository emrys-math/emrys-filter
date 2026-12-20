#pragma once

// What the tests of batched functions share (tests/Models/batched*.cpp, decisions.md [batched-functions]): a
// constant-velocity state, batched and per-point range likelihoods, process and measurement models in both forms,
// particle sets, an accelerometer-driven model with an uncertain input, and the comparison of two results.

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
#include <utility>

#include "../user_policies.h"

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::ParticleSet;

namespace EmrysTest::Batched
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
inline double
rangeLogDensity(double r)
{
    double const s = r / rangeDeviation;
    return -0.5 * s * s - std::log(rangeDeviation * std::sqrt(2 * std::numbers::pi));
}

// A range from the origin, known by its likelihood at one point, which takes the scalar of x as its
// template parameter (decisions.md [function-scalars]).
inline auto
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
inline auto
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

inline ParticleSet<State>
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
inline std::atomic<int> rangeCalls{0};
inline std::atomic<int> rangeColumns{0};
inline std::atomic<int> stepCalls{0};
inline std::atomic<int> stepColumns{0};
inline std::atomic<int> dualStepCalls{0};  // calls of a batched step in dual numbers, by a method differentiating it

// The additive noise of a range.
inline GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// A range from the origin to the position, per point.
inline auto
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
inline auto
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
inline auto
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
inline auto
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
inline GaussianParams<SpecificForce>
accelerometerReading()
{
    return {Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
}

inline GaussianParams<State>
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

}  // namespace EmrysTest::Batched
