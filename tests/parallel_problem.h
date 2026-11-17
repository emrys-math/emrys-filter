#pragma once

// What the tests of the overloads that take an execution policy share (tests/parallel_*.cpp, decisions.md
// [execution-policies]): a constant-velocity state and model, a position fix and its mixture and Laplace forms, an
// accelerometer-driven model, particle sets of several chunks, and the comparisons of two results bit for bit and to
// rounding.

#include <EmrysFilter/EmrysFilter.h>

#include "standard_policies.h"
#include "user_policies.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <execution>
#include <functional>
#include <memory_resource>
#include <numbers>
#include <random>
#include <span>
#include <type_traits>
#include <vector>
using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::ParticleSet;
using Emrys::PerPointCovariance;
using Emrys::ScalarOf;
using Emrys::SharedCovariance;

namespace execution = Emrys::execution;
namespace methods = Emrys::methods;

#if EMRYS_FILTER_TEST_STANDARD_POLICIES

namespace EmrysTest::Parallel
{

using Index = Eigen::Index;

constexpr Index manyParticles = 5 * Emrys::internal::chunkSize + 123;

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Heading : Emrys::RadiansPi<1>
{};

struct Bias : Linear<1>
{};

struct Drift : Linear<1>
{};

using State = Composite<Position, Velocity>;
using Pose = Composite<Heading, Position>;

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;
using Vector1 = Eigen::Matrix<double, 1, 1>;

inline auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{0.1};
}

inline GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {State{}, Vector4{0.0, 0.0, 1.0, 0.5}, cov};
}

inline auto
makeFix(Eigen::Vector2d const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}})
        ),
        z
    );
}

// A fix whose noise is a mixture of an inlier and an outlier Gaussian, whose density the
// likelihoods evaluate at every particle at once.
inline auto
makeMixtureFix(Eigen::Vector2d const & z)
{
    auto noise = GaussianMixtureParams<Linear<2>>{Linear<2>{}};
    noise.add(std::log(0.9), Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity());
    noise.add(std::log(0.1), Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity() * 100.0);
    return observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(std::move(noise))
        ),
        z
    );
}

// The specific force an accelerometer reads, an uncertain input of the call.
struct SpecificForce : Linear<2>
{};

// Velocity driven by a measured acceleration, which arrives as an uncertain input.
template <typename P, typename V>
auto
accelerometerDriven()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a = Emrys::block<SpecificForce>(inSpace, x);
            Emrys::block<P>(outSpace, y) =
                Emrys::block<P>(inSpace, x) + T(dt) * Emrys::block<V>(inSpace, x) + T(dt * dt / 2) * a;
            Emrys::block<V>(outSpace, y) = Emrys::block<V>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<P>, Emrys::path<V>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<P>, Emrys::path<V>),
        Emrys::continuousNoise(0.05)  // on every coordinate it writes, so the Cramér-Rao bound's Q is invertible
    );
}

// Particles drawn from the initial Gaussian, with uneven log-weights.
inline ParticleSet<State>
makeParticles(Index count, unsigned seed)
{
    auto rng = std::mt19937_64{seed};
    auto const initial = makeInitial();
    Emrys::SampleSet<State, double> const states =
        Emrys::drawSamples(initial.toDensity().value(), count, rng).collect();
    auto spread = std::normal_distribution<double>{0.0, 1.5};
    auto logWeights = Eigen::ArrayXd{count};
    for (Index i = 0; i < count; ++i)
    {
        logWeights(i) = spread(rng);
    }
    return ParticleSet<State>{State{}, states, logWeights};
}

// Particles in a space with a periodic heading, whose moments are tangent-space moments, with
// headings that straddle the seam at pi.
inline ParticleSet<Pose>
makePoses(Index count, unsigned seed)
{
    auto rng = std::mt19937_64{seed};
    auto normal = std::normal_distribution<double>{};
    auto states = Eigen::Matrix<double, 3, Eigen::Dynamic>{3, count};
    auto logWeights = Eigen::ArrayXd{count};
    for (Index i = 0; i < count; ++i)
    {
        states(0, i) = std::numbers::pi - 0.1 + 0.2 * normal(rng);
        states(1, i) = normal(rng);
        states(2, i) = 2.0 * normal(rng);
        logWeights(i) = normal(rng);
    }
    return ParticleSet<Pose>{Pose{}, states, logWeights};
}

// Expects \a a and \a b to be the same, coefficient for coefficient.
template <typename A, typename B>
void
expectSame(A const & a, B const & b)
{
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_TRUE((a.array() == b.array()).all());
}

// Expects \a a and \a b to agree to \a tolerance in every coefficient.
template <typename A, typename B>
void
expectNear(A const & a, B const & b, double tolerance)
{
    ASSERT_EQ(a.rows(), b.rows());
    ASSERT_EQ(a.cols(), b.cols());
    EXPECT_LE((a.array() - b.array()).abs().maxCoeff(), tolerance);
}

// A position fix with Laplace noise, known only by its likelihood [likelihood-measurements].
inline auto
makeLaplaceFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const & observed) {
                return -Eigen::Vector2d{observed - Emrys::block<Position>(inSpace, x)}.lpNorm<1>();
            })
        ),
        z
    );
}

}  // namespace EmrysTest::Parallel

#endif  // EMRYS_FILTER_TEST_STANDARD_POLICIES
