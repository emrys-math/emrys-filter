#pragma once

// What the tests of the Rao-Blackwellized particle filter share (tests/Filters/rb_particle*.cpp, decisions.md
// [rb-particle-filter]): the state of a position drawn at particles and the rest, its model and prior, and ranges to
// beacons.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Distributions/Sampling.h>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <gtest/gtest.h>

#include <functional>
#include <string>
#include <sstream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::drawParticleGaussian;
using Emrys::GaussianParams;
using Emrys::given;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::ParticleFilter;
using Emrys::ParticleGaussianParams;
using Emrys::ParticleSet;
using Emrys::PerPointCovariance;
using Emrys::RbParticleFilter;
using Emrys::ScalarOf;
using Emrys::SharedCovariance;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
namespace upkeep = Emrys::upkeep;

namespace EmrysTest::RbParticle
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;
using Vector1 = Eigen::Matrix<double, 1, 1>;

constexpr double pi = std::numbers::pi;
constexpr double accelDensity = 0.1;
constexpr double timeStep = 1.0;

inline auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{accelDensity};
}

// Position and velocity correlated, so the velocity given a position depends on it.
inline GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {State{}, Vector4{0.0, 0.0, 1.0, 0.5}, cov};
}

inline Eigen::Matrix2d const R{{1.0, 0.2}, {0.2, 0.8}};

inline auto
makeFix(Eigen::Vector2d const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), R})
        ),
        z
    );
}

inline std::array<Eigen::Vector2d, 3> const beacons{
    {Eigen::Vector2d{-40, -30}, Eigen::Vector2d{60, -20}, Eigen::Vector2d{10, 70}}
};

// A range to a beacon: nonlinear in position, independent of velocity.
inline auto
makeRange(double z, Eigen::Vector2d const & beacon)
{
    auto const range = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{
                Eigen::numext::sqrt(T((Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).squaredNorm()))
            };
        },
        Emrys::reads(Emrys::path<Position>),
        additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.25}})
    );
    return observe(methods::linearized(), range, Vector1{z});
}

// The range rate to a beacon: nonlinear in position, linear in velocity with a Jacobian that
// depends on the position, so each particle's Gaussian needs its own covariance.
inline auto
makeRangeRate(double z, Eigen::Vector2d const & beacon)
{
    auto const rangeRate = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{
                d.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(d.squaredNorm()))
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.01}})
    );
    return observe(methods::linearized(), rangeRate, Vector1{z});
}

// The range rate with an outlier component in its noise: 0.9 of variance 0.01 and 0.1 of 1.
inline auto
makeRobustRangeRate(double z, Eigen::Vector2d const & beacon)
{
    auto noise = Emrys::GaussianMixtureParams<Linear<1>>{Linear<1>{}};
    noise.add(std::log(0.9), Vector1::Zero(), Vector1{0.01});
    noise.add(std::log(0.1), Vector1::Zero(), Vector1{1.0});
    auto const rangeRate = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{
                d.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(d.squaredNorm()))
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        additiveNoise(std::move(noise))
    );
    return observe(methods::linearized(), rangeRate, Vector1{z});
}

inline Matrix4
transitionMatrix()
{
    Matrix4 f = Matrix4::Identity();
    f.block<2, 2>(0, 2) = timeStep * Eigen::Matrix2d::Identity();
    return f;
}

// Checks moments against a Gaussian's, to within `sigmas` standard errors of `count`
// independent draws, which bound those of Rao-Blackwellized particles.
template <typename Moments, typename Mean, typename Cov>
void
expectMomentsNear(Moments const & sample, Mean const & mean, Cov const & cov, double count, double sigmas)
{
    for (Eigen::Index i = 0; i < mean.size(); ++i)
    {
        EXPECT_NEAR(sample.mean()(i), mean(i), sigmas * std::sqrt(cov(i, i) / count)) << "mean " << i;
        for (Eigen::Index j = 0; j < mean.size(); ++j)
        {
            double const standardError = std::sqrt((cov(i, i) * cov(j, j) + cov(i, j) * cov(i, j)) / count);
            EXPECT_NEAR(sample.covarianceLower()(i, j), cov(i, j), sigmas * standardError) << "cov " << i << ", " << j;
        }
    }
}

// What operator<< writes, as a string.
template <typename T>
std::string
printed(T const & value)
{
    auto stream = std::ostringstream{};
    stream << value;
    return stream.str();
}

// Everything after the first line of a description.
inline std::string
afterFirstLine(std::string const & text)
{
    return text.substr(text.find('\n'));
}

// The log-likelihood of a position fix z with Laplace noise of scale 0.5 on each axis at p.
inline double
laplaceLogLikelihood(Eigen::Vector2d const & z, Eigen::Vector2d const & p)
{
    return -2 * std::log(2 * 0.5) - (z - p).lpNorm<1>() / 0.5;
}

// A position fix with Laplace noise of scale 0.5 on each axis, known only by its likelihood.
inline auto
makeLaplaceFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const & observed) {
                return laplaceLogLikelihood(observed, Emrys::block<Position>(inSpace, x));
            })
        ),
        z
    );
}

}  // namespace EmrysTest::RbParticle
