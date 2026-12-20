#pragma once

// What the tests of ProcessModel and Measurement share (tests/Models/models.cpp, tests/Models/model_measurements.cpp,
// tests/Models/model_methods*.cpp).

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <memory_resource>
#include <numbers>
#include <span>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::ConstantAcceleration;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::logLikelihood;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::OrnsteinUhlenbeck;
using Emrys::path;
using Emrys::reads;
using Emrys::ScalarOf;
using Emrys::StationaryVariance;
using Emrys::TimeConstant;
using Emrys::Zero;

namespace EmrysTest::Models
{

constexpr double pi = std::numbers::pi;

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Acceleration : Linear<2>
{};

struct Bias : Linear<1>
{};

using State = Composite<Position, Velocity, Acceleration, Bias>;

using Vector7 = Eigen::Matrix<double, 7, 1>;
using Matrix7 = Eigen::Matrix<double, 7, 7>;

constexpr double jerkDensity = 0.3;  // jerk spectral density
constexpr double tau = 20.0;         // bias time constant
constexpr double biasVar = 0.04;     // bias stationary variance
constexpr double timeStep = 0.5;

inline Matrix7
makeCov()
{
    auto a = Matrix7{};
    for (int i = 0; i < 7; ++i)
    {
        for (int j = 0; j < 7; ++j)
        {
            a(i, j) = 0.1 * (i + 1) - 0.07 * j + (i == j ? 1.0 : 0.0);
        }
    }
    return a * a.transpose() / 4 + 0.1 * Matrix7::Identity();
}

inline GaussianParams<State>
makeState()
{
    return {State{}, Vector7{10.0, -5.0, 1.0, 2.0, 0.1, -0.2, 0.3}, makeCov()};
}

inline auto
makeModel()
{
    return blockwise(
        ConstantAcceleration<Position, Velocity, Acceleration>{jerkDensity},
        OrnsteinUhlenbeck<Bias>{TimeConstant{tau}, StationaryVariance{biasVar}}
    );
}

// The closed-form transition and process noise of makeModel() over timeStep.
inline Matrix7
transitionMatrix()
{
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    Matrix7 f = Matrix7::Zero();
    f.block<2, 2>(0, 0) = i2;
    f.block<2, 2>(0, 2) = timeStep * i2;
    f.block<2, 2>(0, 4) = timeStep * timeStep / 2 * i2;
    f.block<2, 2>(2, 2) = i2;
    f.block<2, 2>(2, 4) = timeStep * i2;
    f.block<2, 2>(4, 4) = i2;
    f(6, 6) = std::exp(-timeStep / tau);
    return f;
}

inline Matrix7
processNoise()
{
    Eigen::Matrix2d const i2 = Eigen::Matrix2d::Identity();
    auto const chain = Eigen::Matrix3d{
        {std::pow(timeStep, 5) / 20, std::pow(timeStep, 4) / 8, std::pow(timeStep, 3) / 6},
        {std::pow(timeStep, 4) / 8, std::pow(timeStep, 3) / 3, timeStep * timeStep / 2},
        {std::pow(timeStep, 3) / 6, timeStep * timeStep / 2, timeStep}
    };
    Matrix7 noise = Matrix7::Zero();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            noise.block<2, 2>(2 * i, 2 * j) = jerkDensity * chain(i, j) * i2;
        }
    }
    double const phi = std::exp(-timeStep / tau);
    noise(6, 6) = biasVar * (1 - phi * phi);
    return noise;
}

// A position fix with a common bias on both axes: z = p + b [1 1]^T + v.
Eigen::Matrix<double, 2, 7> const H{{1, 0, 0, 0, 0, 0, 1}, {0, 1, 0, 0, 0, 0, 1}};

Eigen::Matrix2d const R{{0.5, 0.1}, {0.1, 0.4}};

inline GaussianParams<Linear<2>>
makeNoise()
{
    return {Eigen::Vector2d::Zero(), R};
}

// The fix's measurement function, h(p, b) = p + b [1 1]^T, of its input's Position and Bias. A test
// calls it from a function of its own, so it deduces its scalar rather than taking it as a template
// parameter.
auto const biasedPosition = [](auto const & inSpace, auto const &, auto const & x) {
    using T = ScalarOf<decltype(x)>;
    return Eigen::Matrix<T, 2, 1>{
        block<Position>(inSpace, x) + Eigen::Matrix<T, 2, 1>::Constant(block<Bias>(inSpace, x)(0))
    };
};

// The fix as a model with additive noise.
inline auto
makeFixModel()
{
    return measurementModel(biasedPosition, reads(path<Position>, path<Bias>), additiveNoise(makeNoise()));
}

template <typename Method>
auto
makeFix(Eigen::Vector2d const & z, Method const & method)
{
    return observe(method, makeFixModel(), z);
}

struct KalmanStep
{
    Vector7 mean;
    Matrix7 cov;
    double logLikelihood;
    double nis;
};

inline KalmanStep
kalman(
    Vector7 const & mean,
    Matrix7 const & cov,
    Eigen::Vector2d const & z,
    Eigen::Matrix2d const & r,
    Eigen::Vector2d const & offset = Eigen::Vector2d::Zero()
)
{
    Eigen::Matrix2d const s = H * cov * H.transpose() + r;
    Eigen::Matrix<double, 7, 2> const k = cov * H.transpose() * s.inverse();
    Eigen::Vector2d const innovation = z - H * mean - offset;
    double const nis = innovation.dot(s.inverse() * innovation);
    return {
        mean + k * innovation,
        (Matrix7::Identity() - k * H) * cov,
        -0.5 * (2 * std::log(2 * pi) + std::log(s.determinant()) + nis),
        nis
    };
}

// A drift that reverts to an offset, each two-dimensional.
struct Drift : Linear<2>
{};

struct DriftOffset : Linear<2>
{};

}  // namespace EmrysTest::Models
