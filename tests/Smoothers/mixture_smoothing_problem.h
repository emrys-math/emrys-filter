#pragma once

// What the tests of the Gaussian mixture smoother and its history share (tests/Smoothers/mixture_smoothing.cpp,
// tests/Smoothers/mixture_history.cpp, [smoothing]).

#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Smoothers/GaussianMixtureHistory.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace EmrysTest::MixtureSmoothing
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

constexpr double accelDensity = 0.1;
constexpr double timeStep = 1.0;

inline auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{accelDensity};
}

inline Matrix4
initialCov()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    return cov;
}

// Two components for where the target starts, weights 0.6 and 0.4.
inline GaussianMixtureParams<State>
makePrior()
{
    auto prior = GaussianMixtureParams<State>{State{}};
    prior.add(std::log(0.6), Vector4{0.0, 0.0, 1.0, 0.5}, initialCov());
    prior.add(std::log(0.4), Vector4{3.0, -2.0, 0.5, 1.0}, initialCov());
    return prior;
}

Eigen::Matrix2d const R{{1.0, 0.2}, {0.2, 0.8}};

// A position fix, z = p + v, with noise \a noise, a Gaussian or a mixture.
template <typename Noise>
auto
makeFix(Eigen::Vector2d const & z, Noise noise)
{
    return observe(
        Emrys::methods::linearized(),
        Emrys::measurementModel(
            Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
            additiveNoise(std::move(noise))
        ),
        z
    );
}

inline auto
makeFix(Eigen::Vector2d const & z)
{
    return makeFix(z, GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), R});
}

// A target turning slowly, seen at step k.
inline Eigen::Vector2d
fixAt(int k)
{
    return Eigen::Vector2d{1.0, 0.5} * k + 0.8 * Eigen::Vector2d{std::cos(0.7 * k), std::sin(1.3 * k)};
}

}  // namespace EmrysTest::MixtureSmoothing
