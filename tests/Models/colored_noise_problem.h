#pragma once

// What the tests of ColoredNoise share (tests/Models/colored_noise*.cpp, decisions.md [colored-noise]): a state of a
// position and colored noise of every kind of piece but the general one, two coordinates a state; the same state built
// by hand, a tag per block, and its model; the pieces' parameters; a correlated prior; and the position's sensor.

#include <EmrysFilter/Models/ColoredNoise.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <cmath>

using Emrys::ColoredNoise;
using Emrys::ColoredNoiseStates;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::DampedOscillator;
using Emrys::DampingRatio;
using Emrys::FixedStepModel;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::LinearTimeDerivative;
using Emrys::NaturalFrequency;
using Emrys::OuCascadeOf;
using Emrys::OuProcess;
using Emrys::RandomWalk;
using Emrys::StationaryVariance;
using Emrys::TimeConstant;
using Emrys::weighted;

namespace methods = Emrys::methods;

namespace EmrysTest::Colored
{

struct Position : Linear<2>
{};

using WalkCascade = OuCascadeOf<OuProcess<>, OuProcess<>, RandomWalk<>>;
using HeldCascade = OuCascadeOf<OuProcess<>, Constant<>>;

// Every kind of piece but the general one, two coordinates a state.
struct GyroError : ColoredNoiseStates<2, RandomWalk<>, OuProcess<>, DampedOscillator<>, WalkCascade, HeldCascade>
{};

using State = Composite<Position, GyroError>;

// The same states, each a block of its own tag, in the same order.
struct Walk : Linear<2>
{};

struct Slow : Linear<2>
{};

struct Swing : Linear<2>
{};

struct SwingRate : Linear<2>
{};

struct Top : Linear<2>
{};

struct Middle : Linear<2>
{};

struct Bottom : Linear<2>
{};

struct Upper : Linear<2>
{};

struct Held : Linear<2>
{};

using HandState = Composite<Position, Walk, Slow, Swing, SwingRate, Top, Middle, Bottom, Upper, Held>;

constexpr int HandSize = 20;
using HandVector = Eigen::Matrix<double, HandSize, 1>;
using HandMatrix = Eigen::Matrix<double, HandSize, HandSize>;

// The pieces' parameters.
constexpr double walkDensity = 0.02;
constexpr double slowTime = 3.0;
constexpr double slowVariance = 0.4;
constexpr double frequency = 1.3;
constexpr double damping = 0.2;
constexpr double swingVariance = 0.25;
constexpr double topTime = 0.5;
constexpr double topVariance = 0.3;
constexpr double middleTime = 4.0;
constexpr double middleVariance = 0.1;
constexpr double bottomDensity = 0.01;
constexpr double upperTime = 2.0;
constexpr double upperVariance = 0.2;

inline auto
gyroError()
{
    return ColoredNoise<GyroError>{
        RandomWalk<>{walkDensity},
        OuProcess<>{TimeConstant{slowTime}, StationaryVariance{slowVariance}},
        weighted(
            DampedOscillator<>{NaturalFrequency{frequency}, DampingRatio{damping}, StationaryVariance{swingVariance}},
            1.0,
            0.3
        ),
        weighted(
            Emrys::ouCascade(
                OuProcess<>{TimeConstant{topTime}, StationaryVariance{topVariance}},
                OuProcess<>{TimeConstant{middleTime}, StationaryVariance{middleVariance}},
                RandomWalk<>{bottomDensity}
            ),
            1.0,
            0.5,
            0.25
        ),
        Emrys::ouCascade(OuProcess<>{TimeConstant{upperTime}, StationaryVariance{upperVariance}}, Constant<>{})
    };
}

inline auto
handBuilt()
{
    return Emrys::blockwise(
        RandomWalk<Position>{0.05},
        RandomWalk<Walk>{walkDensity},
        OuProcess<Slow>{TimeConstant{slowTime}, StationaryVariance{slowVariance}},
        DampedOscillator<Swing, SwingRate>{
            NaturalFrequency{frequency},
            DampingRatio{damping},
            StationaryVariance{swingVariance}
        },
        Emrys::ouCascade(
            OuProcess<Top>{TimeConstant{topTime}, StationaryVariance{topVariance}},
            OuProcess<Middle>{TimeConstant{middleTime}, StationaryVariance{middleVariance}},
            RandomWalk<Bottom>{bottomDensity}
        ),
        Emrys::ouCascade(OuProcess<Upper>{TimeConstant{upperTime}, StationaryVariance{upperVariance}}, Constant<Held>{})
    );
}

// A mean and a positive definite covariance, correlated between every pair of coordinates.
inline HandVector
priorMean()
{
    HandVector mean;
    for (int i = 0; i < HandSize; ++i)
    {
        mean(i) = std::sin(0.7 * i + 0.2);
    }
    return mean;
}

inline HandMatrix
priorCovariance()
{
    HandMatrix a;
    for (int i = 0; i < HandSize; ++i)
    {
        for (int j = 0; j < HandSize; ++j)
        {
            a(i, j) = 0.2 * std::sin(1.0 + 2.0 * i + 3.0 * j);
        }
    }
    return a * a.transpose() + 0.1 * HandMatrix::Identity();
}

// The covariance of a Gaussian, both triangles.
template <typename G>
inline auto
covarianceOf(G const & gaussian)
{
    return gaussian.covarianceLower().template selfadjointView<Eigen::Lower>().toDenseMatrix();
}

// The position read by its matrix.
inline Eigen::Matrix2d const sensor{{1.0, 0.2}, {-0.1, 0.9}};
inline Eigen::Matrix2d const sensorNoise{{0.04, 0.01}, {0.01, 0.09}};

}  // namespace EmrysTest::Colored
