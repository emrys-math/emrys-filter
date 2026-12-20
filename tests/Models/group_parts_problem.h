#pragma once

// What the tests of the parts of a PoseGroup share (tests/Models/group_part*.cpp, [pose-parts]): the states with a
// pose and its parts, and the models written over a part and over the whole state.

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/PoseConversion.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <cmath>
#include <numbers>

using Emrys::block;
using Emrys::Composite;
using Emrys::Linear;
using Emrys::path;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace EmrysTest::GroupParts
{

struct Attitude : UnitQuaternion<>
{};

struct Velocity : Linear<3>
{};

struct Position : Linear<3>
{};

struct Foot : Linear<3>
{};

struct Bias : Linear<3>
{};

struct Fix : Linear<3>
{};

struct Body : PoseGroup<Attitude, Velocity, Position, Foot>
{};

using State = Composite<Body, Bias>;

using StateVector = Emrys::ValueVector<State>;
using StateMatrix = Emrys::DifferenceMatrix<State>;

Eigen::Vector3d const rate{0.3, -0.5, 0.8};  // the body's turn rate, known

inline StateVector
priorMean()
{
    StateVector x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 0.5, 1.0, -0.2, 1.5, -2.0, 0.5, 2.0, 0.3,
        -1.0, 0.01, -0.02, 0.03;
    return x;
}

inline StateMatrix
priorCovariance()
{
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 15; ++i)
    {
        for (int j = 0; j < 15; ++j)
        {
            a(i, j) += 0.05 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return 0.3 * a * a.transpose();
}

inline Eigen::Matrix3d
fixNoise()
{
    return Eigen::Vector3d{0.04, 0.09, 0.02}.asDiagonal();
}

// A pose with a child, and the same blocks as a Composite of the parent's pose and the child: the tree's group is the
// product of its nodes' ([pose-groups]).
struct Knee : UnitQuaternion<>
{};

struct Ankle : Linear<3>
{};

struct Shin : PoseGroup<Knee, Ankle>
{};

struct Robot : PoseGroup<Attitude, Position, Shin>
{};

struct Trunk : PoseGroup<Attitude, Position>
{};

using Tree = Composite<Robot, Bias>;

// The attitude turned by a known rate, returning its Jacobian over the attitude's own differences.
inline auto
turning()
{
    return Emrys::processModel(
        [](auto const & in, auto const & out, auto const & x, double dt, auto & output) {
            Eigen::Quaterniond const step = UnitQuaternion<>::exp((dt * rate).eval());
            Eigen::Quaterniond const q{UnitQuaternion<>::map(block<Attitude>(in, x))};
            auto y = Emrys::zeros<double>(out);
            block<Attitude>(out, y) = (q * step).coeffs();
            Emrys::value(output) = y;
            if (Emrys::wantsJacobians(output))
            {
                Emrys::jacobian(output) = step.toRotationMatrix().transpose();
            }
        },
        Emrys::writesJacobians(),
        Emrys::reads(path<Attitude>),
        Emrys::writes(path<Attitude>),
        Emrys::continuousNoise(0.01 * Eigen::Matrix3d::Identity())
    );
}

// Two poses that share the attitude, and their Join.
struct LeftFoot : Linear<3>
{};

struct RightFoot : Linear<3>
{};

struct Legs : PoseGroup<Attitude, LeftFoot, RightFoot>
{};

struct Walking : Emrys::Join<Trunk, Legs>
{};

}  // namespace EmrysTest::GroupParts
