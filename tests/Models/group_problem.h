#pragma once

// What the tests of the models on a Lie group share (tests/Models/group_*.cpp, decisions.md [group-models]): an
// inertial state, a body pose of attitude, velocity, and position with a gyroscope bias, in the local frame and in the
// parent frame, its prior, the covariance of a Gaussian over it, a fix's noise, the body falling under gravity written
// with its Jacobian, and a gyroscope-driven attitude with a bias.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <cmath>
#include <type_traits>
#include <utility>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace carries = Emrys::carries;
namespace frames = Emrys::frames;
namespace methods = Emrys::methods;

namespace EmrysTest::GroupModels
{


struct Attitude : UnitQuaternion<>
{};

struct Velocity : Linear<3>
{};

struct Position : Linear<3>
{};

struct Bias : Linear<3>
{};

struct Twist : Linear<9>
{};

struct Fix : Linear<3>
{};

struct Body : PoseGroup<Attitude, Velocity, Position>
{};

using State = Composite<Body, Bias>;

// The same state with its pose in the parent frame: its differences are taken on the left.
struct WorldAttitude : UnitQuaternion<frames::Parent>
{};

struct WorldBody : PoseGroup<WorldAttitude, Velocity, Position, frames::Parent>
{};

using WorldState = Composite<WorldBody, Bias>;

using StateVector = Emrys::ValueVector<State>;
using StateMatrix = Emrys::DifferenceMatrix<State>;

inline StateVector
priorMean(double scale = 1.0)
{
    StateVector x;
    x << UnitQuaternion<>::exp(scale * Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 0.5, 1.0, -0.2, 1.5 * scale, -2.0,
        0.5, 0.01, -0.02, 0.03;
    return x;
}

inline StateMatrix
priorCovariance()
{
    StateMatrix a = StateMatrix::Identity();
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < 12; ++j)
        {
            a(i, j) += 0.05 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return 0.3 * a * a.transpose();
}

template <typename S>
StateMatrix
full(GaussianParams<S> const & g)
{
    return g.covarianceLower().template selfadjointView<Eigen::Lower>();
}

inline Eigen::Matrix3d
noise()
{
    return Eigen::Vector3d{0.04, 0.09, 0.02}.asDiagonal();
}

// The body falling under gravity with no other force, over its whole pose: X' = (R, v + g dt, p + v dt + g dt^2 / 2).
// The dynamics are group-affine, so over the pose's differences in either frame the Jacobian is the same at every
// estimate, and the function writes it: in the local frame the identity with dt I from velocity to position, and in
// the parent frame also g^ dt and g^ dt^2 / 2 from attitude to velocity and position. It counts its calls in \a calls,
// and in \a differentiated those made in a scalar other than double, which a method that differentiated it would make.
template <typename Pose = Body>
auto
fallingStep(int & calls, int & differentiated)
{
    return [&calls, &differentiated](auto const & in, auto const & out, auto const & x, double dt, auto & output) {
        using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
        ++calls;
        if constexpr (!std::is_same_v<T, double>)
        {
            ++differentiated;
        }
        Eigen::Matrix<T, 3, 1> const gravity{T(0), T(0), T(-9.81)};
        auto y = Emrys::zeros<T>(out);
        auto pose = block<Pose>(out, y);
        pose = block<Pose>(in, x);
        Eigen::Matrix<T, 3, 1> const velocity = pose.template segment<3>(4);
        pose.template segment<3>(4) += T(dt) * gravity;
        pose.template segment<3>(7) += T(dt) * velocity + T(0.5 * dt * dt) * gravity;
        Emrys::value(output) = y;
        if (Emrys::wantsJacobians(output))
        {
            auto && j = Emrys::jacobian(output);
            j.setIdentity();
            j.block(6, 3, 3, 3) = T(dt) * Eigen::Matrix<T, 3, 3>::Identity();
            if constexpr (std::is_same_v<typename Pose::Frame, frames::Parent>)
            {
                Eigen::Matrix<T, 3, 3> turn;
                turn << T(0), -gravity(2), gravity(1), gravity(2), T(0), -gravity(0), -gravity(1), gravity(0), T(0);
                j.block(3, 0, 3, 3) = T(dt) * turn;
                j.block(6, 0, 3, 3) = T(0.5 * dt * dt) * turn;
            }
        }
    };
}

// The falling body's model, declared affine() in its pose: f(X boxplus d) boxminus f(X) = F d at every X
// (decisions.md [affine-coordinates]).
template <typename Pose = Body>
auto
falling(int & calls, int & differentiated)
{
    using Rotation = std::conditional_t<std::is_same_v<Pose, Body>, Attitude, WorldAttitude>;
    return Emrys::processModel(
        fallingStep<Pose>(calls, differentiated),
        Emrys::writesJacobians(),
        Emrys::reads(path<Pose>),
        Emrys::writes(path<Pose>),
        Emrys::affine(path<Pose>),
        Emrys::continuousNoise(Emrys::on<Rotation>(1e-4), Emrys::on<Velocity>(1e-3))
    );
}

// The same model with no affine() named, whose Jacobian is taken at each step's mean.
template <typename Pose = Body>
auto
fallingEachStep(int & calls, int & differentiated)
{
    using Rotation = std::conditional_t<std::is_same_v<Pose, Body>, Attitude, WorldAttitude>;
    return Emrys::processModel(
        fallingStep<Pose>(calls, differentiated),
        Emrys::writesJacobians(),
        Emrys::reads(path<Pose>),
        Emrys::writes(path<Pose>),
        Emrys::continuousNoise(Emrys::on<Rotation>(1e-4), Emrys::on<Velocity>(1e-3))
    );
}

// An attitude turned at a gyro's rate less its bias, R' = R Exp((omega - b) dt), b' = b, declared affine() in the
// attitude, which it is given the bias: f(R [+] d) [-] f(R) = Exp(-(omega - b) dt)'s adjoint times d at every R.
// It counts its calls in \a calls.
template <bool Affine, bool Batched>
auto
gyro(int & calls)
{
    auto const turnOf = []<typename T>(auto const & in, auto const & column, double dt) {
        Eigen::Matrix<T, 3, 1> const rate{T(0.3), T(-0.5), T(0.8)};
        return Emrys::DifferenceVector<Attitude, T>{(rate - block<Bias>(in, column)) * T(dt)};
    };
    auto const step = [&calls, turnOf](auto const & in, auto const & out, auto const & x, double dt) {
        using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
        ++calls;
        auto y = Emrys::zeros<T>(out);
        block<Attitude>(out, y) =
            Emrys::plus<Attitude>(block<Attitude>(in, x), turnOf.template operator()<T>(in, x, dt));
        block<Bias>(out, y) = block<Bias>(in, x);
        return y;
    };
    auto const batchedStep = [&calls, turnOf](auto const & in, auto const & out, auto const & x, double dt, auto & y) {
        using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
        ++calls;
        auto && values = Emrys::values(y);
        for (Eigen::Index j = 0; j < x.cols(); ++j)
        {
            block<Attitude>(out, values.col(j)) =
                Emrys::plus<Attitude>(block<Attitude>(in, x.col(j)), turnOf.template operator()<T>(in, x.col(j), dt));
        }
        block<Bias>(out, values) = block<Bias>(in, x);
    };
    auto const noise = Emrys::continuousNoise(Emrys::on<Attitude>(1e-6), Emrys::on<Bias>(1e-6));
    auto const reads = Emrys::reads(path<Attitude>, path<Bias>);
    auto const writes = Emrys::writes(path<Attitude>, path<Bias>);
    if constexpr (Batched)
    {
        return Emrys::processModel(batchedStep, Emrys::batched(), reads, writes, Emrys::affine(path<Attitude>), noise);
    }
    else if constexpr (Affine)
    {
        return Emrys::processModel(step, reads, writes, Emrys::affine(path<Attitude>), noise);
    }
    else
    {
        return Emrys::processModel(step, reads, writes, noise);
    }
}

inline GaussianParams<Composite<Attitude, Bias>>
gyroPrior(double scale)
{
    using Gyro = Composite<Attitude, Bias>;
    Emrys::ValueVector<Gyro> mean;
    mean << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 0.05, -0.02, 0.03;
    Emrys::DifferenceMatrix<Gyro> a = Emrys::DifferenceMatrix<Gyro>::Identity();
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            a(i, j) += 0.4 * std::sin(1.0 + 3.0 * i + 7.0 * j);
        }
    }
    return GaussianParams<Gyro>{mean, scale * a * a.transpose()};
}
}  // namespace EmrysTest::GroupModels
