#pragma once

// What the tests of the filters on a large fixed-size state share (tests/Filters/large_fixed*.cpp, [allocation]):
// the constant-velocity state and its fix, and the Kalman recursion in plain dynamic-size Eigen.

#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include <cmath>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::toGaussian;

namespace EmrysTest::LargeFixed
{

constexpr int Half = 5;           // the position's coordinates, and the velocity's
constexpr double density = 0.1;   // the acceleration's spectral density
constexpr double timeStep = 1.0;  // the step

struct Position : Linear<Half>
{};

struct Velocity : Linear<Half>
{};

using State = Composite<Position, Velocity>;
using StateVector = Eigen::Matrix<double, 2 * Half, 1>;
using StateMatrix = Eigen::Matrix<double, 2 * Half, 2 * Half>;
using FixVector = Eigen::Matrix<double, Half, 1>;
using FixMatrix = Eigen::Matrix<double, Half, Half>;

inline GaussianParams<State>
makeInitial()
{
    StateMatrix cov = StateMatrix::Zero();
    for (int i = 0; i < Half; ++i)
    {
        cov(i, i) = 4.0 + 0.5 * i;
        cov(Half + i, Half + i) = 1.0 + 0.1 * i;
        cov(i, Half + i) = cov(Half + i, i) = 0.8;
    }
    StateVector mean = StateVector::Zero();
    mean.tail<Half>().setLinSpaced(0.2, 1.0);
    return {State{}, mean, cov};
}

inline FixMatrix
fixNoise()
{
    FixMatrix r = FixMatrix::Identity();
    for (int i = 0; i + 1 < Half; ++i)
    {
        r(i, i + 1) = r(i + 1, i) = 0.2;
    }
    return r;
}

template <typename Method, typename... Args>
auto
makeFix(FixVector const & z, Method const & method, Args const &... args)
{
    auto const position = [](auto const & inSpace, auto const &, auto const & x) {
        return Emrys::block<Position>(inSpace, x);
    };
    return observe(
        method,
        Emrys::measurementModel(
            position,
            Emrys::reads(Emrys::path<Position>),
            additiveNoise(GaussianParams<Linear<Half>>{FixVector::Zero(), fixNoise()})
        ),
        z,
        args...
    );
}

inline FixVector
fixAt(int k)
{
    auto z = FixVector{};
    for (int i = 0; i < Half; ++i)
    {
        z(i) = 0.6 * k * (i + 1) + 0.3 * std::cos(1.7 * k + i);
    }
    return z;
}

// The Kalman recursion of the constant-velocity model and the fix, in dynamic-size Eigen, whose
// products Eigen sends to its run-time kernels: k steps from the initial Gaussian.
inline std::pair<Eigen::VectorXd, Eigen::MatrixXd>
handRecursion(int steps)
{
    Eigen::Index const n = 2 * Half;
    Eigen::MatrixXd const identity = Eigen::MatrixXd::Identity(Half, Half);
    Eigen::MatrixXd f = Eigen::MatrixXd::Identity(n, n);
    f.topRightCorner(Half, Half) = timeStep * identity;
    Eigen::MatrixXd q = Eigen::MatrixXd::Zero(n, n);
    q << std::pow(timeStep, 3) / 3 * identity, timeStep * timeStep / 2 * identity, timeStep * timeStep / 2 * identity,
        timeStep * identity;
    q *= density;
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(Half, n);
    h.leftCols(Half) = identity;
    Eigen::MatrixXd const r = fixNoise();
    auto const initial = makeInitial();
    Eigen::VectorXd x = initial.mean();
    Eigen::MatrixXd p = initial.covarianceLower();
    p.triangularView<Eigen::StrictlyUpper>() = p.transpose();
    for (int k = 1; k <= steps; ++k)
    {
        x = (f * x).eval();
        p = (f * p * f.transpose() + q).eval();
        Eigen::MatrixXd const s = h * p * h.transpose() + r;
        Eigen::MatrixXd const gain = p * h.transpose() * s.inverse();
        Eigen::VectorXd const z = fixAt(k);
        x = (x + gain * (z - h * x)).eval();
        p = ((Eigen::MatrixXd::Identity(n, n) - gain * h) * p).eval();
    }
    return {x, p};
}

// The state of a filter over a form, as a Gaussian, must equal the recursion's to tolerance.
template <typename Form>
void
expectRecursion(Form const & form, int steps, double tolerance)
{
    auto const gaussian = toGaussian(form);
    ASSERT_TRUE(gaussian) << "the form has no moments";
    auto const [mean, cov] = handRecursion(steps);
    Eigen::MatrixXd full = gaussian->covarianceLower();
    full.triangularView<Eigen::StrictlyUpper>() = full.transpose();
    EXPECT_LT((gaussian->mean() - mean).norm(), tolerance);
    EXPECT_LT((full - cov).norm(), tolerance);
}

inline auto
makeModel()
{
    return ConstantVelocity<Position, Velocity>{density};
}

constexpr int steps = 3;

// The tolerance: the recursions differ only in the order of their rounding, over three steps of a
// covariance whose entries are at most about ten.
constexpr double tolerance = 1e-10;

}  // namespace EmrysTest::LargeFixed
