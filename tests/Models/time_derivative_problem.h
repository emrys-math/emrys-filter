#pragma once

// What the tests of the time-derivative models share (tests/Models/time_derivative*.cpp,
// [time-derivative-models]): the linear system, the oscillator, and the pendulum, and the step of the integrator.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include "standard_policies.h"

#include <gtest/gtest.h>

#include <unsupported/Eigen/MatrixFunctions>

#include <array>
#include <cmath>
#include <execution>
#include <random>

using Emrys::block;
using Emrys::Composite;
using Emrys::continuousNoise;
using Emrys::diffBlock;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::writes;

namespace EmrysTest::TimeDerivatives
{

struct Angle : Linear<1>
{};

struct Rate : Linear<1>
{};

using Swinging = Composite<Angle, Rate>;

double const stiffness = 4.0;  // the oscillator's and the pendulum's omega squared
double const rateNoise = 0.3;  // the spectral density on the rate

// x'' = -omega^2 x, returning the derivative, generic in its scalar.
template <typename Step = Emrys::ReturnsTimeDerivative<>>
auto
oscillator(Step step = {})
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Angle>(outSpace, d) = block<Rate>(inSpace, x);
            diffBlock<Rate>(outSpace, d) = T(-stiffness) * block<Angle>(inSpace, x);
            return d;
        },
        step,
        reads(path<Angle>, path<Rate>),
        writes(path<Angle>, path<Rate>),
        continuousNoise(on<Rate>(rateNoise))
    );
}

// The pendulum, x'' = -omega^2 sin x, generic in its scalar.
template <typename Step = Emrys::ReturnsTimeDerivative<>>
auto
pendulum(Step step = {})
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Angle>(outSpace, d) = block<Rate>(inSpace, x);
            diffBlock<Rate>(outSpace, d)(0) = T(-stiffness) * Eigen::numext::sin(block<Angle>(inSpace, x)(0));
            return d;
        },
        step,
        reads(path<Angle>, path<Rate>),
        writes(path<Angle>, path<Rate>),
        continuousNoise(on<Rate>(rateNoise))
    );
}

inline GaussianParams<Swinging>
swingingPrior()
{
    return {Eigen::Vector2d{0.8, -0.5}, Eigen::Matrix2d{{0.04, 0.01}, {0.01, 0.09}}};
}

Eigen::Matrix2d const oscillatorMatrix{{0.0, 1.0}, {-stiffness, 0.0}};

// The process noise of count steps of RK4 over dt from x, integrated with the mean as the library integrates it:
// dQ = A(x) Q + Q A(x)^T + L(x) qc L(x)^T + qw from Q = 0, through the stages of x' = f(x).
template <typename F, typename A, typename L>
Eigen::Matrix2d
rk4Noise(
    F const & f,
    A const & a,
    L const & l,
    Eigen::Vector2d x,
    double qc,
    Eigen::Matrix2d const & qw,
    double dt,
    int count
)
{
    double const h = dt / double(count);
    Eigen::Matrix2d q = Eigen::Matrix2d::Zero();
    auto const slope = [&](Eigen::Vector2d const & s, Eigen::Matrix2d const & p) -> Eigen::Matrix2d {
        Eigen::Matrix2d const ap = a(s) * p;
        Eigen::Vector2d const ls = l(s);
        return ap + ap.transpose() + qc * ls * ls.transpose() + qw;
    };
    for (int n = 0; n < count; ++n)
    {
        Eigen::Vector2d const k1 = f(x);
        Eigen::Matrix2d const s1 = slope(x, q);
        Eigen::Vector2d const x2 = x + h / 2.0 * k1;
        Eigen::Vector2d const k2 = f(x2);
        Eigen::Matrix2d const s2 = slope(x2, q + h / 2.0 * s1);
        Eigen::Vector2d const x3 = x + h / 2.0 * k2;
        Eigen::Vector2d const k3 = f(x3);
        Eigen::Matrix2d const s3 = slope(x3, q + h / 2.0 * s2);
        Eigen::Vector2d const x4 = x + h * k3;
        Eigen::Vector2d const k4 = f(x4);
        Eigen::Matrix2d const s4 = slope(x4, q + h * s3);
        x += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        q += h / 6.0 * (s1 + 2.0 * s2 + 2.0 * s3 + s4);
    }
    return q;
}

// Two propagations agree in their means and in their covariances' lower triangles to within tolerance.
template <typename A, typename B>
void
expectSamePropagation(A const & a, B const & b, double tolerance)
{
    EXPECT_LT((a.mean() - b.mean()).norm(), tolerance);
    Eigen::MatrixXd const lowerA = a.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), tolerance);
}

}  // namespace EmrysTest::TimeDerivatives
