// Process models whose function returns the time derivative of the blocks it writes, returnsTimeDerivative()
// (decisions.md [time-derivative-models]), in Models/TimeDerivatives.h and Models/NamedArguments.h: on a linear
// system the step is the fourth-order Taylor polynomial of the exact transition, step for step of the integrator,
// and the linearized propagation is F P F^T + Q with that F; on a harmonic oscillator the error falls as the fourth
// power of the integrator's step; a Jacobian the function writes is carried through the stages as automatic
// differentiation carries it, on a pendulum and over several steps of the integrator; a unit quaternion turned at a
// constant rate is moved as the increment model of the same turn moves it; a whole-state model integrates as one
// with reads() and writes(). The noise and the moments are in time_derivative_noise.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include "standard_policies.h"
#include "Models/time_derivative_problem.h"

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
using Emrys::DifferenceVector;
using Emrys::GaussianParams;
using Emrys::IntegrationStep;
using Emrys::Linear;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::returnsTimeDerivative;
using Emrys::writes;

namespace methods = Emrys::methods;
using namespace EmrysTest::TimeDerivatives;

namespace
{

// The same oscillator writing its derivative and the derivative's Jacobian.
template <typename Step = Emrys::ReturnsTimeDerivative<>>
auto
oscillatorWritten(Step step = {})
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Emrys::value(y) = Eigen::Vector2d{block<Rate>(inSpace, x)(0), -stiffness * block<Angle>(inSpace, x)(0)};
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y) = Eigen::Matrix2d{{0.0, 1.0}, {-stiffness, 0.0}};
            }
        },
        step,
        Emrys::writesJacobians(),
        reads(path<Angle>, path<Rate>),
        writes(path<Angle>, path<Rate>),
        continuousNoise(on<Rate>(rateNoise))
    );
}

// The same pendulum writing its derivative and the derivative's Jacobian, by block.
template <typename Step = Emrys::ReturnsTimeDerivative<>>
auto
pendulumWritten(Step step = {})
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            double const angle = block<Angle>(inSpace, x)(0);
            Emrys::value(y) = Eigen::Vector2d{block<Rate>(inSpace, x)(0), -stiffness * std::sin(angle)};
            if (Emrys::wantsJacobian<Angle>(y))
            {
                Emrys::jacobian<Angle>(y) = Eigen::Vector2d{0.0, -stiffness * std::cos(angle)};
            }
            if (Emrys::wantsJacobian<Rate>(y))
            {
                Emrys::jacobian<Rate>(y) = Eigen::Vector2d{1.0, 0.0};
            }
        },
        step,
        Emrys::writesJacobians(),
        reads(path<Angle>, path<Rate>),
        writes(path<Angle>, path<Rate>),
        continuousNoise(on<Rate>(rateNoise))
    );
}

// One step of RK4 on x' = A x: the fourth-order Taylor polynomial of exp(A h).
Eigen::Matrix2d
rk4Transition(Eigen::Matrix2d const & a, double h)
{
    Eigen::Matrix2d const ah = a * h;
    Eigen::Matrix2d const ah2 = ah * ah;
    return Eigen::Matrix2d::Identity() + ah + ah2 / 2.0 + ah2 * ah / 6.0 + ah2 * ah2 / 24.0;
}

// The process noise on the rate of the oscillator's one step dt, the covariance equation integrated by RK4.
Eigen::Matrix2d
oscillatorNoise(double dt, int count = 1)
{
    Eigen::Matrix2d qw = Eigen::Matrix2d::Zero();
    qw(1, 1) = rateNoise;
    return rk4Noise(
        [](Eigen::Vector2d const & s) -> Eigen::Vector2d {
            return oscillatorMatrix * s;
        },
        [](Eigen::Vector2d const &) -> Eigen::Matrix2d {
            return oscillatorMatrix;
        },
        [](Eigen::Vector2d const &) -> Eigen::Vector2d {
            return Eigen::Vector2d::Zero();
        },
        Eigen::Vector2d::Zero(),
        0.0,
        qw,
        dt,
        count
    );
}

}  // namespace

TEST(TimeDerivativeModels, LinearStepIsTheTaylorPolynomialOfTheExponential)
{
    Eigen::Vector2d const x{0.8, -0.5};
    double const dt = 0.3;
    Eigen::Vector2d const once = Emrys::propagate(Swinging{}, x, oscillator(), dt);
    EXPECT_LT((once - rk4Transition(oscillatorMatrix, dt) * x).norm(), 1e-15);

    // Over 0.3 with steps of at most 0.07, five steps of 0.06.
    Eigen::Vector2d const five =
        Emrys::propagate(Swinging{}, x, oscillator(returnsTimeDerivative(IntegrationStep{0.07})), dt);
    Eigen::Matrix2d const step = rk4Transition(oscillatorMatrix, dt / 5.0);
    Eigen::Matrix2d transition = Eigen::Matrix2d::Identity();
    for (int n = 0; n < 5; ++n)
    {
        transition = step * transition;
    }
    EXPECT_LT((five - transition * x).norm(), 1e-14);
}

TEST(TimeDerivativeModels, ErrorFallsAsTheFourthPowerOfTheStep)
{
    // The exact solution of x'' = -omega^2 x.
    Eigen::Vector2d const x{0.8, -0.5};
    double const dt = 1.0;
    double const omega = std::sqrt(stiffness);
    Eigen::Vector2d const exact{
        x(0) * std::cos(omega * dt) + x(1) / omega * std::sin(omega * dt),
        -x(0) * omega * std::sin(omega * dt) + x(1) * std::cos(omega * dt)
    };
    auto const errorWithStep = [&](double h) {
        Eigen::Vector2d const moved =
            Emrys::propagate(Swinging{}, x, oscillator(returnsTimeDerivative(IntegrationStep{h})), dt);
        return (moved - exact).norm();
    };
    double const coarse = errorWithStep(0.1);
    double const fine = errorWithStep(0.05);
    EXPECT_LT(coarse, 1e-4);
    EXPECT_GT(coarse / fine, 14.0);
    EXPECT_LT(coarse / fine, 18.0);
}

TEST(TimeDerivativeModels, LinearizedPropagationIsByTheStepsTransition)
{
    // F P F^T + Q, with F the RK4 transition and Q the covariance equation integrated through its stages.
    auto const prior = swingingPrior();
    double const dt = 0.2;
    Eigen::Matrix2d const f = rk4Transition(oscillatorMatrix, dt);
    Eigen::Matrix2d const expected = f * *prior.covariance() * f.transpose() + oscillatorNoise(dt);
    for (auto const & propagated :
         {Emrys::propagate(methods::linearized(), prior, oscillator(), dt),
          Emrys::propagate(methods::linearized(), prior, oscillatorWritten(), dt)})
    {
        EXPECT_LT((propagated.mean() - f * prior.mean()).norm(), 1e-15);
        EXPECT_LT((*propagated.covariance() - expected).norm(), 1e-14);
    }
}

TEST(TimeDerivativeModels, WrittenJacobiansAreCarriedAsDifferentiationCarriesThem)
{
    auto const prior = swingingPrior();
    double const dt = 0.25;
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), prior, pendulumWritten(), dt),
        Emrys::propagate(methods::linearized(), prior, pendulum(), dt),
        1e-14
    );
    // Over four steps of the integrator, whose Jacobians are multiplied.
    auto const fourSteps = returnsTimeDerivative(IntegrationStep{0.07});
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), prior, pendulumWritten(fourSteps), dt),
        Emrys::propagate(methods::linearized(), prior, pendulum(fourSteps), dt),
        1e-14
    );
}

TEST(TimeDerivativeModels, StepsOfTheIntegratorCompose)
{
    // Over 0.1 with steps of at most 0.03, four steps of 0.025, as four propagations of one step each.
    Eigen::Vector2d const x{0.8, -0.5};
    Eigen::Vector2d const together =
        Emrys::propagate(Swinging{}, x, pendulum(returnsTimeDerivative(IntegrationStep{0.03})), 0.1);
    Eigen::Vector2d apart = x;
    for (int n = 0; n < 4; ++n)
    {
        apart = Emrys::propagate(Swinging{}, apart, pendulum(), 0.025);
    }
    EXPECT_LT((together - apart).norm(), 1e-15);
}

TEST(TimeDerivativeModels, SigmaPointsOfADiscretizedModelPropagateThroughTheIntegrator)
{
    // On a linear system every method's propagation of the discretized step is F P F^T + Q, and linearization
    // propagates the model and its discretization alike.
    auto const prior = swingingPrior();
    double const dt = 0.2;
    auto const linearized = Emrys::propagate(methods::linearized(), prior, oscillator(), dt);
    expectSamePropagation(
        Emrys::propagate(methods::unscented(), prior, Emrys::discretized(oscillator()), dt),
        linearized,
        1e-14
    );
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), prior, Emrys::discretized(oscillator()), dt),
        linearized,
        1e-300
    );
}

namespace
{

struct Attitude : Emrys::UnitQuaternion<>
{};

struct Spin : Linear<3>
{};

using Spinning = Composite<Attitude, Spin>;

GaussianParams<Spinning>
spinningPrior()
{
    Eigen::Quaterniond const q = Emrys::UnitQuaternion<>::exp(DifferenceVector<Attitude>{0.3, -0.2, 1.0});
    Emrys::ValueVector<Spinning> mean;
    mean << q.coeffs(), 0.4, -0.7, 1.3;
    Eigen::Matrix<double, 6, 6> a;
    for (Eigen::Index i = 0; i < 6; ++i)
    {
        for (Eigen::Index j = 0; j < 6; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return {mean, 0.05 * (a * a.transpose() + 0.5 * Eigen::Matrix<double, 6, 6>::Identity())};
}

// The attitude turning at the spin, which holds: its derivative is the spin, and the spin's is zero.
auto
spinningDerivative()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Attitude>(outSpace, d) = block<Spin>(inSpace, x);
            return d;
        },
        returnsTimeDerivative(),
        reads(path<Attitude>, path<Spin>),
        writes(path<Attitude>, path<Spin>),
        continuousNoise(on<Attitude>(0.01), on<Spin>(0.02))
    );
}

// The same, writing the derivative's Jacobian: the identity in the spin's columns.
auto
spinningDerivativeWritten()
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Emrys::value(y) << block<Spin>(inSpace, x), Eigen::Vector3d::Zero();
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y).setZero();
                Emrys::jacobian(y).template block<3, 3>(0, 3).setIdentity();
            }
        },
        returnsTimeDerivative(),
        Emrys::writesJacobians(),
        reads(path<Attitude>, path<Spin>),
        writes(path<Attitude>, path<Spin>),
        continuousNoise(on<Attitude>(0.01), on<Spin>(0.02))
    );
}

// The same turn as an increment, exact: the spin holds over the step, so the turn is the spin times the step.
auto
spinningIncrement()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Attitude>(outSpace, d) = T(dt) * block<Spin>(inSpace, x);
            return d;
        },
        Emrys::returnsIncrement(),
        reads(path<Attitude>, path<Spin>),
        writes(path<Attitude>, path<Spin>),
        continuousNoise(on<Attitude>(0.01), on<Spin>(0.02))
    );
}

}  // namespace

TEST(TimeDerivativeModels, UnitQuaternionTurnsAsTheIncrementModelTurnsIt)
{
    auto const prior = spinningPrior();
    double const dt = 0.1;
    auto const increment = Emrys::propagate(methods::linearized(), prior, spinningIncrement(), dt);
    // The increment model's Q is the spectral densities times the step; the covariance equation's, which RK4
    // integrates exactly where the spin's noise enters the attitude as its integral, adds the turn the spin's noise
    // makes over the step: qs dt^3 / 3 on the attitude and qs dt^2 / 2 between attitude and spin.
    Eigen::Matrix<double, 6, 6> added = Eigen::Matrix<double, 6, 6>::Zero();
    added.topLeftCorner<3, 3>() = 0.02 * dt * dt * dt / 3.0 * Eigen::Matrix3d::Identity();
    added.bottomLeftCorner<3, 3>() = 0.02 * dt * dt / 2.0 * Eigen::Matrix3d::Identity();
    Eigen::MatrixXd const expectedLower =
        Eigen::MatrixXd(increment.covarianceLower().triangularView<Eigen::Lower>()) + added;
    for (auto const & propagated :
         {Emrys::propagate(methods::linearized(), prior, spinningDerivative(), dt),
          Emrys::propagate(methods::linearized(), prior, spinningDerivativeWritten(), dt)})
    {
        EXPECT_LT(Emrys::minus(Spinning{}, propagated.mean(), increment.mean()).norm(), 1e-14);
        Eigen::MatrixXd const lower = propagated.covarianceLower().triangularView<Eigen::Lower>();
        EXPECT_LT((lower - expectedLower).norm(), 1e-14);
    }
}

TEST(TimeDerivativeModels, WholeStateModelIntegratesAsOneWithReadsAndWrites)
{
    using Plane = Linear<2>;
    auto const whole = processModel(
        []<typename T>(auto const & x) {
            return Eigen::Matrix<T, 2, 1>{x(1), T(-stiffness) * x(0)};
        },
        returnsTimeDerivative(),
        continuousNoise(Eigen::Matrix2d{{0.0, 0.0}, {0.0, rateNoise}})
    );
    auto const prior = swingingPrior();
    auto const wholePrior = GaussianParams<Plane>{prior.mean(), *prior.covariance()};
    double const dt = 0.2;
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), wholePrior, whole, dt),
        Emrys::propagate(methods::linearized(), prior, oscillator(), dt),
        1e-15
    );
}
