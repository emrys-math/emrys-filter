// Process models whose function returns the time derivative of the blocks it writes, returnsTimeDerivative()
// (decisions.md [time-derivative-models]), in Models/TimeDerivatives.h and Models/NamedArguments.h: on a linear
// system the step is the fourth-order Taylor polynomial of the exact transition, step for step of the integrator,
// and the linearized propagation is F P F^T + Q with that F; on a harmonic oscillator the error falls as the fourth
// power of the integrator's step; a Jacobian the function writes is carried through the stages as automatic
// differentiation carries it, on a pendulum and over several steps of the integrator; a unit quaternion turned at a
// constant rate is moved as the increment model of the same turn moves it; a whole-state model integrates as one
// with reads() and writes(). The process noise is the covariance equation integrated through the same stages: on a
// linear system it is Van Loan's to the integrator's order; noise read by a tag, affine(), is the noise on the block
// it enters; a noise input that depends on the state, L(x), is its column of the Jacobian at each stage; and a part
// of a blockwise model, or a model on each repetition, integrates its noise from its own input.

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
using Emrys::DifferenceVector;
using Emrys::GaussianParams;
using Emrys::IntegrationStep;
using Emrys::Linear;
using Emrys::linearTimeDerivative;
using Emrys::on;
using Emrys::path;
using Emrys::processModel;
using Emrys::reads;
using Emrys::returnsTimeDerivative;
using Emrys::writes;

namespace methods = Emrys::methods;

namespace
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

GaussianParams<Swinging>
swingingPrior()
{
    return {Eigen::Vector2d{0.8, -0.5}, Eigen::Matrix2d{{0.04, 0.01}, {0.01, 0.09}}};
}

// One step of RK4 on x' = A x: the fourth-order Taylor polynomial of exp(A h).
Eigen::Matrix2d
rk4Transition(Eigen::Matrix2d const & a, double h)
{
    Eigen::Matrix2d const ah = a * h;
    Eigen::Matrix2d const ah2 = ah * ah;
    return Eigen::Matrix2d::Identity() + ah + ah2 / 2.0 + ah2 * ah / 6.0 + ah2 * ah2 / 24.0;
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

namespace
{

struct Forcing : Linear<1>
{};

// The oscillator with its noise read by the tag Forcing, entering the rate: x'' = -omega^2 x + w.
auto
oscillatorForced()
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Angle>(outSpace, d) = block<Rate>(inSpace, x);
            diffBlock<Rate>(outSpace, d) = T(-stiffness) * block<Angle>(inSpace, x) + block<Forcing>(inSpace, x);
            return d;
        },
        returnsTimeDerivative(),
        reads(path<Angle>, path<Rate>, path<Forcing>),
        writes(path<Angle>, path<Rate>),
        Emrys::affine(path<Forcing>),
        continuousNoise(on<Forcing>(rateNoise))
    );
}

// The same, writing the derivative's Jacobian over the angle, the rate and the forcing.
auto
oscillatorForcedWritten()
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            Emrys::value(y) = Eigen::Vector2d{
                block<Rate>(inSpace, x)(0),
                -stiffness * block<Angle>(inSpace, x)(0) + block<Forcing>(inSpace, x)(0)
            };
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y) = Eigen::Matrix<double, 2, 3>{{0.0, 1.0, 0.0}, {-stiffness, 0.0, 1.0}};
            }
        },
        returnsTimeDerivative(),
        Emrys::writesJacobians(),
        reads(path<Angle>, path<Rate>, path<Forcing>),
        writes(path<Angle>, path<Rate>),
        Emrys::affine(path<Forcing>),
        continuousNoise(on<Forcing>(rateNoise))
    );
}

// The forcing's gain on the pendulum, which depends on the angle.
template <typename T>
T
gain(T const & angle)
{
    return T(1.0) + T(0.5) * Eigen::numext::cos(angle);
}

// The pendulum forced through a gain that depends on its angle: x'' = -omega^2 sin x + g(x) w, so L(x) = (0, g(x)).
template <typename Step = Emrys::ReturnsTimeDerivative<>>
auto
pendulumForced(Step step = {})
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            T const angle = block<Angle>(inSpace, x)(0);
            diffBlock<Angle>(outSpace, d) = block<Rate>(inSpace, x);
            diffBlock<Rate>(outSpace, d)(0) =
                T(-stiffness) * Eigen::numext::sin(angle) + gain(angle) * block<Forcing>(inSpace, x)(0);
            return d;
        },
        step,
        reads(path<Angle>, path<Rate>, path<Forcing>),
        writes(path<Angle>, path<Rate>),
        Emrys::affine(path<Forcing>),
        continuousNoise(on<Forcing>(rateNoise))
    );
}

// The same, writing the derivative's Jacobian by block, the forcing's column L(x) among them.
template <typename Step = Emrys::ReturnsTimeDerivative<>>
auto
pendulumForcedWritten(Step step = {})
{
    return processModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            double const angle = block<Angle>(inSpace, x)(0);
            double const forcing = block<Forcing>(inSpace, x)(0);
            Emrys::value(y) =
                Eigen::Vector2d{block<Rate>(inSpace, x)(0), -stiffness * std::sin(angle) + gain(angle) * forcing};
            if (Emrys::wantsJacobian<Angle>(y))
            {
                Emrys::jacobian<Angle>(y) =
                    Eigen::Vector2d{0.0, -stiffness * std::cos(angle) - 0.5 * std::sin(angle) * forcing};
            }
            if (Emrys::wantsJacobian<Rate>(y))
            {
                Emrys::jacobian<Rate>(y) = Eigen::Vector2d{1.0, 0.0};
            }
            if (Emrys::wantsJacobian<Forcing>(y))
            {
                Emrys::jacobian<Forcing>(y) = Eigen::Vector2d{0.0, gain(angle)};
            }
        },
        step,
        Emrys::writesJacobians(),
        reads(path<Angle>, path<Rate>, path<Forcing>),
        writes(path<Angle>, path<Rate>),
        Emrys::affine(path<Forcing>),
        continuousNoise(on<Forcing>(rateNoise))
    );
}

// The swinging prior's mean, known exactly: its process noise alone is the propagated covariance.
GaussianParams<Swinging>
certainPrior()
{
    return {swingingPrior().mean(), Eigen::Matrix2d::Zero()};
}

}  // namespace

TEST(TimeDerivativeModels, NoiseOfALinearSystemIsVanLoansToTheIntegratorsOrder)
{
    // Van Loan (1978): exp of [[-A, Qc], [0, A^T]] dt holds F^-1 Q in its top right and F^T in its bottom right.
    double const dt = 0.4;
    Eigen::Matrix4d c = Eigen::Matrix4d::Zero();
    c.topLeftCorner<2, 2>() = -oscillatorMatrix;
    c(1, 3) = rateNoise;
    c.bottomRightCorner<2, 2>() = oscillatorMatrix.transpose();
    Eigen::Matrix4d const e = (c * dt).exp();
    Eigen::Matrix2d const exact = e.bottomRightCorner<2, 2>().transpose() * e.topRightCorner<2, 2>();
    auto const errorWithStep = [&](double h) {
        auto const propagated = Emrys::propagate(
            methods::linearized(),
            certainPrior(),
            oscillator(returnsTimeDerivative(IntegrationStep{h})),
            dt
        );
        return (*propagated.covariance() - exact).norm();
    };
    double const coarse = errorWithStep(0.1);
    double const fine = errorWithStep(0.05);
    EXPECT_LT(coarse, 2e-4 * exact.norm());
    EXPECT_GT(coarse / fine, 14.0);
    EXPECT_LT(coarse / fine, 18.0);
}

TEST(TimeDerivativeModels, NoiseByTagIsTheNoiseOnTheBlockItEnters)
{
    auto const prior = swingingPrior();
    double const dt = 0.2;
    auto const onBlock = Emrys::propagate(methods::linearized(), prior, oscillator(), dt);
    expectSamePropagation(Emrys::propagate(methods::linearized(), prior, oscillatorForced(), dt), onBlock, 1e-14);
    expectSamePropagation(
        Emrys::propagate(methods::linearized(), prior, oscillatorForcedWritten(), dt),
        onBlock,
        1e-14
    );
    expectSamePropagation(
        Emrys::propagate(methods::unscented(), prior, oscillatorForced(), dt),
        Emrys::propagate(methods::unscented(), prior, oscillator(), dt),
        1e-14
    );
}

TEST(TimeDerivativeModels, StateDependentNoiseInputIsItsColumnOfTheJacobian)
{
    // Over 0.25 in four steps of the integrator, with A(x) and L(x) at each stage.
    double const dt = 0.25;
    auto const fourSteps = returnsTimeDerivative(IntegrationStep{0.07});
    Eigen::Matrix2d const expected = rk4Noise(
        [](Eigen::Vector2d const & s) -> Eigen::Vector2d {
            return {s(1), -stiffness * std::sin(s(0))};
        },
        [](Eigen::Vector2d const & s) -> Eigen::Matrix2d {
            return Eigen::Matrix2d{{0.0, 1.0}, {-stiffness * std::cos(s(0)), 0.0}};
        },
        [](Eigen::Vector2d const & s) -> Eigen::Vector2d {
            return {0.0, gain(s(0))};
        },
        certainPrior().mean(),
        rateNoise,
        Eigen::Matrix2d::Zero(),
        dt,
        4
    );
    for (auto const & propagated :
         {Emrys::propagate(methods::linearized(), certainPrior(), pendulumForced(fourSteps), dt),
          Emrys::propagate(methods::linearized(), certainPrior(), pendulumForcedWritten(fourSteps), dt)})
    {
        EXPECT_LT((*propagated.covariance() - expected).norm(), 1e-15);
    }
    // The noise at its mean, zero, moves the mean as the pendulum without it does.
    auto const prior = swingingPrior();
    EXPECT_LT(
        (Emrys::propagate(methods::linearized(), prior, pendulumForced(fourSteps), dt).mean()
         - Emrys::propagate(methods::linearized(), prior, pendulum(fourSteps), dt).mean())
            .norm(),
        1e-15
    );
}

namespace
{

struct Left : Swinging
{};

struct Right : Swinging
{};

using Pair = Composite<Left, Right>;

struct Pendulum : Swinging
{};

struct Pendulums : Emrys::Repeated<Pendulum, 3>
{
    using Repeated::Repeated;
};

// Two Gaussians over Swinging, side by side, independent.
Eigen::Matrix4d
sideBySide(Eigen::Matrix2d const & first, Eigen::Matrix2d const & second)
{
    Eigen::Matrix4d result = Eigen::Matrix4d::Zero();
    result.topLeftCorner<2, 2>() = first;
    result.bottomRightCorner<2, 2>() = second;
    return result;
}

GaussianParams<Swinging>
otherPrior()
{
    return {Eigen::Vector2d{-0.3, 0.9}, Eigen::Matrix2d{{0.02, -0.005}, {-0.005, 0.05}}};
}

}  // namespace

TEST(TimeDerivativeModels, PlacedModelsIntegrateTheNoiseOfEachPartFromItsOwnInput)
{
    double const dt = 0.25;
    auto const fourSteps = returnsTimeDerivative(IntegrationStep{0.07});
    auto const first = Emrys::propagate(methods::linearized(), swingingPrior(), pendulumForced(fourSteps), dt);
    auto const second = Emrys::propagate(methods::linearized(), otherPrior(), pendulumForced(fourSteps), dt);
    Eigen::Vector4d mean;
    mean << swingingPrior().mean(), otherPrior().mean();
    Eigen::Matrix4d const covariance = sideBySide(*swingingPrior().covariance(), *otherPrior().covariance());
    Eigen::Vector4d expectedMean;
    expectedMean << first.mean(), second.mean();
    Eigen::Matrix4d const expected = sideBySide(*first.covariance(), *second.covariance());

    // A part of a blockwise model, placed on its block, and a model on each repetition of a repeated block.
    auto const blockwise = Emrys::blockwise(
        on<Left>(Emrys::discretized(pendulumForced(fourSteps))),
        on<Right>(Emrys::discretized(pendulumForced(fourSteps)))
    );
    auto const pair = Emrys::propagate(methods::linearized(), GaussianParams<Pair>{mean, covariance}, blockwise, dt);
    EXPECT_LT((pair.mean() - expectedMean).norm(), 1e-15);
    EXPECT_LT((*pair.covariance() - expected).norm(), 1e-14);

    auto const each = Emrys::onEach(path<Pendulums>[std::array{0, 1}], Emrys::discretized(pendulumForced(fourSteps)));
    auto const repeated = Emrys::propagate(
        methods::linearized(),
        GaussianParams<Pendulums>{Pendulums{Pendulum{}, 2}, mean, covariance},
        each,
        dt
    );
    EXPECT_LT((repeated.mean() - expectedMean).norm(), 1e-15);
    EXPECT_LT((*repeated.covariance() - expected).norm(), 1e-14);
}

namespace
{

// The oscillator's exact propagation over dt from the swinging prior: e^{A dt} m, e^{A dt} P e^{A^T dt} + Q with
// Van Loan's Q, and the cross-covariance P e^{A^T dt}.
struct ExactOscillator
{
    Eigen::Vector2d mean;
    Eigen::Matrix2d covariance;
    Eigen::Matrix2d cross;
};

ExactOscillator
exactOscillator(double dt)
{
    Eigen::Matrix4d c = Eigen::Matrix4d::Zero();
    c.topLeftCorner<2, 2>() = -oscillatorMatrix;
    c(1, 3) = rateNoise;
    c.bottomRightCorner<2, 2>() = oscillatorMatrix.transpose();
    Eigen::Matrix4d const e = (c * dt).exp();
    Eigen::Matrix2d const transition = e.bottomRightCorner<2, 2>().transpose();
    Eigen::Matrix2d const noise = transition * e.topRightCorner<2, 2>();
    auto const prior = swingingPrior();
    Eigen::Matrix2d const p = *prior.covariance();
    return {transition * prior.mean(), transition * p * transition.transpose() + noise, p * transition.transpose()};
}

// The continuous-discrete cubature Kalman filter written out: RK4 over the moment equations of the forced
// pendulum, its expectations by the cubature points m +- sqrt(2) chol(P) e_i, with weights 1/4.
struct Moments2
{
    Eigen::Vector2d mean;
    Eigen::Matrix2d covariance;
};

Moments2
handCubature(Eigen::Vector2d mean, Eigen::Matrix2d covariance, double dt, int count)
{
    auto const f = [](Eigen::Vector2d const & s) -> Eigen::Vector2d {
        return {s(1), -stiffness * std::sin(s(0))};
    };
    auto const slope = [&](Eigen::Vector2d const & m, Eigen::Matrix2d const & p) {
        Eigen::Matrix2d const root = p.llt().matrixL();
        Eigen::Vector2d expected = Eigen::Vector2d::Zero();
        Eigen::Matrix<double, 2, 4> points;
        Eigen::Matrix<double, 2, 4> values;
        double diffusion = 0.0;
        for (int i = 0; i < 4; ++i)
        {
            double const sign = i < 2 ? 1.0 : -1.0;
            points.col(i) = m + sign * std::sqrt(2.0) * root.col(i % 2);
            values.col(i) = f(points.col(i));
            expected += values.col(i) / 4.0;
            diffusion += gain(points(0, i)) * gain(points(0, i)) / 4.0;
        }
        Eigen::Matrix2d cross = Eigen::Matrix2d::Zero();
        for (int i = 0; i < 4; ++i)
        {
            cross += (points.col(i) - m) * (values.col(i) - expected).transpose() / 4.0;
        }
        Eigen::Matrix2d dp = cross + cross.transpose();
        dp(1, 1) += rateNoise * diffusion;
        return std::pair{expected, dp};
    };
    double const h = dt / double(count);
    for (int n = 0; n < count; ++n)
    {
        auto const [k1, p1] = slope(mean, covariance);
        auto const [k2, p2] = slope(mean + h / 2.0 * k1, covariance + h / 2.0 * p1);
        auto const [k3, p3] = slope(mean + h / 2.0 * k2, covariance + h / 2.0 * p2);
        auto const [k4, p4] = slope(mean + h * k3, covariance + h * p3);
        mean += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        covariance += h / 6.0 * (p1 + 2.0 * p2 + 2.0 * p3 + p4);
    }
    return {mean, covariance};
}

}  // namespace

TEST(TimeDerivativeModels, MomentsOfALinearSystemAreExactToTheIntegratorsOrder)
{
    // On a linear system a sigma-point rule's expectations are exact, so the moment equations are the linear ODEs
    // of the mean and covariance, and the continuous-discrete filter converges to the exact propagation as the
    // fourth power of the step, as the linearized one does.
    double const dt = 0.4;
    auto const exact = exactOscillator(dt);
    auto const errorWithStep = [&](auto const & method, double h) {
        auto const propagated =
            Emrys::propagate(method, swingingPrior(), oscillator(returnsTimeDerivative(IntegrationStep{h})), dt);
        return (propagated.mean() - exact.mean).norm() + (*propagated.covariance() - exact.covariance).norm();
    };
    for (double const ratio :
         {errorWithStep(methods::unscented(), 0.1) / errorWithStep(methods::unscented(), 0.05),
          errorWithStep(methods::cubature(), 0.1) / errorWithStep(methods::cubature(), 0.05),
          errorWithStep(methods::linearized(), 0.1) / errorWithStep(methods::linearized(), 0.05)})
    {
        EXPECT_GT(ratio, 14.0);
        EXPECT_LT(ratio, 18.0);
    }
    EXPECT_LT(errorWithStep(methods::unscented(), 0.1), 2e-4);
}

TEST(TimeDerivativeModels, CubatureMomentsAreTheContinuousDiscreteCubatureFilters)
{
    // The forced pendulum, nonlinear in its angle and in its noise's gain, over 0.25 in four steps of the
    // integrator.
    double const dt = 0.25;
    auto const prior = swingingPrior();
    auto const expected = handCubature(prior.mean(), *prior.covariance(), dt, 4);
    auto const fourSteps = returnsTimeDerivative(IntegrationStep{0.07});
    for (auto const & propagated :
         {Emrys::propagate(methods::cubature(), prior, pendulumForced(fourSteps), dt),
          Emrys::propagate(methods::cubature(), prior, pendulumForcedWritten(fourSteps), dt)})
    {
        EXPECT_LT((propagated.mean() - expected.mean).norm(), 1e-14);
        EXPECT_LT((*propagated.covariance() - expected.covariance).norm(), 1e-14);
    }
    // The moment equations differ from the sigma points propagated through the discretized step, which the
    // pendulum's curvature separates.
    auto const discretized =
        Emrys::propagate(methods::cubature(), prior, Emrys::discretized(pendulumForced(fourSteps)), dt);
    EXPECT_GT((*discretized.covariance() - expected.covariance).norm(), 1e-6);
}

TEST(TimeDerivativeModels, JointMomentsCarryTheCrossCovariance)
{
    double const dt = 0.4;
    auto const exact = exactOscillator(dt);
    auto const errorWithStep = [&](double h) {
        auto const joint = Emrys::propagateJoint(
            methods::unscented(),
            swingingPrior(),
            oscillator(returnsTimeDerivative(IntegrationStep{h})),
            dt
        );
        EXPECT_TRUE(joint.filtered.mean() == swingingPrior().mean());
        EXPECT_LT((joint.propagated.mean() - exact.mean).norm(), 1e-3);
        return (joint.cross - exact.cross).norm();
    };
    double const coarse = errorWithStep(0.1);
    double const fine = errorWithStep(0.05);
    EXPECT_LT(coarse, 1e-4);
    EXPECT_GT(coarse / fine, 14.0);
    EXPECT_LT(coarse / fine, 18.0);
}

TEST(TimeDerivativeModels, LinearTimeDerivativeStepsExactlyByVanLoan)
{
    // The oscillator as linearTimeDerivative(A), its noise on the rate, and as linearTimeDerivative(A, L) with the
    // noise entering through L: every method propagates either exactly over any step.
    double const dt = 0.4;
    auto const exact = exactOscillator(dt);
    auto const onRate = processModel(linearTimeDerivative(oscillatorMatrix), continuousNoise(on<Rate>(rateNoise)));
    auto const throughInput = processModel(
        linearTimeDerivative(oscillatorMatrix, Eigen::Vector2d{0.0, 1.0}),
        continuousNoise(Eigen::Matrix<double, 1, 1>{rateNoise})
    );
    auto const check = [&](auto const & method, auto const & model) {
        auto const propagated = Emrys::propagate(method, swingingPrior(), model, dt);
        EXPECT_LT((propagated.mean() - exact.mean).norm(), 1e-12);
        EXPECT_LT((*propagated.covariance() - exact.covariance).norm(), 1e-12);
        auto const joint = Emrys::propagateJoint(method, swingingPrior(), model, dt);
        EXPECT_LT((joint.cross - exact.cross).norm(), 1e-12);
    };
    check(methods::linearized(), onRate);
    check(methods::unscented(), onRate);
    check(methods::linearized(), throughInput);
    check(methods::cubature(), throughInput);
}

TEST(TimeDerivativeModels, DrawsHaveTheMomentsOfTheContinuousTimeModel)
{
    // From a known state, the oscillator's draws after 0.4 have the exact mean and Van Loan's covariance: the
    // model's own by Euler-Maruyama in steps of 0.01, whose bias is of the order of the step, and the discretized
    // model's by its RK4 step and the Q integrated from the state.
    double const dt = 0.4;
    Eigen::Vector2d const x = swingingPrior().mean();
    auto const exact = exactOscillator(dt);
    Eigen::Matrix2d const transition = exact.cross.transpose() * swingingPrior().covariance()->inverse().transpose();
    Eigen::Vector2d const exactMean = transition * x;
    Eigen::Matrix2d const exactNoise =
        exact.covariance - transition * *swingingPrior().covariance() * transition.transpose();
    auto const check = [&](auto const & model, double meanTolerance) {
        std::mt19937 rng{20261218};
        int const count = 20000;
        Eigen::Matrix<double, 2, Eigen::Dynamic> draws(2, count);
        for (int i = 0; i < count; ++i)
        {
            draws.col(i) = Emrys::simulate(Swinging{}, x, model, dt, rng);
        }
        Eigen::Vector2d const mean = draws.rowwise().mean();
        Eigen::Matrix<double, 2, Eigen::Dynamic> const centered = draws.colwise() - mean;
        Eigen::Matrix2d const covariance = centered * centered.transpose() / double(count - 1);
        EXPECT_LT((mean - exactMean).norm(), meanTolerance);
        EXPECT_LT((covariance - exactNoise).norm(), 0.05 * exactNoise.norm());
    };
    check(oscillator(returnsTimeDerivative(IntegrationStep{0.01})), 0.02);
    check(Emrys::discretized(oscillator(returnsTimeDerivative(IntegrationStep{0.1}))), 0.01);
}

TEST(TimeDerivativeModels, ParticlesAreDrawnFromEachParticlesState)
{
    // Particles that start at one known state are, after 0.4, draws with the exact mean and Van Loan's covariance,
    // and a parallel propagation takes the sequential one's draws.
    double const dt = 0.4;
    Eigen::Vector2d const x = swingingPrior().mean();
    auto const exact = exactOscillator(dt);
    Eigen::Matrix2d const transition = exact.cross.transpose() * swingingPrior().covariance()->inverse();
    Eigen::Matrix2d const exactNoise =
        exact.covariance - transition * *swingingPrior().covariance() * transition.transpose();
    Eigen::Index const count = 20000;
    auto const check = [&](auto const & model, double meanTolerance) {
        Eigen::Matrix<double, 2, Eigen::Dynamic> const start = x.replicate(1, count);
        auto filter = Emrys::ParticleFilter{model, Emrys::ParticleSet<Swinging>{Swinging{}, start}};
        std::mt19937 rng{20261218};
        filter.propagate(dt, rng);
#if EMRYS_FILTER_TEST_STANDARD_POLICIES
        auto parallel = Emrys::ParticleFilter{model, Emrys::ParticleSet<Swinging>{Swinging{}, start}};
        std::mt19937 parallelRng{20261218};
        parallel.propagate(std::execution::par, dt, parallelRng);
        for (Eigen::Index i = 0; i < count; ++i)
        {
            ASSERT_TRUE(parallel.state().state(i) == filter.state().state(i));
        }
#endif
        Eigen::Matrix<double, 2, Eigen::Dynamic> draws(2, count);
        for (Eigen::Index i = 0; i < count; ++i)
        {
            draws.col(i) = filter.state().state(i);
        }
        Eigen::Vector2d const mean = draws.rowwise().mean();
        Eigen::Matrix<double, 2, Eigen::Dynamic> const centered = draws.colwise() - mean;
        Eigen::Matrix2d const covariance = centered * centered.transpose() / double(count - 1);
        EXPECT_LT((mean - transition * x).norm(), meanTolerance);
        EXPECT_LT((covariance - exactNoise).norm(), 0.05 * exactNoise.norm());
    };
    check(oscillator(returnsTimeDerivative(IntegrationStep{0.01})), 0.02);
    check(Emrys::discretized(oscillator(returnsTimeDerivative(IntegrationStep{0.1}))), 0.01);
}
