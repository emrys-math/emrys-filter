// The process noise of the time-derivative models ([time-derivative-models]; Models/TimeDerivatives.h), the
// covariance equation integrated through the stages of the step: on a linear system it is Van Loan's to the
// integrator's order; noise read by a tag, affine(), is the noise on the block it enters; a noise input that depends
// on the state, L(x), is its column of the Jacobian at each stage; and a part of a blockwise model, or a model on each
// repetition, integrates its noise from its own input. The moments of a linear system are exact to the integrator's
// order, the cubature moments are the continuous-discrete cubature filter's, the joint moments carry the
// cross-covariance, linearTimeDerivative() steps exactly by Van Loan, and draws and particles have the moments of the
// continuous-time model.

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
using namespace EmrysTest::TimeDerivatives;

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
