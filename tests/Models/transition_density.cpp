// TransitionDensity and transitionDensity() of Models/TransitionDensity.h: the density of a process
// model's next state given its present one [transition-density]. On a linear model it is the
// Gaussian density of the residual, computed here in plain Eigen, and on a built-in model that of
// its own noise; noise given by its variances gives the dense matrix's density. A singular noise,
// beside a Constant block, through one direction, or none at all, is refused, and so is a noise
// with NaN in it. The states that simulate() draws have whitened residuals of unit variance. On a
// periodic coordinate and on a unit quaternion the residual is the tangent one. A sure input reaches
// the model. A FixedStepModel, fixedStep()'s result, a std::chrono step, and float give the same
// density.

#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Models/TransitionDensity.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <type_traits>

using Emrys::additiveNoise;
using Emrys::affine;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::Constant;
using Emrys::ConstantVelocity;
using Emrys::fixedStep;
using Emrys::FixedStepModel;
using Emrys::Linear;
using Emrys::NumericError;
using Emrys::processModel;
using Emrys::RadiansPi;
using Emrys::RandomWalk;
using Emrys::simulate;
using Emrys::transitionDensity;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Bias : Linear<1>
{};

using State = Composite<Position, Velocity>;
using Biased = Composite<Position, Velocity, Bias>;

struct Heading : RadiansPi<1>
{};

using HeadingState = Composite<Heading>;

struct Attitude : Emrys::UnitQuaternion<>
{};

using AttitudeState = Composite<Attitude>;

// A push on the position, an input of the call.
struct Push : Linear<2>
{};

// Moves the position by dt times a sure input, with white noise of intensity q on the position.
auto
pushed(double q)
{
    return processModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x, double dt) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Position>(inSpace, x) + dt * Emrys::block<Push>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Push>),
        Emrys::writes(Emrys::path<Position>),
        Emrys::continuousNoise(Emrys::on<Position>(q))
    );
}

// The log-density of N(mean, cov) at x, by a Cholesky factorization in plain Eigen.
template <int N>
double
gaussianLogDensity(
    Eigen::Matrix<double, N, 1> const & x,
    Eigen::Matrix<double, N, 1> const & mean,
    Eigen::Matrix<double, N, N> const & cov
)
{
    auto const llt = Eigen::LLT<Eigen::Matrix<double, N, N>>{cov};
    Eigen::Matrix<double, N, 1> const whitened = llt.matrixL().solve(x - mean);
    double logDeterminant = 0;
    for (int j = 0; j < N; ++j)
    {
        logDeterminant += 2 * std::log(llt.matrixLLT()(j, j));
    }
    return -0.5 * whitened.squaredNorm() - 0.5 * logDeterminant - 0.5 * N * std::log(2 * std::numbers::pi);
}

// The noise of ConstantVelocity's step over dt, which a FixedStepModel holds.
Eigen::Matrix4d
heldNoise(ConstantVelocity<Position, Velocity> const & model, double dt)
{
    return FixedStepModel{model, State{}, dt, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
}

Eigen::Vector4d const origin{1, 2, 0.5, -0.25};

Eigen::Matrix4d const positiveNoise{
    {0.4, 0.1, 0.05, 0.0},
    {0.1, 0.3, 0.0, 0.02},
    {0.05, 0.0, 0.2, 0.01},
    {0.0, 0.02, 0.01, 0.1}
};

}  // namespace

// On a linear model of the whole state with a positive definite Q, the density is the Gaussian
// density of the next state about F x under Q, here by Cholesky in plain Eigen.
TEST(TransitionDensity, EqualsTheGaussianDensityOnALinearModel)
{
    Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
    f.topRightCorner<2, 2>() = 0.5 * Eigen::Matrix2d::Identity();
    auto const model = fixedStep(processModel(affine(f), additiveNoise(positiveNoise)), 0.5);
    auto const transition = transitionDensity(Linear<4>{}, model).value();
    auto const to = Eigen::Vector4d{1.4, 1.7, 0.3, 0.1};
    Eigen::Vector4d const mean = f * origin;
    EXPECT_NEAR(transition.logDensity(origin, to), gaussianLogDensity<4>(to, mean, positiveNoise), 1e-12);
    EXPECT_NEAR(transition.logDensity(origin, mean), gaussianLogDensity<4>(mean, mean, positiveNoise), 1e-12);
}

// On a built-in model the density is the Gaussian density about propagate()'s state under the noise
// that a FixedStepModel holds for the step, and mean() is that state.
TEST(TransitionDensity, EqualsTheDensityOfTheModelsOwnNoise)
{
    auto const model = ConstantVelocity<Position, Velocity>{0.1};
    auto const transition = transitionDensity(State{}, model, 0.5).value();
    Eigen::Vector4d const mean = Emrys::propagate(State{}, origin, model, 0.5);
    auto const to = Eigen::Vector4d{1.3, 1.8, 0.45, -0.2};
    EXPECT_EQ(transition.mean(origin), mean);
    EXPECT_NEAR(transition.logDensity(origin, to), gaussianLogDensity<4>(to, mean, heldNoise(model, 0.5)), 1e-11);
    EXPECT_EQ(transition.logDensityAbout(transition.mean(origin), to), transition.logDensity(origin, to));
    // A copy resolves the model against its own space and evaluates alike.
    auto const copy = transition;
    EXPECT_EQ(copy.logDensity(origin, to), transition.logDensity(origin, to));
}

// Noise given by its variances is factorized as a diagonal, and its density is that of the dense
// matrix with those variances on its diagonal.
TEST(TransitionDensity, NoiseByItsVariancesGivesTheDenseDensity)
{
    auto const variances = Eigen::Vector4d{0.4, 0.3, 0.2, 0.1};
    Eigen::Matrix4d const f = Eigen::Matrix4d::Identity();
    auto const byVariances = FixedStepModel{
        processModel(affine(f), additiveNoise(variances.asDiagonal())),
        Linear<4>{},
        0.5,
        Emrys::stepCaches<Emrys::StepCaches::Noise>
    };
    auto const transition = transitionDensity(Linear<4>{}, byVariances).value();
    auto const to = Eigen::Vector4d{1.4, 1.7, 0.3, 0.1};
    Eigen::Matrix4d const dense = variances.asDiagonal();
    EXPECT_NEAR(transition.logDensity(origin, to), gaussianLogDensity<4>(to, origin, dense), 1e-12);
}

// A singular Q has no density over the whole state, and is refused [transition-density]: beside a
// Constant block, where one acceleration drives a position and a velocity, and with no noise at
// all. A Q with NaN in it is not finite.
TEST(TransitionDensity, RefusesASingularNoise)
{
    auto const constrained = blockwise(ConstantVelocity<Position, Velocity>{0.1}, Constant<Bias>{});
    EXPECT_EQ(transitionDensity(Biased{}, constrained, 0.5).error(), NumericError::NotPositiveDefinite);

    double const dt = 0.5;
    auto const f = Eigen::Matrix2d{{1.0, dt}, {0.0, 1.0}};
    auto const g = Eigen::Vector2d{dt * dt / 2, dt};
    Eigen::Matrix2d const rankOne = 0.3 * g * g.transpose();
    auto const throughOne = fixedStep(processModel(affine(f), additiveNoise(rankOne)), dt);
    EXPECT_EQ(transitionDensity(Linear<2>{}, throughOne).error(), NumericError::NotPositiveDefinite);

    auto const push = Emrys::sure<Push>(Eigen::Vector2d{3, -1});
    auto const noiseless = blockwise(pushed(0.0), Constant<Velocity>{});
    EXPECT_EQ(transitionDensity(State{}, noiseless, 2.0, push).error(), NumericError::NotPositiveDefinite);

    Eigen::Matrix2d withNaN = Eigen::Matrix2d::Identity();
    withNaN(1, 0) = std::numeric_limits<double>::quiet_NaN();
    auto const notFinite = fixedStep(processModel(affine(f), additiveNoise(withNaN)), dt);
    EXPECT_EQ(transitionDensity(Linear<2>{}, notFinite).error(), NumericError::NonFinite);
}

// Twice the drop of the log-density below its peak, for a state that simulate() draws, is the
// squared length of its whitened residual, whose mean is 4, the dimension. The tolerance is about
// five standard errors of a chi-squared mean over 4000 draws, 5 sqrt(8 / 4000) = 0.22.
TEST(TransitionDensity, SimulatedStatesHaveUnitWhitenedResiduals)
{
    auto const model = ConstantVelocity<Position, Velocity>{0.1};
    auto const transition = transitionDensity(State{}, model, 0.5).value();
    Eigen::Vector4d const mean = transition.mean(origin);
    double const peak = transition.logDensityAbout(mean, mean);
    auto rng = std::mt19937_64{1};
    int const count = 4000;
    double sum = 0;
    for (int i = 0; i < count; ++i)
    {
        Eigen::Vector4d const to = simulate(State{}, origin, model, 0.5, rng);
        sum += 2 * (peak - transition.logDensityAbout(mean, to));
    }
    EXPECT_NEAR(sum / count, 4.0, 0.22);
}

// A sure input of the call reaches the model: the mean moves by dt times the push.
TEST(TransitionDensity, ASureInputReachesTheModel)
{
    auto const model = blockwise(pushed(0.1), RandomWalk<Velocity>{0.2});
    auto const push = Eigen::Vector2d{3, -1};
    auto const transition = transitionDensity(State{}, model, 2.0, Emrys::sure<Push>(push));
    ASSERT_TRUE(transition.has_value());
    auto const expected = Eigen::Vector4d{1 + 2 * 3, 2 - 2 * 1, 0.5, -0.25};
    EXPECT_EQ(transition->mean(origin), expected);
}

// On a periodic coordinate the residual takes the short way round: from 3.1 to -3.1 the density is
// that of a step of 2 pi - 6.2 from zero.
TEST(TransitionDensity, APeriodicStateTakesTheShortWayRound)
{
    auto const model = RandomWalk<Heading>{0.5};
    auto const transition = transitionDensity(HeadingState{}, model, 1.0).value();
    auto const nearSeam = Eigen::Matrix<double, 1, 1>{3.1};
    auto const across = Eigen::Matrix<double, 1, 1>{-3.1};
    auto const zero = Eigen::Matrix<double, 1, 1>{0.0};
    auto const step = Eigen::Matrix<double, 1, 1>{2 * std::numbers::pi - 6.2};
    EXPECT_NEAR(transition.logDensity(nearSeam, across), transition.logDensity(zero, step), 1e-12);
    double const variance =
        FixedStepModel{model, HeadingState{}, 1.0, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise()(0, 0);
    EXPECT_NEAR(
        transition.logDensity(zero, step),
        -0.5 * step(0) * step(0) / variance - 0.5 * std::log(2 * std::numbers::pi * variance),
        1e-12
    );
}

// On a unit quaternion the density is the Gaussian of the three tangent coordinates: of the
// difference d where the next attitude is the present one plus d.
TEST(TransitionDensity, AUnitQuaternionTakesTheTangentDensity)
{
    auto const model = RandomWalk<Attitude>{0.04};
    auto const transition = transitionDensity(AttitudeState{}, model, 0.5).value();
    Eigen::Vector4d const from = Eigen::Vector4d{0.5, -0.5, 0.5, 0.5};
    auto const d = Eigen::Vector3d{0.05, -0.1, 0.02};
    Eigen::Vector4d const to = Emrys::plus(AttitudeState{}, from, d);
    Eigen::Matrix3d const q =
        FixedStepModel{model, AttitudeState{}, 0.5, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise();
    EXPECT_NEAR(transition.logDensity(from, to), gaussianLogDensity<3>(d, Eigen::Vector3d::Zero().eval(), q), 1e-10);
}

// A FixedStepModel's density, with its noise held or not, and that of fixedStep()'s result are those
// of the model they step over its step, and a std::chrono step is the same step in seconds.
TEST(TransitionDensity, AFixedStepAndAChronoStepGiveTheSameDensity)
{
    auto const model = ConstantVelocity<Position, Velocity>{0.1};
    auto const bySeconds = transitionDensity(State{}, model, 0.1).value();
    auto const byChrono = transitionDensity(State{}, model, std::chrono::milliseconds{100}).value();
    auto const byStep = transitionDensity(State{}, FixedStepModel{model, State{}, 0.1}).value();
    auto const byHeld =
        transitionDensity(State{}, FixedStepModel{model, State{}, 0.1, Emrys::stepCaches<Emrys::StepCaches::Noise>});
    auto const byUnbound = transitionDensity(State{}, fixedStep(model, 0.1)).value();
    auto const to = Eigen::Vector4d{1.05, 1.98, 0.52, -0.2};
    double const expected = bySeconds.logDensity(origin, to);
    EXPECT_EQ(byChrono.logDensity(origin, to), expected);
    EXPECT_EQ(byStep.logDensity(origin, to), expected);
    EXPECT_NEAR(byHeld.value().logDensity(origin, to), expected, 1e-12);
    EXPECT_NEAR(byUnbound.logDensity(origin, to), expected, 1e-12);
}

// In float the density is the double one to float's precision.
TEST(TransitionDensity, ComputesInFloat)
{
    auto const model = ConstantVelocity<Position, Velocity>{0.1};
    auto const inDouble = transitionDensity(State{}, model, 0.5).value();
    auto const inFloat = transitionDensity<float>(State{}, model, 0.5f).value();
    static_assert(std::is_same_v<decltype(inFloat.logDensity(Eigen::Vector4f{}, Eigen::Vector4f{})), float>);
    auto const to = Eigen::Vector4d{1.3, 1.8, 0.45, -0.2};
    EXPECT_NEAR(inFloat.logDensity(origin.cast<float>(), to.cast<float>()), inDouble.logDensity(origin, to), 1e-3);
}
