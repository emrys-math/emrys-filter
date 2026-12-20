// The code that docs/process-models.md shows: tools/page_snippets.py copies
// each region into the page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>

namespace {

namespace builtIn {

// snippet: built-in-tags
struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Acceleration : Emrys::Linear<2> {};
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity, Acceleration, Bias>;

// end snippet: built-in-tags

TEST(PagesProcessModels, BuiltInModelsComposeBlockwise) {
    double const dt = 0.5;
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5, 0.0, 0.2, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};

    // snippet: built-in
    auto const model = Emrys::blockwise(
        Emrys::ConstantAcceleration<Position, Velocity, Acceleration>{0.1},
        Emrys::OuProcess<Bias>{
            Emrys::TimeConstant{60.0},
            Emrys::StationaryVariance{0.25}});
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, dt);
    // end snippet: built-in

    // The position moves by the velocity and half the acceleration's step.
    EXPECT_NEAR(propagated.mean()(0), 0.5, 1e-12);
    EXPECT_NEAR(propagated.mean()(1), 0.25 + 0.5 * 0.2 * 0.25, 1e-12);
    EXPECT_LT(propagated.mean()(6), 0.1);
}

}  // namespace builtIn

namespace cascade {

// snippet: ou-cascade-tags
struct Bias : Emrys::Linear<1> {};
struct Drift : Emrys::Linear<1> {};
struct Offset : Emrys::Linear<1> {};
using State = Emrys::Composite<Bias, Drift, Offset>;

// end snippet: ou-cascade-tags

TEST(PagesProcessModels, ACascadeOfBlocksRevertsEachToTheNext) {
    double const dt = 5.0;
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{1.0, 0.0, 0.0},
        Emrys::DifferenceMatrix<State>::Identity()};

    // snippet: ou-cascade
    auto const bias = Emrys::ouCascade(
        Emrys::OuProcess<Bias>{
            Emrys::TimeConstant{60.0},
            Emrys::StationaryVariance{0.25}},
        Emrys::OuProcess<Drift>{
            Emrys::TimeConstant{600.0},
            Emrys::StationaryVariance{0.04}},
        Emrys::RandomWalk<Offset>{1e-6});
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, bias, dt);
    // end snippet: ou-cascade

    // The bias moves toward the drift, at zero, by e^{-dt / 60}.
    EXPECT_NEAR(propagated.mean()(0), std::exp(-dt / 60.0), 1e-12);
    EXPECT_EQ(propagated.mean()(2), 0.0);
}

}  // namespace cascade

namespace oscillator {

// snippet: damped-oscillator-tags
struct Bias : Emrys::Linear<1> {};
struct BiasRate : Emrys::Linear<1> {};
using State = Emrys::Composite<Bias, BiasRate>;

// end snippet: damped-oscillator-tags

TEST(PagesProcessModels, ADampedOscillatorSwingsPastZero) {
    double const dt = 0.1;
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{1.0, 0.0},
        Emrys::DifferenceMatrix<State>::Identity()};

    // snippet: damped-oscillator
    // A bias with a period near 10 s, lightly damped, of standard
    // deviation 0.5.
    auto const bias = Emrys::DampedOscillator<Bias, BiasRate>{
        Emrys::NaturalFrequency{0.63},
        Emrys::DampingRatio{0.1},
        Emrys::StationaryVariance{0.25}};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, bias, dt);
    // end snippet: damped-oscillator

    // Released from rest above zero, the bias falls toward it.
    EXPECT_LT(propagated.mean()(0), 1.0);
    EXPECT_LT(propagated.mean()(1), 0.0);
    // Half a period later it is below zero.
    auto const halfPeriod =
        Emrys::propagate(Emrys::methods::linearized(), state, bias, 5.0);
    EXPECT_LT(halfPeriod.mean()(0), 0.0);
}

}  // namespace oscillator

namespace written {

struct Position : Emrys::Linear<2> {};
struct Heading : Emrys::RadiansPi<1> {};
struct Speed : Emrys::Linear<1> {};
struct TurnRate : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Heading, Speed, TurnRate>;

TEST(PagesProcessModels, AModelOfTheUsersOwnReadsAndWritesBlocks) {
    // snippet: unicycle
    auto const unicycle = Emrys::processModel(
        // inSpace and outSpace are the spaces that reads() and writes() define;
        // x is a vector in inSpace, read by block; the result is a vector in
        // outSpace, built from zeros<T>(outSpace) and filled by block. T is
        // the scalar of x, which the call supplies, so that Linearized can
        // differentiate the function.
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            T const heading = block<Heading>(inSpace, x)(0);
            T const distance = dt * block<Speed>(inSpace, x)(0);
            auto const displacement = Emrys::DifferenceVector<Position, T>{
                distance * Eigen::numext::cos(heading),
                distance * Eigen::numext::sin(heading)};
            Emrys::DifferenceVector<Heading, T> const turn =
                dt * block<TurnRate>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = Emrys::plus<Position>(
                block<Position>(inSpace, x),
                displacement);
            block<Heading>(outSpace, y) =
                Emrys::plus<Heading>(block<Heading>(inSpace, x), turn);
            return y;
        },
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
        // or additiveNoise(), or neither
        Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
    // end snippet: unicycle

    auto const model = Emrys::blockwise(
        unicycle,
        Emrys::RandomWalk<Speed>{0.1},
        Emrys::RandomWalk<TurnRate>{0.01});
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 0.0, 2.0, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, 0.5);
    EXPECT_NEAR(propagated.mean()(0), 1.0, 1e-12);
    EXPECT_NEAR(propagated.mean()(2), 0.05, 1e-12);
}

TEST(PagesProcessModels, AModelMayReturnTheTimeDerivativeOfTheBlocksItWrites) {
    // snippet: unicycle-derivative
    auto const unicycle = Emrys::processModel(
        // The function returns the time derivative of the blocks writes()
        // names, a vector in outSpace's differences, and takes no dt; the
        // library integrates it over the step by RK4, here in steps no
        // longer than 0.1, each stage's blocks moved by plus().
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x) {
            using Emrys::block;
            using Emrys::diffBlock;
            T const heading = block<Heading>(inSpace, x)(0);
            T const speed = block<Speed>(inSpace, x)(0);
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Position>(outSpace, d) =
                Emrys::DifferenceVector<Position, T>{
                    speed * Eigen::numext::cos(heading),
                    speed * Eigen::numext::sin(heading)};
            diffBlock<Heading>(outSpace, d) = block<TurnRate>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(Emrys::IntegrationStep{0.1}),
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
        Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
    // end snippet: unicycle-derivative

    // The speed and the turn rate are other models' blocks, and blockwise()
    // takes the derivative model as the integrator's step.
    auto const model = Emrys::blockwise(
        Emrys::discretized(unicycle),
        Emrys::RandomWalk<Speed>{0.1},
        Emrys::RandomWalk<TurnRate>{0.01});
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 0.0, 2.0, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, 0.5);
    // The arc of radius 20 turned through 0.05 rad.
    EXPECT_NEAR(propagated.mean()(0), 20.0 * std::sin(0.05), 1e-9);
    EXPECT_NEAR(propagated.mean()(1), 20.0 * (1.0 - std::cos(0.05)), 1e-9);
    EXPECT_NEAR(propagated.mean()(2), 0.05, 1e-12);
}

// snippet: input-noise-tag
struct Slip : Emrys::Linear<1> {};
// end snippet: input-noise-tag

TEST(PagesProcessModels, AContinuousTimeModelPropagatesByItsMoments) {
    // snippet: input-noise
    auto const vehicle = Emrys::processModel(
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x) {
            using Emrys::block;
            using Emrys::diffBlock;
            T const heading = block<Heading>(inSpace, x)(0);
            T const speed = block<Speed>(inSpace, x)(0);
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Position>(outSpace, d) =
                Emrys::DifferenceVector<Position, T>{
                    speed * Eigen::numext::cos(heading),
                    speed * Eigen::numext::sin(heading)};
            // The slip, white noise, turns the heading by a gain of the
            // speed: its column of the Jacobian is L(x).
            diffBlock<Heading>(outSpace, d) =
                block<TurnRate>(inSpace, x) + speed * block<Slip>(inSpace, x);
            // The speed and the turn rate are random walks: their
            // derivatives are zero but for the noise on them.
            return d;
        },
        Emrys::returnsTimeDerivative(Emrys::IntegrationStep{0.1}),
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>,
            Emrys::path<Slip>),
        Emrys::writes(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>),
        Emrys::affine(Emrys::path<Slip>),
        Emrys::continuousNoise(
            Emrys::on<Slip>(0.001),
            Emrys::on<Speed>(0.1),
            Emrys::on<TurnRate>(0.01)));
    // end snippet: input-noise

    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 0.0, 2.0, 0.1},
        0.01 * Emrys::DifferenceMatrix<State>::Identity()};

    // snippet: continuous-time
    // The continuous-discrete unscented Kalman filter: the mean and the
    // covariance by their differential equations, integrated by the same
    // RK4 stages, each stage's expectations by the unscented transform.
    auto const moments =
        Emrys::propagate(Emrys::methods::unscented(), state, vehicle, 0.5);
    // The RK4 step as an ordinary model, its sigma points moved through
    // the step; blockwise() and fixedStep() take a model in this form.
    auto const points = Emrys::propagate(
        Emrys::methods::unscented(),
        state,
        Emrys::discretized(vehicle),
        0.5);
    // end snippet: continuous-time

    EXPECT_NEAR(moments.mean()(0), 20.0 * std::sin(0.05), 0.01);
    EXPECT_NEAR(points.mean()(0), 20.0 * std::sin(0.05), 0.01);
    // The slip adds about speed^2 qc dt to the heading's variance, beside the
    // prior's and the turn rate's.
    auto const linearized =
        Emrys::propagate(Emrys::methods::linearized(), state, vehicle, 0.5);
    double const turnRate = 0.01 * 0.25 + 0.01 * 0.5 * 0.5 * 0.5 / 3.0;
    double const added = (*linearized.covariance())(2, 2) - 0.01 - turnRate;
    EXPECT_NEAR(added, 4.0 * 0.001 * 0.5, 1e-4);
}

}  // namespace written

namespace linear {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

TEST(PagesProcessModels, ALinearTimeInvariantModelStepsExactly) {
    // snippet: linear-time-derivative
    // Constant velocity, dx/dt = A x + L w, w the white acceleration.
    Eigen::Matrix4d a = Eigen::Matrix4d::Zero();
    a.topRightCorner<2, 2>() = Eigen::Matrix2d::Identity();
    Eigen::Matrix<double, 4, 2> l = Eigen::Matrix<double, 4, 2>::Zero();
    l.bottomRows<2>() = Eigen::Matrix2d::Identity();
    auto const cv = Emrys::processModel(
        Emrys::linearTimeDerivative(a, l),
        Emrys::continuousNoise(
            Eigen::Matrix2d{0.1 * Eigen::Matrix2d::Identity()}));
    // end snippet: linear-time-derivative

    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, cv, 2.0);
    auto const builtIn = Emrys::propagate(
        Emrys::methods::linearized(),
        state,
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        2.0);
    EXPECT_LT((propagated.mean() - builtIn.mean()).norm(), 1e-12);
    EXPECT_LT((*propagated.covariance() - *builtIn.covariance()).norm(), 1e-12);
}

}  // namespace linear

namespace written {

TEST(PagesProcessModels, AModelMayReturnTheIncrementOfTheBlocksItWrites) {
    // snippet: unicycle-increment
    auto const unicycle = Emrys::processModel(
        // The function returns the increment of the blocks writes() names,
        // a vector in outSpace's differences built from
        // zeroDifferences<T>(outSpace) and filled by block;
        // returnsIncrement() applies it to each block with plus().
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            using Emrys::diffBlock;
            T const heading = block<Heading>(inSpace, x)(0);
            T const distance = dt * block<Speed>(inSpace, x)(0);
            auto const displacement = Emrys::DifferenceVector<Position, T>{
                distance * Eigen::numext::cos(heading),
                distance * Eigen::numext::sin(heading)};
            Emrys::DifferenceVector<Heading, T> const turn =
                dt * block<TurnRate>(inSpace, x);
            auto d = Emrys::zeroDifferences<T>(outSpace);
            diffBlock<Position>(outSpace, d) = displacement;
            diffBlock<Heading>(outSpace, d) = turn;
            return d;
        },
        Emrys::returnsIncrement(),
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Speed>,
            Emrys::path<TurnRate>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Heading>),
        Emrys::continuousNoise(Emrys::on<Heading>(0.01)));
    // end snippet: unicycle-increment

    auto const model = Emrys::blockwise(
        unicycle,
        Emrys::RandomWalk<Speed>{0.1},
        Emrys::RandomWalk<TurnRate>{0.01});
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 0.0, 2.0, 0.1},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const propagated =
        Emrys::propagate(Emrys::methods::linearized(), state, model, 0.5);
    EXPECT_NEAR(propagated.mean()(0), 1.0, 1e-12);
    EXPECT_NEAR(propagated.mean()(2), 0.05, 1e-12);
}

}  // namespace written

namespace inputs {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity, Bias>;

// snippet: input-tags
struct SpecificForce : Emrys::Linear<2> {};
struct Gravity : Emrys::Linear<2> {};

// end snippet: input-tags

TEST(PagesProcessModels, APropagationTakesItsInputsByTag) {
    auto const state = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.0, 0.0},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const accelerometer = Emrys::GaussianParams<SpecificForce>{
        Emrys::ValueVector<SpecificForce>{0.0, 9.81},
        0.01 * Emrys::DifferenceMatrix<SpecificForce>::Identity()};
    auto const g = Emrys::ValueVector<Gravity>{0.0, -9.81};

    // snippet: inputs
    auto const driven = Emrys::processModel(
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            Emrys::DifferenceVector<Velocity, T> const a =
                block<SpecificForce>(inSpace, x) + block<Gravity>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = block<Position>(inSpace, x)
                                         + dt * block<Velocity>(inSpace, x)
                                         + (dt * dt / 2) * a;
            block<Velocity>(outSpace, y) = block<Velocity>(inSpace, x) + dt * a;
            return y;
        },
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Velocity>,
            Emrys::path<SpecificForce>,
            Emrys::path<Gravity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>));
    auto const propagated = Emrys::propagate(
        Emrys::methods::unscented(),
        state,
        Emrys::blockwise(driven, Emrys::RandomWalk<Bias>{1e-8}),
        0.1,
        accelerometer,
        Emrys::sure<Gravity>(g));
    // end snippet: inputs

    // The force cancels gravity, so the velocity stays and the position
    // moves by it; the accelerometer's noise reaches the velocity.
    EXPECT_NEAR(propagated.mean()(0), 0.1, 1e-9);
    EXPECT_NEAR(propagated.mean()(2), 1.0, 1e-9);
    EXPECT_GT(propagated.covarianceLower()(2, 2), 1.0);
}

TEST(PagesProcessModels, AStepIsAScalarOrADuration) {
    auto const prior = Emrys::GaussianParams<Position>{
        Emrys::ValueVector<Position>{0.0, 0.0},
        Emrys::DifferenceMatrix<Position>::Identity()};
    auto filter = Emrys::KalmanFilter{Emrys::RandomWalk<Position>{1.0}, prior};

    // snippet: time-steps
    using namespace std::chrono_literals;
    filter.propagate(0.01);  // in the unit of the model's parameters
    filter.propagate(10ms);  // 0.01 seconds: 10 / 1000 in the filter's scalar
    // end snippet: time-steps

    EXPECT_NEAR(filter.state().covarianceLower()(0, 0), 1.02, 1e-12);
}

}  // namespace inputs

namespace shared {

struct Position : Emrys::Linear<1> {};
struct Velocity : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity>;

TEST(PagesProcessModels, AStepCarriesAnInputThroughTheUpdate) {
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 1.0},
        Emrys::DifferenceMatrix<State>::Identity()};
    auto const z = Eigen::Vector<double, 1>{0.12};

    // snippet: shared-input
    // The process noise on the position and the velocity, then the fix's.
    struct Noises : Emrys::Linear<3> {};
    Eigen::Vector2d const s{0.002, 0.01};  // E[w v^T]
    Emrys::DifferenceMatrix<Noises> noise =
        Emrys::DifferenceMatrix<Noises>::Zero();
    noise.topLeftCorner<2, 2>() = Eigen::Matrix2d{{1e-4, 0.0}, {0.0, 0.01}};
    noise.topRightCorner<2, 1>() = s;
    noise.bottomLeftCorner<1, 2>() = s.transpose();
    noise(2, 2) = 0.04;
    auto const noises = Emrys::GaussianParams<Noises>{noise};

    auto const motion = Emrys::processModel(
        []<typename T>(
            auto const & inSpace,
            auto const & outSpace,
            auto const & x,
            double dt) {
            using Emrys::block;
            auto const w = block<Noises>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            block<Position>(outSpace, y) = block<Position>(inSpace, x)
                                         + dt * block<Velocity>(inSpace, x)
                                         + w.template head<1>();
            block<Velocity>(outSpace, y) =
                block<Velocity>(inSpace, x) + w.template segment<1>(1);
            return y;
        },
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Velocity>,
            Emrys::path<Noises>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>));
    auto const fix = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            using Emrys::block;
            return Eigen::Vector<T, 1>{
                block<Position>(inSpace, x)(0) + block<Noises>(inSpace, x)(2)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Noises>));

    auto filter = Emrys::KalmanFilter{motion, prior};
    auto const stepped = filter.step(
        0.1,
        Emrys::observe(Emrys::methods::linearized(), fix, z),
        noises);
    if (!stepped) {
        // The innovation covariance was not positive definite, and the
        // state is the propagation.
        return;
    }
    // end snippet: shared-input

    ASSERT_TRUE(stepped->accepted);
    // The Kalman filter whose gain takes the cross-covariance,
    // K = (P H^T + S) / (H P H^T + R + 2 H S), in plain Eigen.
    Eigen::Matrix2d const f{{1.0, 0.1}, {0.0, 1.0}};
    Eigen::Vector2d mean = f * Eigen::Vector2d{0.0, 1.0};
    Eigen::Matrix2d cov = f * f.transpose() + noise.topLeftCorner<2, 2>();
    double const innovation = cov(0, 0) + 0.04 + 2 * s(0);
    Eigen::Vector2d const gain = (cov.col(0) + s) / innovation;
    mean += gain * (z(0) - mean(0));
    cov -= gain * innovation * gain.transpose();
    EXPECT_TRUE(filter.state().mean().isApprox(mean, 1e-12));
    Eigen::Matrix2d const actual =
        filter.state().covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(actual.isApprox(cov, 1e-12));
}

}  // namespace shared

}  // namespace
