// A step of the Kalman filter that propagates and updates in one call, KalmanFilter::step() (Filters/KalmanFilter.h),
// carrying each uncertain input with the state through the update, so that a measurement model that reads the input
// sees its correlation with the propagated state: one reading that drives the dynamics and enters the measurement,
// and process noise correlated with the measurement noise, as one input over both noises. The references are the
// Kalman filter in plain Eigen: on the state augmented with the input, and in the form with the cross-covariance
// of the two noises in the gain (#69).

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace methods = Emrys::methods;

namespace
{

struct Position : Linear<1>
{};

struct Velocity : Linear<1>
{};

using State = Composite<Position, Velocity>;

// A measured change of velocity over the step, such as an integrated accelerometer's.
struct Odometry : Linear<1>
{};

// The process noise on the position and the velocity, then the measurement noise, as one input.
struct Noises : Linear<3>
{};

using Vector1 = Eigen::Matrix<double, 1, 1>;

double const timeStep = 0.5;

GaussianParams<State>
makePrior()
{
    return {State{}, Eigen::Vector2d{1.0, -0.5}, Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}}};
}

// The velocity changes by the odometry over the step, and the position moves by the velocity it had.
auto const driven = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double step) {
        auto y = Emrys::zeros<T>(outSpace);
        Emrys::block<Position>(outSpace, y) =
            Emrys::block<Position>(inSpace, x) + step * Emrys::block<Velocity>(inSpace, x);
        Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + Emrys::block<Odometry>(inSpace, x);
        return y;
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
);

// A sensor whose reading is the position plus half the odometry, with noise of variance 0.2.
auto const slip = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return Eigen::Matrix<T, 1, 1>{
            Emrys::block<Position>(inSpace, x)(0) + T(0.5) * Emrys::block<Odometry>(inSpace, x)(0)
        };
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Odometry>),
    Emrys::additiveNoise(Vector1{0.2})
);

GaussianParams<Odometry> const odometry{Vector1{0.25}, Vector1{0.4}};
Vector1 const reading{1.1};

// The Kalman filter on [position, velocity, odometry] in plain Eigen: the odometry held through the step, then
// the reading of the position and the odometry; the state's block of the result.
GaussianParams<State>
augmentedReference()
{
    auto const prior = makePrior();
    Eigen::Vector3d mean;
    mean << prior.mean(), 0.25;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov.topLeftCorner<2, 2>() = Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}};
    cov(2, 2) = 0.4;
    Eigen::Matrix3d const f{{1.0, timeStep, 0.0}, {0.0, 1.0, 1.0}, {0.0, 0.0, 1.0}};
    mean = f * mean;
    cov = f * cov * f.transpose();
    Eigen::RowVector3d const h{1.0, 0.0, 0.5};
    double const s = h * cov * h.transpose() + 0.2;
    Eigen::Vector3d const gain = cov * h.transpose() / s;
    mean += gain * (reading(0) - h * mean);
    cov -= gain * s * gain.transpose();
    return {State{}, mean.head<2>(), cov.topLeftCorner<2, 2>()};
}

void
expectNear(GaussianParams<State> const & actual, GaussianParams<State> const & expected, char const * name)
{
    EXPECT_TRUE(actual.mean().isApprox(expected.mean(), 1e-12)) << name << "\n" << actual.mean().transpose();
    Eigen::Matrix2d const actualCov = actual.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const expectedCov = expected.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(actualCov.isApprox(expectedCov, 1e-12)) << name << "\n" << actualCov;
}

}  // namespace

// One odometry reading drives the velocity and enters the measurement: step() equals the Kalman filter on the
// state augmented with it, exactly for these linear models under each method, the propagation by the filter's
// and the update by the measurement's.
TEST(CorrelatedInputs, SharedInputEqualsTheAugmentedFilter)
{
    auto const expected = augmentedReference();
    auto const check = [&](auto const & propagation, auto const & update, char const * name) {
        auto filter = Emrys::KalmanFilter{driven, makePrior(), propagation};
        auto const result = filter.step(timeStep, Emrys::observe(update, slip, reading), odometry);
        ASSERT_TRUE(result) << name;
        EXPECT_TRUE(result->accepted) << name;
        expectNear(filter.state(), expected, name);
    };
    check(methods::linearized(), methods::linearized(), "linearized");
    check(methods::unscented(), methods::unscented(), "unscented");
    check(methods::linearized(), methods::cubature(), "linearized, then cubature");
}

// The same reading given to propagate() and to observe() is taken as two independent draws, so the two calls'
// posterior differs from the step's, which counts it once.
TEST(CorrelatedInputs, TwoCallsCountTheInputTwice)
{
    auto filter = Emrys::KalmanFilter{driven, makePrior()};
    filter.propagate(timeStep, odometry);
    ASSERT_TRUE(filter.update(Emrys::observe(methods::linearized(), slip, reading, odometry)));
    auto const expected = augmentedReference();
    EXPECT_GT((filter.state().covarianceLower() - expected.covarianceLower()).cwiseAbs().maxCoeff(), 1e-3);
}

// A fixed-step model carries the input as the model it was made from does over its step.
TEST(CorrelatedInputs, FixedStepCarriesTheInput)
{
    auto filter = Emrys::KalmanFilter{Emrys::fixedStep(driven, timeStep), makePrior()};
    auto const result = filter.step(Emrys::observe(methods::linearized(), slip, reading), odometry);
    ASSERT_TRUE(result);
    expectNear(filter.state(), augmentedReference(), "fixed step");
}

// Process noise w on the position and the velocity correlated with the measurement noise v of a position fix,
// E[w v^T] = S, given as one input over both: the filter equals the Kalman filter in the form whose gain takes the
// cross-covariance, K = (P H^T + S)(H P H^T + R + H S + S^T H^T)^{-1}, written in plain Eigen.
TEST(CorrelatedInputs, CorrelatedNoiseEqualsTheCrossCovarianceGain)
{
    Eigen::Matrix2d const q{{0.05, 0.01}, {0.01, 0.2}};
    Eigen::Vector2d const s{0.03, -0.04};
    double const r = 0.3;
    Eigen::Matrix3d noiseCov;
    noiseCov << q, s, s.transpose(), r;
    auto const noises = GaussianParams<Noises>{Eigen::Vector3d::Zero(), noiseCov};
    auto const noisy = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double step) {
            auto const w = Emrys::block<Noises>(inSpace, x);
            auto y = Emrys::zeros<T>(outSpace);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + step * Emrys::block<Velocity>(inSpace, x) + w.template head<1>();
            Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + w.template segment<1>(1);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Noises>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto const fix = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{Emrys::block<Position>(inSpace, x)(0) + Emrys::block<Noises>(inSpace, x)(2)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Noises>)
    );

    auto const prior = makePrior();
    Eigen::Matrix2d const f{{1.0, timeStep}, {0.0, 1.0}};
    Eigen::RowVector2d const h{1.0, 0.0};
    Eigen::Vector2d mean = f * prior.mean();
    Eigen::Matrix2d cov = f * Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}} * f.transpose() + q;
    double const innovation = h * cov * h.transpose() + r + 2 * (h * s)(0);
    Eigen::Vector2d const gain = (cov * h.transpose() + s) / innovation;
    mean += gain * (reading(0) - h * mean);
    cov -= gain * innovation * gain.transpose();
    auto const expected = GaussianParams<State>{State{}, mean, cov};

    auto const check = [&](auto const & method, char const * name) {
        auto filter = Emrys::KalmanFilter{noisy, makePrior(), method};
        auto const result = filter.step(timeStep, Emrys::observe(method, fix, reading), noises);
        ASSERT_TRUE(result) << name;
        expectNear(filter.state(), expected, name);
    };
    check(methods::linearized(), "linearized");
    check(methods::unscented(), "unscented");
}

// With no uncertain input, step() is propagate() and then update(), to the bit.
TEST(CorrelatedInputs, WithoutAnInputIsTheTwoCalls)
{
    auto const model = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto const position = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix<double, 1, 1>::Identity())),
        Emrys::additiveNoise(Vector1{0.2})
    );
    auto stepped = Emrys::KalmanFilter{model, makePrior()};
    ASSERT_TRUE(stepped.step(timeStep, Emrys::observe(position, reading)));
    auto twice = Emrys::KalmanFilter{model, makePrior()};
    twice.propagate(timeStep);
    ASSERT_TRUE(twice.update(Emrys::observe(position, reading)));
    EXPECT_EQ(stepped.state().mean(), twice.state().mean());
    EXPECT_EQ(stepped.state().covarianceLower(), twice.state().covarianceLower());
}
