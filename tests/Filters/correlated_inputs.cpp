// A step of the Kalman filter that propagates and updates in one call, KalmanFilter::step() (Filters/KalmanFilter.h),
// carrying each uncertain input with the state through the update, so that a measurement model that reads the input
// sees its correlation with the propagated state: one reading that drives the dynamics and enters the measurement,
// and process noise correlated with the measurement noise, as one input over both noises. The references are the
// Kalman filter in plain Eigen: on the state augmented with the input, and in the form with the cross-covariance
// of the two noises in the gain (#69). The square-root, U-D, and information forms are in correlated_input_sqrt.cpp,
// correlated_input_ud.cpp, correlated_input_info.cpp, and correlated_input_sqrt_info.cpp, and a continuous-time model
// in correlated_inputs_continuous.cpp.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include "Filters/correlated_inputs_problem.h"

using namespace EmrysTest::CorrelatedInputs;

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
    auto const expected = crossCovarianceReference();
    auto const check = [&](auto const & method, char const * name) {
        auto filter = Emrys::KalmanFilter{noisy, makePrior(), method};
        auto const result = filter.step(timeStep, Emrys::observe(method, fix, reading), makeNoises());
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

// The covariance form takes the correlated noises apart as the information forms must, the measurement noise
// regressed on the process noise, and carries the shared odometry, through expectFormCarriesTheInputs(), which the
// other forms' files call with their own filters.
TEST(CorrelatedInputs, TheCovarianceFormCarriesTheInputs)
{
    expectFormCarriesTheInputs(
        [](auto const & model) {
            return Emrys::KalmanFilter{model, makePrior()};
        },
        "covariance"
    );
}

// A fixed-step model whose process model reads the carried input keeps its Q in the covariance form, dense and
// diagonal.
TEST(CorrelatedInputs, TheCovarianceFormKeepsAFixedStepsNoise)
{
    expectFixedStepKeepsItsNoise(
        [](auto const & model) {
            return Emrys::KalmanFilter{model, makePrior()};
        },
        "covariance"
    );
}

// Where only the measurement reads a carried input, the step is propagate() and then the update with the input given
// to the measurement, bitwise, and a fixed-step model's matrices stay in use.
TEST(CorrelatedInputs, MeasurementAloneReadsTheInput)
{
    auto const model = Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, timeStep);
    auto stepped = Emrys::KalmanFilter{model, makePrior()};
    ASSERT_TRUE(stepped.step(Emrys::observe(methods::linearized(), slip, reading), odometry));
    auto twice = Emrys::KalmanFilter{model, makePrior()};
    twice.propagate();
    ASSERT_TRUE(twice.update(Emrys::observe(methods::linearized(), slip, reading, odometry)));
    EXPECT_EQ(stepped.state().mean(), twice.state().mean());
    EXPECT_EQ(stepped.state().covarianceLower(), twice.state().covarianceLower());
}

namespace
{

// The step of driven, counting each copy made of it.
int stepCopies = 0;

struct CountedDrive
{
    CountedDrive() = default;

    CountedDrive(CountedDrive const &)
    {
        ++stepCopies;
    }

    CountedDrive(CountedDrive &&) noexcept = default;
    CountedDrive &
    operator=(CountedDrive const &) = default;
    CountedDrive &
    operator=(CountedDrive &&) noexcept = default;
    ~CountedDrive() = default;

    template <typename T, typename In, typename Out, typename X>
    auto
    operator()(In const & inSpace, Out const & outSpace, X const & x, double step) const
    {
        auto y = Emrys::zeros<T>(outSpace);
        Emrys::block<Position>(outSpace, y) =
            Emrys::block<Position>(inSpace, x) + step * Emrys::block<Velocity>(inSpace, x);
        Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + Emrys::block<Odometry>(inSpace, x);
        return y;
    }
};

}  // namespace

// A step that carries an input borrows the filter's process model for the step and copies it nowhere, under a time
// step and under a fixed step.
TEST(CorrelatedInputs, CarryingCopiesNoModel)
{
    auto const counted = Emrys::processModel(
        CountedDrive{},
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
    );
    auto const measurement = Emrys::observe(methods::linearized(), slip, reading);

    auto filter = Emrys::KalmanFilter{counted, makePrior()};
    stepCopies = 0;
    ASSERT_TRUE(filter.step(timeStep, measurement, odometry));
    EXPECT_EQ(stepCopies, 0);
    expectNear(filter.state(), augmentedReference(), "time step");

    auto fixed = Emrys::KalmanFilter{Emrys::fixedStep(counted, timeStep), makePrior()};
    stepCopies = 0;
    ASSERT_TRUE(fixed.step(measurement, odometry));
    EXPECT_EQ(stepCopies, 0);
    expectNear(fixed.state(), augmentedReference(), "fixed step");
}
