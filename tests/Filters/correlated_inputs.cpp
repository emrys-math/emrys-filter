// A step of the Kalman filter that propagates and updates in one call, KalmanFilter::step() (Filters/KalmanFilter.h),
// carrying each uncertain input with the state through the update, so that a measurement model that reads the input
// sees its correlation with the propagated state: one reading that drives the dynamics and enters the measurement,
// and process noise correlated with the measurement noise, as one input over both noises. The references are the
// Kalman filter in plain Eigen: on the state augmented with the input, and in the form with the cross-covariance
// of the two noises in the gain (#69). The square-root, U-D, and information forms carry the input in their own
// factors, and equal the covariance form.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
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

// The process noise on the position and the velocity alone.
struct ProcessNoise : Linear<2>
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
augmentedReference(Eigen::Matrix2d const & q = Eigen::Matrix2d::Zero())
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
    cov.topLeftCorner<2, 2>() += q;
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

// The process noise on the position and the velocity correlated with the noise of a position fix, as one input.
GaussianParams<Noises>
makeNoises()
{
    Eigen::Matrix3d noiseCov;
    noiseCov << 0.05, 0.01, 0.03, 0.01, 0.2, -0.04, 0.03, -0.04, 0.3;
    return {Eigen::Vector3d::Zero(), noiseCov};
}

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

// The same dynamics, driven by the process noise alone.
auto const processNoisy = Emrys::processModel(
    []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double step) {
        auto const w = Emrys::block<ProcessNoise>(inSpace, x);
        auto y = Emrys::zeros<T>(outSpace);
        Emrys::block<Position>(outSpace, y) =
            Emrys::block<Position>(inSpace, x) + step * Emrys::block<Velocity>(inSpace, x) + w.template head<1>();
        Emrys::block<Velocity>(outSpace, y) = Emrys::block<Velocity>(inSpace, x) + w.template tail<1>();
        return y;
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<ProcessNoise>),
    Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>)
);

auto const fix = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return Eigen::Matrix<T, 1, 1>{Emrys::block<Position>(inSpace, x)(0) + Emrys::block<Noises>(inSpace, x)(2)};
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Noises>)
);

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
    auto const noises = makeNoises();
    Eigen::Matrix2d const q = noises.covarianceLower().topLeftCorner<2, 2>().selfadjointView<Eigen::Lower>();
    Eigen::Vector2d const s = noises.covarianceLower().block<1, 2>(2, 0).transpose();
    double const r = noises.covarianceLower()(2, 2);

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

// Every form carries the input in its own factors and equals the covariance form's step: with the shared odometry
// reading, and with the correlated noises. The information forms' update takes the inverse of the measurement's own
// noise, which a measurement whose noise is all in the input does not have; they take the correlated noises as the
// process noise w alone, carried, and the measurement noise as its regression on w, S^T Q^{-1} w, read from the
// input, plus noise of its own independent of w, of variance R - S^T Q^{-1} S, which is the same model.
TEST(CorrelatedInputs, EveryFormEqualsTheCovarianceForm)
{
    auto const expectEveryForm =
        [](auto const & expected, auto const & model, auto const & measurement, auto const & input, char const * name) {
            auto const compare = [&](auto filter, char const * form) {
                auto const result = filter.step(timeStep, measurement, input);
                ASSERT_TRUE(result) << name << ", " << form;
                EXPECT_TRUE(result->accepted) << name << ", " << form;
                auto const actual = Emrys::toGaussian(filter.state());
                ASSERT_TRUE(actual) << name << ", " << form;
                EXPECT_TRUE(actual->mean().isApprox(expected.mean(), 1e-10)) << name << ", " << form;
                Eigen::Matrix2d const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
                Eigen::Matrix2d const expectedCov = expected.covarianceLower().template selfadjointView<Eigen::Lower>();
                EXPECT_TRUE(actualCov.isApprox(expectedCov, 1e-10)) << name << ", " << form << "\n" << actualCov;
            };
            compare(Emrys::KalmanFilter{model, makePrior()}, "covariance");
            compare(Emrys::SqrtKalmanFilter{model, *Emrys::toSqrt(makePrior())}, "square root");
            compare(Emrys::UdKalmanFilter{model, *Emrys::toUd(makePrior())}, "U-D");
            compare(Emrys::InfoFilter{model, *Emrys::toInfo(makePrior())}, "information");
            compare(Emrys::SqrtInfoFilter{model, *Emrys::toSqrtInfo(makePrior())}, "square-root information");
        };
    expectEveryForm(
        augmentedReference(),
        driven,
        Emrys::observe(methods::linearized(), slip, reading),
        odometry,
        "odometry"
    );

    auto covariance = Emrys::KalmanFilter{noisy, makePrior()};
    ASSERT_TRUE(covariance.step(timeStep, Emrys::observe(methods::linearized(), fix, reading), makeNoises()));
    auto const expected = covariance.state();

    auto const noises = makeNoises();
    Eigen::Matrix2d const q = noises.covarianceLower().topLeftCorner<2, 2>().selfadjointView<Eigen::Lower>();
    Eigen::Vector2d const s = noises.covarianceLower().block<1, 2>(2, 0).transpose();
    Eigen::RowVector2d const regression = (q.ldlt().solve(s)).transpose();
    double const ownVariance = noises.covarianceLower()(2, 2) - (regression * s)(0);
    auto const processNoise = GaussianParams<ProcessNoise>{Eigen::Vector2d::Zero(), q};
    auto const regressed = Emrys::measurementModel(
        [regression]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const w = Emrys::block<ProcessNoise>(inSpace, x);
            return Eigen::Matrix<T, 1, 1>{
                Emrys::block<Position>(inSpace, x)(0) + T(regression(0)) * w(0) + T(regression(1)) * w(1)
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<ProcessNoise>),
        Emrys::additiveNoise(Vector1{ownVariance})
    );
    expectEveryForm(
        expected,
        processNoisy,
        Emrys::observe(methods::linearized(), regressed, reading),
        processNoise,
        "correlated noises, regressed"
    );
}

// A continuous-time model that reads the odometry as an acceleration over the step carries it as blockwise() holds a
// Constant beside it: its moment equations, or its linearization through the integrator, run over the state and the
// odometry together, with the odometry's derivative zero. That is the filter whose state holds the odometry as a block
// that the model holds, propagated and updated in two calls; its marginal is the step's state.
TEST(CorrelatedInputs, ContinuousTimeModelCarriesTheInput)
{
    using Held = Composite<Position, Velocity, Odometry>;
    auto const accelerated = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            Emrys::diffBlock<Position>(outSpace, d) = Emrys::block<Velocity>(inSpace, x);
            Emrys::diffBlock<Velocity>(outSpace, d) = Emrys::block<Odometry>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(Emrys::IntegrationStep{0.05}),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(Vector1{0.1}))
    );
    auto const holding = Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x) {
            auto d = Emrys::zeroDifferences<T>(outSpace);
            Emrys::diffBlock<Position>(outSpace, d) = Emrys::block<Velocity>(inSpace, x);
            Emrys::diffBlock<Velocity>(outSpace, d) = Emrys::block<Odometry>(inSpace, x);
            return d;
        },
        Emrys::returnsTimeDerivative(Emrys::IntegrationStep{0.05}),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
        Emrys::continuousNoise(Emrys::on<Velocity>(Vector1{0.1}))
    );
    auto const prior = makePrior();
    Eigen::Vector3d heldMean;
    heldMean << prior.mean(), odometry.mean();
    Eigen::Matrix3d heldCov = Eigen::Matrix3d::Zero();
    heldCov.topLeftCorner<2, 2>() = prior.covarianceLower().selfadjointView<Eigen::Lower>();
    heldCov(2, 2) = odometry.covarianceLower()(0, 0);

    auto const check = [&](auto const & method, char const * name) {
        auto held = Emrys::KalmanFilter{holding, GaussianParams<Held>{Held{}, heldMean, heldCov}, method};
        held.propagate(timeStep);
        ASSERT_TRUE(held.update(Emrys::observe(method, slip, reading))) << name;
        auto const heldState = held.state();
        auto const expected = GaussianParams<State>{
            State{},
            heldState.mean().template head<2>(),
            heldState.covarianceLower().template topLeftCorner<2, 2>()
        };
        auto filter = Emrys::KalmanFilter{accelerated, makePrior(), method};
        auto const result = filter.step(timeStep, Emrys::observe(method, slip, reading), odometry);
        ASSERT_TRUE(result) << name;
        expectNear(filter.state(), expected, name);
    };
    check(methods::linearized(), "linearized");
    check(methods::unscented(), "unscented");
    check(methods::cubature(), "cubature");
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

// A fixed-step model whose process model reads the carried input keeps its Q and its factor, padded with zeros on the
// input, and every form's step equals the Kalman filter on the state augmented with the input, with that Q added to
// the state's block, dense and diagonal noise alike.
TEST(CorrelatedInputs, FixedStepKeepsItsNoiseInEveryForm)
{
    auto const drivenWith = [](auto const & noise) {
        return Emrys::processModel(
            []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double step) {
                auto y = Emrys::zeros<T>(outSpace);
                Emrys::block<Position>(outSpace, y) =
                    Emrys::block<Position>(inSpace, x) + step * Emrys::block<Velocity>(inSpace, x);
                Emrys::block<Velocity>(outSpace, y) =
                    Emrys::block<Velocity>(inSpace, x) + Emrys::block<Odometry>(inSpace, x);
                return y;
            },
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Odometry>),
            Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
            Emrys::additiveNoise(noise)
        );
    };
    auto const measurement = Emrys::observe(methods::linearized(), slip, reading);
    auto const check = [&](auto const & model, Eigen::Matrix2d const & q, char const * name) {
        auto const expected = augmentedReference(q);
        auto const compare = [&](auto filter, char const * form) {
            ASSERT_TRUE(filter.step(measurement, odometry)) << name << ", " << form;
            auto const actual = Emrys::toGaussian(filter.state());
            ASSERT_TRUE(actual) << name << ", " << form;
            EXPECT_TRUE(actual->mean().isApprox(expected.mean(), 1e-10)) << name << ", " << form;
            Eigen::Matrix2d const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
            Eigen::Matrix2d const expectedCov = expected.covarianceLower().selfadjointView<Eigen::Lower>();
            EXPECT_TRUE(actualCov.isApprox(expectedCov, 1e-10)) << name << ", " << form << "\n" << actualCov;
        };
        auto const fixed = Emrys::fixedStep(model, timeStep);
        compare(Emrys::KalmanFilter{fixed, makePrior()}, "covariance");
        compare(Emrys::SqrtKalmanFilter{fixed, *Emrys::toSqrt(makePrior())}, "square root");
        compare(Emrys::UdKalmanFilter{fixed, *Emrys::toUd(makePrior())}, "U-D");
        compare(Emrys::InfoFilter{fixed, *Emrys::toInfo(makePrior())}, "information");
        compare(Emrys::SqrtInfoFilter{fixed, *Emrys::toSqrtInfo(makePrior())}, "square-root information");
    };
    Eigen::Matrix2d const dense{{0.02, 0.005}, {0.005, 0.03}};
    check(drivenWith(dense), dense, "dense");
    Eigen::Vector2d const variances{0.02, 0.03};
    check(drivenWith(variances.asDiagonal()), Eigen::Matrix2d{variances.asDiagonal()}, "diagonal");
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
