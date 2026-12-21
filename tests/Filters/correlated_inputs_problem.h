#pragma once

// What the tests of the uncertain inputs carried through a step share (tests/Filters/correlated_inputs.cpp,
// tests/Filters/correlated_inputs_continuous.cpp, tests/Filters/correlated_input_sqrt.cpp,
// tests/Filters/correlated_input_ud.cpp, tests/Filters/correlated_input_info.cpp,
// tests/Filters/correlated_input_sqrt_info.cpp, tests/Filters/correlated_particles.cpp,
// tests/Filters/correlated_rb_particles.cpp): a position and a velocity driven by one odometry reading that the
// measurement also reads, the process and measurement noises as one correlated input, and the references in plain
// Eigen.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

namespace EmrysTest::CorrelatedInputs
{

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;

namespace methods = Emrys::methods;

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

inline double const timeStep = 0.5;

inline GaussianParams<State>
makePrior()
{
    return {State{}, Eigen::Vector2d{1.0, -0.5}, Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}}};
}

// The velocity changes by the odometry over the step, and the position moves by the velocity it had.
inline auto const driven = Emrys::processModel(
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

// driven with additive process noise on the position and the velocity.
template <typename Noise>
auto
drivenWith(Noise const & noise)
{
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
}

// A sensor whose reading is the position plus half the odometry, with noise of variance 0.2.
inline auto const slip = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return Eigen::Matrix<T, 1, 1>{
            Emrys::block<Position>(inSpace, x)(0) + T(0.5) * Emrys::block<Odometry>(inSpace, x)(0)
        };
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Odometry>),
    Emrys::additiveNoise(Vector1{0.2})
);

inline GaussianParams<Odometry> const odometry{Vector1{0.25}, Vector1{0.4}};
inline Vector1 const reading{1.1};

// The Kalman filter on [position, velocity, odometry] in plain Eigen: the odometry held through the step, then
// the reading of the position and the odometry; the state's block of the result.
inline GaussianParams<State>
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

inline void
expectNear(GaussianParams<State> const & actual, GaussianParams<State> const & expected, char const * name)
{
    EXPECT_TRUE(actual.mean().isApprox(expected.mean(), 1e-12)) << name << "\n" << actual.mean().transpose();
    Eigen::Matrix2d const actualCov = actual.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const expectedCov = expected.covarianceLower().selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(actualCov.isApprox(expectedCov, 1e-12)) << name << "\n" << actualCov;
}

// The process noise on the position and the velocity correlated with the noise of a position fix, as one input.
inline GaussianParams<Noises>
makeNoises()
{
    Eigen::Matrix3d noiseCov;
    noiseCov << 0.05, 0.01, 0.03, 0.01, 0.2, -0.04, 0.03, -0.04, 0.3;
    return {Eigen::Vector3d::Zero(), noiseCov};
}

// The process noise's covariance Q, its cross-covariance S with the measurement noise, and the measurement noise's
// variance R, from makeNoises().
inline Eigen::Matrix2d
processCovariance()
{
    return makeNoises().covarianceLower().topLeftCorner<2, 2>().selfadjointView<Eigen::Lower>();
}

inline Eigen::Vector2d
crossCovariance()
{
    return makeNoises().covarianceLower().block<1, 2>(2, 0).transpose();
}

inline double
fixVariance()
{
    return makeNoises().covarianceLower()(2, 2);
}

// The Kalman filter in plain Eigen whose gain takes the cross-covariance of the noises,
// K = (P H^T + S)(H P H^T + R + H S + S^T H^T)^{-1}, over the step and the position fix.
inline GaussianParams<State>
crossCovarianceReference()
{
    Eigen::Vector2d const s = crossCovariance();
    auto const prior = makePrior();
    Eigen::Matrix2d const f{{1.0, timeStep}, {0.0, 1.0}};
    Eigen::RowVector2d const h{1.0, 0.0};
    Eigen::Vector2d mean = f * prior.mean();
    Eigen::Matrix2d cov = f * Eigen::Matrix2d{{2.0, 0.3}, {0.3, 0.5}} * f.transpose() + processCovariance();
    double const innovation = h * cov * h.transpose() + fixVariance() + 2 * (h * s)(0);
    Eigen::Vector2d const gain = (cov * h.transpose() + s) / innovation;
    mean += gain * (reading(0) - h * mean);
    cov -= gain * innovation * gain.transpose();
    return {State{}, mean, cov};
}

inline auto const noisy = Emrys::processModel(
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
inline auto const processNoisy = Emrys::processModel(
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

inline auto const fix = Emrys::measurementModel(
    []<typename T>(auto const & inSpace, auto const &, auto const & x) {
        return Eigen::Matrix<T, 1, 1>{Emrys::block<Position>(inSpace, x)(0) + Emrys::block<Noises>(inSpace, x)(2)};
    },
    Emrys::reads(Emrys::path<Position>, Emrys::path<Noises>)
);

// The process noise w alone, carried as an input to processNoisy.
inline GaussianParams<ProcessNoise>
processNoise()
{
    return {Eigen::Vector2d::Zero(), processCovariance()};
}

// The position fix with the correlated noises taken apart: the measurement noise as its regression on the process
// noise w, S^T Q^{-1} w, read from the input, plus noise of its own independent of w, of variance R - S^T Q^{-1} S.
// With processNoisy and processNoise() it is the same model as noisy, fix, and makeNoises(), with the measurement's
// own noise that the information forms' update takes the inverse of.
inline auto
regressedFix()
{
    Eigen::Vector2d const s = crossCovariance();
    Eigen::RowVector2d const regression = (processCovariance().ldlt().solve(s)).transpose();
    double const ownVariance = fixVariance() - (regression * s)(0);
    return Emrys::measurementModel(
        [regression]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const w = Emrys::block<ProcessNoise>(inSpace, x);
            return Eigen::Matrix<T, 1, 1>{
                Emrys::block<Position>(inSpace, x)(0) + T(regression(0)) * w(0) + T(regression(1)) * w(1)
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<ProcessNoise>),
        Emrys::additiveNoise(Vector1{ownVariance})
    );
}

// The state of filter, in any form, near expected.
template <typename Filter>
void
expectFormNear(Filter const & filter, GaussianParams<State> const & expected, char const * name, char const * form)
{
    auto const actual = Emrys::toGaussian(filter.state());
    ASSERT_TRUE(actual) << name << ", " << form;
    EXPECT_TRUE(actual->mean().isApprox(expected.mean(), 1e-10)) << name << ", " << form;
    Eigen::Matrix2d const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const expectedCov = expected.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_TRUE(actualCov.isApprox(expectedCov, 1e-10)) << name << ", " << form << "\n" << actualCov;
}

// The form that makeFilter(model) gives from makePrior() carries the input in its own factors through step(): with
// the shared odometry reading it equals the Kalman filter on the state augmented with the odometry, and with the
// correlated noises taken apart by regressedFix() the filter whose gain takes their cross-covariance.
template <typename MakeFilter>
void
expectFormCarriesTheInputs(MakeFilter const & makeFilter, char const * form)
{
    auto shared = makeFilter(driven);
    auto const sharedResult = shared.step(timeStep, Emrys::observe(methods::linearized(), slip, reading), odometry);
    ASSERT_TRUE(sharedResult) << "odometry, " << form;
    EXPECT_TRUE(sharedResult->accepted) << "odometry, " << form;
    expectFormNear(shared, augmentedReference(), "odometry", form);

    auto regressed = makeFilter(processNoisy);
    auto const regressedResult =
        regressed.step(timeStep, Emrys::observe(methods::linearized(), regressedFix(), reading), processNoise());
    ASSERT_TRUE(regressedResult) << "correlated noises, regressed, " << form;
    EXPECT_TRUE(regressedResult->accepted) << "correlated noises, regressed, " << form;
    expectFormNear(regressed, crossCovarianceReference(), "correlated noises, regressed", form);
}

// A fixed-step model whose process model reads the carried input keeps its Q and its factor, padded with zeros on the
// input: the form that makeFilter(model) gives from makePrior() equals the Kalman filter on the state augmented with
// the input, with that Q added to the state's block, dense and diagonal noise alike.
template <typename MakeFilter>
void
expectFixedStepKeepsItsNoise(MakeFilter const & makeFilter, char const * form)
{
    auto const measurement = Emrys::observe(methods::linearized(), slip, reading);
    auto const check = [&](auto const & model, Eigen::Matrix2d const & q, char const * name) {
        auto filter = makeFilter(Emrys::fixedStep(model, timeStep));
        ASSERT_TRUE(filter.step(measurement, odometry)) << name << ", " << form;
        expectFormNear(filter, augmentedReference(q), name, form);
    };
    Eigen::Matrix2d const dense{{0.02, 0.005}, {0.005, 0.03}};
    check(drivenWith(dense), dense, "dense");
    Eigen::Vector2d const variances{0.02, 0.03};
    check(drivenWith(variances.asDiagonal()), Eigen::Matrix2d{variances.asDiagonal()}, "diagonal");
}

}  // namespace EmrysTest::CorrelatedInputs
