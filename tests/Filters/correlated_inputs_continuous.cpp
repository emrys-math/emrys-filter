// A continuous-time model's step that carries an uncertain input through the update, KalmanFilter::step()
// (Filters/KalmanFilter.h, #69): against the filter whose state holds the input as a block the model holds. The
// discrete-time models are in correlated_inputs.cpp.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

#include <gtest/gtest.h>

#include "Filters/correlated_inputs_problem.h"

using namespace EmrysTest::CorrelatedInputs;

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

    // An odometry known exactly has no spread, so the linearization through the integrator takes no Jacobian of its
    // block: the propagation is the held filter's with the odometry's variance zero.
    Eigen::Matrix3d sureCov = heldCov;
    sureCov(2, 2) = 0.0;
    auto sureHeld = Emrys::KalmanFilter{holding, GaussianParams<Held>{Held{}, heldMean, sureCov}};
    sureHeld.propagate(timeStep);
    auto const sureHeldState = sureHeld.state();
    auto sureFilter = Emrys::KalmanFilter{accelerated, makePrior()};
    sureFilter.propagate(timeStep, Emrys::sure<Odometry>(odometry.mean()));
    expectNear(
        sureFilter.state(),
        GaussianParams<State>{
            State{},
            sureHeldState.mean().template head<2>(),
            sureHeldState.covarianceLower().template topLeftCorner<2, 2>()
        },
        "sure"
    );
}
