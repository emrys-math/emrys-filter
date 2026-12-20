// A fixed-step model of a model on an attitude that returns its Jacobian, with a sure input, propagates by that
// Jacobian in each form as differentiation would ([returned-jacobians], [fixed-step-models], [gaussian-forms]).
// Headers under test: Filters/InfoFilter.h, Models/FormSteps.h, Models/ProcessModel.h.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/sqrt_filter_attitude_problem.h"

#include <functional>

using namespace EmrysTest::FormFilters;

using Emrys::FixedStepModel;
using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::toInfo;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterAttitude;

// A fixed-step model whose function returns the Jacobian of its step [returned-jacobians] propagates
// by it with a sure input, as the same model given its step at each call does: the arithmetic is
// the same, the cached process noise being the model's own over the step, so the Kalman filter
// equals that filter exactly in place. propagate() equals it to rounding, since the compiler may
// fuse its multiply-adds otherwise, as GCC does on arm64, and so does the information filter.
// The fixed step differentiates where the function returns no Jacobian, a rate is
// uncertain, or the method is not Linearized, and differentiation gives the Jacobian to rounding.
// Four steps of large turns, with a direction update after each.
TEST(SqrtFilters, AFixedStepModelPropagatesByTheJacobianItsFunctionReturns)
{
    using Rate = Eigen::Vector3d;
    using SureRate = decltype(Emrys::sure<GyroRate>(Rate{}));
    using UncertainRate = GaussianParams<GyroRate>;
    using Model = decltype(makeGyroModel<GyroTurn>());
    using Fixed = FixedStepModel<GyroState, Model>;
    using Differentiated = FixedStepModel<GyroState, decltype(makeGyroModel<DifferentiatedGyroTurn>())>;
    using Unscented = FixedStepModel<GyroState, Model, methods::Unscented<>>;
    static_assert(!Fixed::ReadsOnlyState && !Fixed::FixesTransition);
    static_assert(propagatesByReturnedJacobian<Fixed::MethodType, Fixed::ModelType, SureRate>);
    static_assert(!propagatesByReturnedJacobian<Fixed::MethodType, Fixed::ModelType, UncertainRate>);
    static_assert(!propagatesByReturnedJacobian<Differentiated::MethodType, Differentiated::ModelType, SureRate>);
    static_assert(!propagatesByReturnedJacobian<Unscented::MethodType, Unscented::ModelType, SureRate>);

    constexpr double dt = 0.5;
    auto const fixed = Fixed{makeGyroModel<GyroTurn>(), GyroState{}, dt};
    auto const differentiatedModel = Differentiated{makeGyroModel<DifferentiatedGyroTurn>(), GyroState{}, dt};
    auto kalman = KalmanFilter{makeGyroModel<GyroTurn>(), makeGyroInitial()};
    auto fixedKalman = KalmanFilter{fixed, makeGyroInitial()};
    auto differentiated = KalmanFilter{differentiatedModel, makeGyroInitial()};
    auto info = InfoFilter{fixed, toInfo(makeGyroInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        auto const rate = Emrys::sure<GyroRate>(Rate{0.4 * k * Rate{0.6, -0.3, 0.8}});
        auto const returned = Emrys::propagate(fixedKalman.state(), fixed, rate);
        kalman.propagate(dt, rate);
        fixedKalman.propagate(rate);
        differentiated.propagate(rate);
        ASSERT_TRUE(info.propagate(rate));
        EXPECT_EQ(fixedKalman.state().mean(), kalman.state().mean());
        EXPECT_EQ(fixedKalman.state().covarianceLower(), kalman.state().covarianceLower());
        expectSameState(returned, kalman.state(), 1e-12);
        expectSameState(differentiated.state(), kalman.state(), 1e-12);
        expectSameState(info.state(), kalman.state(), 1e-9);

        auto const direction = makeDirection<methods::Linearized, Attitude>(k);
        ASSERT_TRUE(kalman.update(direction) && fixedKalman.update(direction));
        ASSERT_TRUE(differentiated.update(direction) && info.update(direction));
    }
}
