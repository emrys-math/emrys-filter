// A model on an attitude that returns its Jacobian with its step propagates by it in the covariance and square-root
// forms as differentiation would ([returned-jacobians], [gaussian-forms]); the square-root information form is in
// sqrt_info_filter_returned_jacobian.cpp. Headers under
// test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h, Models/FormSteps.h, Models/ProcessModel.h.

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
using Emrys::KalmanFilter;
using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterAttitude;

// A model that returns its Jacobian with its step [returned-jacobians], a gyroscope turning an
// attitude by a sure rate less a bias, propagates by that Jacobian under Linearized and needs no
// differentiation: the Kalman filter equals the one that differentiates the same model without it,
// to rounding, and the square-root Kalman filter equals the Kalman filter, over four steps of large turns
// with a direction update after each. An uncertain rate goes through the transform, which with no
// uncertainty in the rate gives the same propagation, and so does any method other than Linearized.
TEST(SqrtFilters, AReturnedJacobianMatchesDifferentiation)
{
    using Rate = Eigen::Vector3d;
    using SureRate = decltype(Emrys::sure<GyroRate>(Rate{}));
    using UncertainRate = GaussianParams<GyroRate>;
    using Model = decltype(makeGyroModel<GyroTurn>());
    using Differentiated = decltype(makeGyroModel<DifferentiatedGyroTurn>());
    static_assert(propagatesByReturnedJacobian<methods::Linearized, Model, SureRate>);
    static_assert(!propagatesByReturnedJacobian<methods::Linearized, Differentiated, SureRate>);
    static_assert(!propagatesByReturnedJacobian<methods::Linearized, Model, UncertainRate>);
    static_assert(!propagatesByReturnedJacobian<methods::Unscented<>, Model, SureRate>);

    auto const expectSame = [](GaussianParams<GyroState> const & actual, GaussianParams<GyroState> const & expected) {
        EXPECT_LT(Emrys::minus(GyroState{}, actual.mean(), expected.mean()).norm(), 1e-12);
        EXPECT_LT((actual.covarianceLower() - expected.covarianceLower()).norm(), 1e-12);
    };
    auto kalman = KalmanFilter{makeGyroModel<GyroTurn>(), makeGyroInitial()};
    auto differentiated = KalmanFilter{makeGyroModel<DifferentiatedGyroTurn>(), makeGyroInitial()};
    auto root = SqrtKalmanFilter{makeGyroModel<GyroTurn>(), toSqrt(makeGyroInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        Rate const turning = 0.4 * k * Rate{0.6, -0.3, 0.8};
        auto const rate = Emrys::sure<GyroRate>(turning);
        auto const uncertain = UncertainRate{turning, Eigen::Matrix3d::Zero()};
        auto const throughTheTransform =
            Emrys::propagate(methods::linearized(), kalman.state(), kalman.model(), 0.5, uncertain);
        kalman.propagate(0.5, rate);
        differentiated.propagate(0.5, rate);
        ASSERT_TRUE(root.propagate(0.5, rate));
        expectSame(differentiated.state(), kalman.state());
        expectSame(throughTheTransform, kalman.state());
        expectSameState(root.state(), kalman.state(), 1e-9);

        auto const direction = makeDirection<methods::Linearized, Attitude>(k);
        auto const expected = kalman.update(direction);
        auto const fromDifferentiated = differentiated.update(direction);
        auto const fromRoot = root.update(direction);
        ASSERT_TRUE(expected && fromDifferentiated && fromRoot);
        EXPECT_NEAR(fromDifferentiated->logLikelihood(), expected->logLikelihood(), 1e-9);
        EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), 1e-9);
    }
}
