// A model on an attitude that returns its Jacobian with its step propagates by it in the square-root information form
// as in the covariance form ([returned-jacobians], [gaussian-forms]); the covariance and square-root forms are in
// sqrt_filter_returned_jacobian.cpp. Headers under test: Filters/SqrtInfoFilter.h, Models/FormSteps.h,
// Models/ProcessModel.h.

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
using Emrys::SqrtInfoFilter;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;
using namespace EmrysTest::SqrtFilterAttitude;

// A model that returns its Jacobian with its step [returned-jacobians], a gyroscope turning an attitude by a sure rate
// less a bias, propagates by that Jacobian in the square-root information filter as in the Kalman filter, over four
// steps of large turns with a direction update after each.
TEST(SqrtInfoFilter, AReturnedJacobianMatchesTheKalmanFilter)
{
    using Rate = Eigen::Vector3d;
    auto kalman = KalmanFilter{makeGyroModel<GyroTurn>(), makeGyroInitial()};
    auto info = SqrtInfoFilter{makeGyroModel<GyroTurn>(), toSqrtInfo(makeGyroInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        auto const rate = Emrys::sure<GyroRate>(Rate{0.4 * k * Rate{0.6, -0.3, 0.8}});
        kalman.propagate(0.5, rate);
        ASSERT_TRUE(info.propagate(0.5, rate));
        expectSameState(info.state(), kalman.state(), 1e-9);

        auto const direction = makeDirection<methods::Linearized, Attitude>(k);
        auto const expected = kalman.update(direction);
        auto const fromInfo = info.update(direction);
        ASSERT_TRUE(expected && fromInfo);
        EXPECT_NEAR(fromInfo->logLikelihood(), expected->logLikelihood(), 1e-9);
    }
}
