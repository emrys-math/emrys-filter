// The square-root filters on an attitude (decisions.md [filters-and-recursions], [gaussian-forms]): on a state with a
// unit quaternion SqrtKalmanFilter equals the Kalman filter's reset, and SqrtInfoFilter in
// sqrt_info_filter_attitude.cpp. A model that returns its Jacobian is in sqrt_filter_returned_jacobian.cpp and
// sqrt_info_filter_returned_jacobian.cpp, and its fixed step in sqrt_filter_fixed_step.cpp; the other cases are in
// sqrt_filters.cpp, sqrt_filter_singular.cpp, sqrt_filter_mixtures.cpp, sqrt_filter_linearized.cpp,
// sqrt_filter_unscented.cpp, and sqrt_filter_cubature.cpp, apart because the memory a test file takes to compile
// follows the filters it instantiates. Headers under test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h,
// Models/FormSteps.h.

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
using namespace EmrysTest::SqrtFilterAttitude;

// On a state with a unit quaternion the square-root Kalman filter equals the Kalman filter, whose update resets the
// covariance to the tangent space at the moved mean [covariance-reset], by resetting its factor.
TEST(SqrtFilters, ResetOnAnAttitude)
{
    auto kalman = KalmanFilter{makeAttitudeModel(), makeAttitudeInitial()};
    auto root = SqrtKalmanFilter{makeAttitudeModel(), toSqrt(makeAttitudeInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        kalman.propagate(1.0);
        ASSERT_TRUE(root.propagate(1.0));
        auto const expected = kalman.update(makeDirection(k));
        auto const fromRoot = root.update(makeDirection(k));
        ASSERT_TRUE(expected && fromRoot);
        EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), 1e-9);
        expectSameState(root.state(), kalman.state(), 1e-9);
    }
    EXPECT_NEAR(root.state().mean().head<4>().norm(), 1.0, 1e-14);
}
