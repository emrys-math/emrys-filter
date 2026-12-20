// The square-root information filter on an attitude (decisions.md [filters-and-recursions], [gaussian-forms]): on a
// state with a unit quaternion SqrtInfoFilter equals the Kalman filter's reset; SqrtKalmanFilter's is in
// sqrt_filter_attitude.cpp. Headers under test: Filters/SqrtInfoFilter.h, Models/FormSteps.h.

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
using namespace EmrysTest::SqrtFilterAttitude;

// On a state with a unit quaternion the square-root information filter equals the Kalman filter, whose update resets
// the covariance to the tangent space at the moved mean [covariance-reset], by moving its reference by the inverse
// Jacobian.
TEST(SqrtInfoFilter, ResetOnAnAttitude)
{
    auto kalman = KalmanFilter{makeAttitudeModel(), makeAttitudeInitial()};
    auto info = SqrtInfoFilter{makeAttitudeModel(), toSqrtInfo(makeAttitudeInitial()).value()};
    for (int k = 1; k <= 4; ++k)
    {
        kalman.propagate(1.0);
        ASSERT_TRUE(info.propagate(1.0));
        auto const expected = kalman.update(makeDirection(k));
        auto const fromInfo = info.update(makeDirection(k));
        ASSERT_TRUE(expected && fromInfo);
        EXPECT_NEAR(fromInfo->logLikelihood(), expected->logLikelihood(), 1e-9);
        expectSameState(info.state(), kalman.state(), 1e-9);
    }
}
