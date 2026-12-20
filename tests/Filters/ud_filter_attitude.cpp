// The U-D Kalman filter on an attitude (decisions.md [filters-and-recursions], [gaussian-forms]): UdKalmanFilter
// equals KalmanFilter on a state with a unit quaternion, whose update resets the factors. A model that returns its
// Jacobian is in ud_filter_returned_jacobian.cpp, and the other cases in ud_filter.cpp and ud_filter_methods.cpp,
// apart because the memory a test file takes to compile follows the filters it instantiates. Headers under test:
// Filters/UdKalmanFilter.h and Models/UdSteps.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/UdSteps.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/ud_filter.h"

using namespace EmrysTest::FormFilters;

using EmrysTest::UdFilters::expectFactors;

using Emrys::KalmanFilter;
using Emrys::toUd;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;

// On a state with a unit quaternion the U-D filter equals the Kalman filter, whose update resets the covariance to
// the tangent space at the moved mean [covariance-reset]: the U-D form carries U by the reset Jacobian and
// factorizes it again with the weights of D. Under Linearized and under Unscented, whose Kalman filter spreads from
// the U-D form's upper axes [sigma-point-axes].
TEST(UdFilter, ResetOnAnAttitude)
{
    auto const run = [](auto const & method) {
        auto const upper = spreadAsIn<Emrys::UdGaussianParams<Motion>>(method);
        auto kalman = KalmanFilter{makeAttitudeModel(), makeAttitudeInitial(), upper};
        auto ud = UdKalmanFilter{makeAttitudeModel(), toUd(makeAttitudeInitial()).value(), method};
        for (int k = 1; k <= 4; ++k)
        {
            kalman.propagate(1.0);
            ASSERT_TRUE(ud.propagate(1.0));
            auto const expected = kalman.update(makeDirection(k, upper));
            auto const actual = ud.update(makeDirection(k, method));
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
            expectSameState(ud.state(), kalman.state(), 1e-9);
            expectFactors(ud);
        }
        EXPECT_NEAR(ud.state().mean().template head<4>().norm(), 1.0, 1e-14);
    };
    run(methods::linearized());
    run(methods::unscented());
}
