// Allocation control [allocation] of the square-root and U-D filters ([gaussian-forms]): on a bounded space their
// steps under Linearized and Unscented, the point sets, and the iterated update, and with a fixed-step model, allocate
// nothing. The information forms are in allocation_info_filters.cpp. Part of the allocation test target, built with
// EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces the global operator new.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>

#include <gtest/gtest.h>

#include "Spaces/unit_quaternion.h"
#include "allocation.h"
#include "allocation_forms_problem.h"

using namespace EmrysTest::Allocation;

using Emrys::SqrtKalmanFilter;
using Emrys::UdKalmanFilter;

using namespace EmrysTest::AllocationForms;

// The square-root Kalman filter propagates and updates without allocating, under Linearized, Iterated over Linearized
// and over Cubature, Unscented, and the sigma-point sets, and with a fixed-step model under Linearized and Unscented,
// as the Kalman filter does.
TEST(Allocation, SqrtKalmanFilterStepsWithoutAllocating)
{
    expectFormStepsAllocateNothing([](auto const & model, auto const &... methodArgument) {
        return SqrtKalmanFilter{model, Emrys::toSqrt(makeInitial()).value(), methodArgument...};
    });
}

// The U-D Kalman filter propagates and updates without allocating, under Linearized, Iterated over Linearized and over
// Cubature, Unscented, and the sigma-point sets, and with a fixed-step model under Linearized and Unscented, as the
// Kalman filter does.
TEST(Allocation, UdKalmanFilterStepsWithoutAllocating)
{
    expectFormStepsAllocateNothing([](auto const & model, auto const &... methodArgument) {
        return UdKalmanFilter{model, Emrys::toUd(makeInitial()).value(), methodArgument...};
    });
}
