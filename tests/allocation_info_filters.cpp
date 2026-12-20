// Allocation control [allocation] of the information and square-root information filters ([gaussian-forms]): on a
// bounded space their steps under Linearized and Unscented, the point sets, and the iterated update, and with a
// fixed-step model, allocate nothing. The square-root and U-D forms are in allocation_form_filters.cpp. Part of the
// allocation test target, built with EIGEN_RUNTIME_NO_MALLOC; allocation.cpp replaces the global operator new.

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

using Emrys::InfoFilter;
using Emrys::SqrtInfoFilter;

using namespace EmrysTest::AllocationForms;

// The information filter propagates and updates without allocating, under Linearized, Iterated over Linearized and over
// Cubature, Unscented, and the sigma-point sets, and with a fixed-step model under Linearized and Unscented, as the
// Kalman filter does.
TEST(Allocation, InfoFilterStepsWithoutAllocating)
{
    expectFormStepsAllocateNothing([](auto const & model, auto const &... methodArgument) {
        return InfoFilter{model, Emrys::toInfo(makeInitial()).value(), methodArgument...};
    });
}

// The square-root information filter propagates and updates without allocating, under Linearized, Iterated over
// Linearized and over Cubature, Unscented, and the sigma-point sets, and with a fixed-step model under Linearized and
// Unscented, as the Kalman filter does.
TEST(Allocation, SqrtInfoFilterStepsWithoutAllocating)
{
    expectFormStepsAllocateNothing([](auto const & model, auto const &... methodArgument) {
        return SqrtInfoFilter{model, Emrys::toSqrtInfo(makeInitial()).value(), methodArgument...};
    });
}
