// The square-root Kalman filter under Unscented, on a state of a fixed size past Eigen's small-product threshold
// ([allocation]), matches the Kalman recursion written in plain dynamic-size Eigen. Each form and method is a file of
// its own (large_fixed_forms.cpp, large_fixed_unscented.cpp, large_fixed_sqrt_info.cpp, and large_fixed_info.cpp),
// because the memory a test file takes to compile follows the filters it instantiates. Headers under test:
// Filters/SqrtKalmanFilter.h, Models/FormSteps.h.

#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>

#include <gtest/gtest.h>

#include "Filters/large_fixed_problem.h"

#include <cmath>

using Emrys::SqrtKalmanFilter;
using Emrys::toSqrt;

namespace methods = Emrys::methods;
using namespace EmrysTest::LargeFixed;

// The square-root Kalman filter under Unscented matches the recursion.
TEST(LargeFixed, UnscentedSqrtKalmanFilterMatchesTheRecursion)
{
    auto filter = SqrtKalmanFilter{makeModel(), toSqrt(makeInitial()).value(), methods::unscented()};
    for (int k = 1; k <= steps; ++k)
    {
        ASSERT_TRUE(filter.propagate(timeStep));
        ASSERT_TRUE(filter.update(makeFix(fixAt(k), methods::unscented())));
    }
    expectRecursion(filter.state(), steps, tolerance);
}
