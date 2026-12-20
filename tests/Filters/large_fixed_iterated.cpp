// The iterated update on a state of a fixed size past Eigen's small-product threshold ([allocation]) matches the
// Kalman recursion written in plain dynamic-size Eigen. Headers under test: Models/IteratedUpdate.h.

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

using Emrys::KalmanFilter;

namespace methods = Emrys::methods;
using namespace EmrysTest::LargeFixed;

// The iterated update, which on an affine measurement stops at the Kalman update.
TEST(LargeFixed, IteratedMatchesTheRecursion)
{
    auto iterated = KalmanFilter{makeModel(), makeInitial()};
    for (int k = 1; k <= steps; ++k)
    {
        iterated.propagate(timeStep);
        ASSERT_TRUE(iterated.update(makeFix(fixAt(k), Emrys::methods::iterated(methods::linearized()))));
    }
    expectRecursion(iterated.state(), steps, tolerance);
}
