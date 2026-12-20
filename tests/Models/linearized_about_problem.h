#pragma once

// What the tests of linearizedAbout() share (tests/Models/linearized_about*.cpp, [linearization-reference]).

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include "Models/iterated_problem.h"

#include <cmath>
#include <cstddef>

using namespace EmrysTest::IteratedProblem;

namespace EmrysTest::LinearizedAbout
{

// A point near the target at (4, 3), away from the poor prior's mean, to linearize about.
Vector4 const nearTarget{3.8, 2.9, 0.9, 0.6};

// Whether two Gaussians in the same space have the same mean and covariance, to tolerance.
template <typename A, typename B>
void
expectSameGaussian(A const & a, B const & b, double tolerance)
{
    EXPECT_LE((a.mean() - b.mean()).norm(), tolerance);
    EXPECT_LE((a.covarianceLower() - b.covarianceLower()).norm(), tolerance);
}

}  // namespace EmrysTest::LinearizedAbout
