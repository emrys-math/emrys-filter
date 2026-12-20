// The carries in the square-root form's iterated update ([covariance-carries], [iterated-update]): it agrees
// with a KalmanFilter over the covariance form under each carry. The U-D form is in carries_iterated_ud.cpp.

#include <gtest/gtest.h>

#include "Models/carries_iterated_problem.h"

using namespace EmrysTest::CarriesIterated;

namespace
{

TYPED_TEST_SUITE(CarriesForms, testing::Types<ToSqrt>);

// The square-root form's iterated update agrees with a KalmanFilter over the covariance form under each carry, as
// expectIteratedAgreesUnderEachCarry() says.
TYPED_TEST(CarriesForms, IteratedAgreesUnderEachCarry)
{
    expectIteratedAgreesUnderEachCarry<TypeParam>();
}

}  // namespace
