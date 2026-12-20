// The carries in the U-D form's iterated update ([covariance-carries], [iterated-update]): it agrees with a
// KalmanFilter over the covariance form under each carry. The square-root form is in carries_iterated.cpp.

#include <gtest/gtest.h>

#include "Models/carries_iterated_problem.h"

using namespace EmrysTest::CarriesIterated;

namespace
{

// A suite of its own: the program that holds carries_iterated.cpp registers CarriesForms for the square-root form.
template <typename To>
class CarriesFormsUd : public CarriesForms<To>
{};

TYPED_TEST_SUITE(CarriesFormsUd, testing::Types<ToUd>);

// The U-D form's iterated update agrees with a KalmanFilter over the covariance form under each carry, as
// expectIteratedAgreesUnderEachCarry() says.
TYPED_TEST(CarriesFormsUd, IteratedAgreesUnderEachCarry)
{
    expectIteratedAgreesUnderEachCarry<TypeParam>();
}

}  // namespace
