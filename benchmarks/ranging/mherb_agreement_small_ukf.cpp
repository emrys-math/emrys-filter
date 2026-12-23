// The ranging benchmark's agreement tests against mherb/kalman for the UKF at the small size (mherb_agreement.h).
// mherb_agreement.h says why each has a translation unit of its own.

#include "mherb_agreement.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAgreementTests
{

using UkfCase = ::testing::Types<KindCase<Small, FilterKind::Ukf>>;

INSTANTIATE_TYPED_TEST_SUITE_P(SmallUkf, RangingMherbUnscentedTest, UkfCase);

INSTANTIATE_TYPED_TEST_SUITE_P(SmallUkf, RangingMherbLinearProblemTest, ::testing::Types<Small>);

}  // namespace Ranging::MherbAgreementTests
