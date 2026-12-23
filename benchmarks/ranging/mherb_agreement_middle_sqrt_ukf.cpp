// The ranging benchmark's agreement tests against mherb/kalman for the square-root UKF at the middle size
// (mherb_agreement.h). mherb_agreement.h says why each has a translation unit of its own.

#include "mherb_agreement.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAgreementTests
{

using SqrtUkfCase = ::testing::Types<KindCase<Middle, FilterKind::SqrtUkf>>;

INSTANTIATE_TYPED_TEST_SUITE_P(MiddleSqrtUkf, RangingMherbUnscentedTest, SqrtUkfCase);

}  // namespace Ranging::MherbAgreementTests
