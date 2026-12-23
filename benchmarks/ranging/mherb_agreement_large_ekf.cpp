// The ranging benchmark's agreement tests against mherb/kalman for the EKF at the large size (mherb_agreement.h).
// mherb_agreement.h says why each has a translation unit of its own.

#include "mherb_agreement.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAgreementTests
{

using AgreementCases = MherbAgreementCasesAt<Large, FilterKind::Ekf>;

INSTANTIATE_TYPED_TEST_SUITE_P(LargeEkf, RangingMherbTest, AgreementCases);

INSTANTIATE_TYPED_TEST_SUITE_P(LargeEkf, RangingMherbDisagreementTest, MherbDisagreementCaseAt<Large>);

}  // namespace Ranging::MherbAgreementTests
