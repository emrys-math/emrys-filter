// The ranging benchmark's agreement tests against mherb/kalman for the EKF at the small size (mherb_agreement.h).
// mherb_agreement.h says why each has a translation unit of its own. The float EKF agrees at this size, so it has no
// test of the disagreement.

#include "mherb_agreement.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAgreementTests
{

using AgreementCases = MherbAgreementCasesAt<Small, FilterKind::Ekf>;

INSTANTIATE_TYPED_TEST_SUITE_P(SmallEkf, RangingMherbTest, AgreementCases);

}  // namespace Ranging::MherbAgreementTests
