// The ranging benchmark's allocation test against mherb/kalman for the EKF at the large size (mherb_allocation.h).
// mherb_allocation.h says why each has a translation unit of its own.

#include "mherb_allocation.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAllocationTests
{

using Cases = MherbCasesAt<Large, FilterKind::Ekf>;

INSTANTIATE_TYPED_TEST_SUITE_P(LargeEkf, RangingMherbAllocation, Cases);

}  // namespace Ranging::MherbAllocationTests
