// The ranging benchmark's allocation test against mherb/kalman for the UKF at the small size (mherb_allocation.h).
// mherb_allocation.h says why each has a translation unit of its own.

#include "mherb_allocation.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAllocationTests
{

using Cases = MherbCasesAt<Small, FilterKind::Ukf>;

INSTANTIATE_TYPED_TEST_SUITE_P(SmallUkf, RangingMherbAllocation, Cases);

}  // namespace Ranging::MherbAllocationTests
