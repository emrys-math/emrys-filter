// The ranging benchmark's allocation test against mherb/kalman for the square-root EKF at the middle size
// (mherb_allocation.h). mherb_allocation.h says why each has a translation unit of its own.

#include "mherb_allocation.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAllocationTests
{

using Cases = MherbCasesAt<Middle, FilterKind::SqrtEkf>;

INSTANTIATE_TYPED_TEST_SUITE_P(MiddleSqrtEkf, RangingMherbAllocation, Cases);

}  // namespace Ranging::MherbAllocationTests
