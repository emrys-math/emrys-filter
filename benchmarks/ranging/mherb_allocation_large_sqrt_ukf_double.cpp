// The ranging benchmark's allocation test against mherb/kalman for the square-root UKF at the large size in double
// (mherb_allocation.h). mherb_allocation.h says why each has a translation unit of its own.

#include "mherb_allocation.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::MherbAllocationTests
{

using SqrtUkfCase = ::testing::Types<KindCase<Large, FilterKind::SqrtUkf, double>>;

INSTANTIATE_TYPED_TEST_SUITE_P(LargeSqrtUkfDouble, RangingMherbAllocation, SqrtUkfCase);

}  // namespace Ranging::MherbAllocationTests
