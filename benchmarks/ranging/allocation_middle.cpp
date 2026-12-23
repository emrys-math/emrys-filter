// The ranging benchmark's allocation test (allocation.h) at the middle size. Each size has a
// translation unit of its own, so that each compiles within the memory of a CI runner.

#include "allocation.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::AllocationTests
{

INSTANTIATE_TYPED_TEST_SUITE_P(Middle, RangingAllocation, CasesAt<Middle>);

}  // namespace Ranging::AllocationTests
