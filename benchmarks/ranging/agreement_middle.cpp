// The ranging benchmark's agreement tests (agreement.h) at the middle size. Each size has a
// translation unit of its own, so that each compiles within the memory of a CI runner.

#include "agreement.h"
#include "cases.h"
#include "scenario.h"

#include <gtest/gtest.h>

namespace Ranging::AgreementTests
{

INSTANTIATE_TYPED_TEST_SUITE_P(Middle, RangingTest, CasesAt<Middle>);

}  // namespace Ranging::AgreementTests
