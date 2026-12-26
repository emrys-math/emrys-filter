// The order of a propagation's factors under the second-order method ([rao-blackwellized-core], [gaussian-forms]), as
// rb_forms_order.cpp tests it for the linearized one. Headers under test: Filters/RbForms.h,
// Distributions/PointForms.h, Models/FormSteps.h, Models/UdSteps.h.

#include "Filters/rb_forms_order.h"

using namespace EmrysTest::RbFormsOrder;

TEST(RbFormsOrderSecond, ABlockThatIsFirstIsConditionedOnTheSame)
{
    expectBothFormsAgree<First>(methods::secondOrder(), "second-order, first");
}

TEST(RbFormsOrderSecond, ABlockBetweenTheOthersIsConditionedOnTheSame)
{
    expectBothFormsAgree<Middle>(methods::secondOrder(), "second-order, middle");
}

TEST(RbFormsOrderSecond, ABlockThatIsLastIsConditionedOnTheSame)
{
    expectBothFormsAgree<Last>(methods::secondOrder(), "second-order, last");
}
