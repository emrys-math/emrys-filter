// The order of a propagation's factors ([rao-blackwellized-core], [gaussian-forms]): a step that gives its factors in
// the order their conditioning reads conditions the rest on the sampled block as one that gives them in the state's
// order and factors them again, and as the covariance form does, with the sampled block first, between the others, and
// last, for a linearized step and for one with a cached transition. The other files named rb_forms_order_* have the
// other methods, apart to bound the memory each takes to compile. Headers under test: Filters/RbForms.h,
// Distributions/PointForms.h, Models/FormSteps.h, Models/UdSteps.h.

#include "Filters/rb_forms_order.h"

using namespace EmrysTest::RbFormsOrder;

TEST(RbFormsOrder, ABlockThatIsFirstIsConditionedOnTheSame)
{
    expectBothFormsAgree<First>(methods::linearized(), "linearized, first");
}

TEST(RbFormsOrder, ABlockBetweenTheOthersIsConditionedOnTheSame)
{
    expectBothFormsAgree<Middle>(methods::linearized(), "linearized, middle");
}

TEST(RbFormsOrder, ABlockThatIsLastIsConditionedOnTheSame)
{
    expectBothFormsAgree<Last>(methods::linearized(), "linearized, last");
}

TEST(RbFormsOrder, AStepByItsTransitionIsConditionedOnTheSame)
{
    expectAffineStepAgrees<First>(toRoot, "root, first");
    expectAffineStepAgrees<Middle>(toRoot, "root, middle");
    expectAffineStepAgrees<Last>(toRoot, "root, last");
    expectAffineStepAgrees<First>(toFactors, "U-D, first");
    expectAffineStepAgrees<Middle>(toFactors, "U-D, middle");
    expectAffineStepAgrees<Last>(toFactors, "U-D, last");
}
