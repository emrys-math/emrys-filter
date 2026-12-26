// The order of a propagation's factors under the sigma-point methods in the square-root form
// ([rao-blackwellized-core], [gaussian-forms]), as rb_forms_order.cpp tests it for the linearized one, with a positive
// and a negative center weight. Headers under test: Filters/RbForms.h, Distributions/PointForms.h,
// Models/FormSteps.h.

#include "Filters/rb_forms_order.h"

using namespace EmrysTest::RbFormsOrder;

// The square-root form's sigma points lie on the axes of the covariance form's, its Cholesky factor, so the bent step
// gives the same moments; a negative center weight has its term subtracted from the covariance, put in the order too.
TEST(RbFormsOrderPoints, SigmaPointsAreConditionedOnTheSame)
{
    auto const negative = methods::unscented<0.5, 0.0>();
    expectOrdersAgree<First>(toRoot, methods::cubature(), "cubature, first");
    expectOrdersAgree<Middle>(toRoot, methods::cubature(), "cubature, middle");
    expectOrdersAgree<Last>(toRoot, methods::cubature(), "cubature, last");
    expectOrdersAgree<First>(toRoot, negative, "negative center, first");
    expectOrdersAgree<Middle>(toRoot, negative, "negative center, middle");
    expectOrdersAgree<Last>(toRoot, negative, "negative center, last");
}
