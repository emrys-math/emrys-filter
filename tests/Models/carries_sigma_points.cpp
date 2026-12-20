// The carries in the square-root and U-D forms' updates by sigma points ([covariance-carries]): each agrees with a
// KalmanFilter over the covariance form under each carry.

#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include "Models/carries_forms_problem.h"

#include <Eigen/Geometry>

namespace carries = Emrys::carries;
namespace methods = Emrys::methods;
using namespace EmrysTest::CarriesForms;

namespace
{
TYPED_TEST_SUITE(CarriesForms, Forms);

// Under a sigma-point method every form spreads from the space's differences whatever the carry, the factor forms from
// their own factor, whose triangle the covariance form is given (decisions.md [sigma-point-axes]).
TYPED_TEST(CarriesForms, SigmaPointsAgreeUnderEachCarry)
{
    auto const spread = methods::spread(
        methods::cubature(),
        Emrys::roots::triangular<TypeParam::RootTriangle>(Emrys::roots::pivoted())
    );
    expectAgrees<TypeParam>(spread, methods::cubature(), carries::local());
    expectAgrees<TypeParam>(spread, methods::cubature(), carries::parent());
    expectAgrees<TypeParam>(spread, methods::cubature(), carries::reset());
}

}  // namespace
