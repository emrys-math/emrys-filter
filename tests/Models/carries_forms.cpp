// The carries in the square-root and U-D forms' updates ([covariance-carries]): carries::local(),
// carries::parent(), and carries::reset() as an argument of observe() in a SqrtKalmanFilter and a UdKalmanFilter
// under Linearized, each compared with a KalmanFilter over the covariance form, which Models/carries.cpp checks
// against the published invariant filters written out in plain Eigen. The state puts a pose between two linear
// blocks, so that the carry's matrix is the identity but at the pose's differences, and the landmarks are seen from
// the body with a bias of their own, far from the prior mean, so that the step is large and the three carries give
// three covariances. The sigma points are in carries_sigma_points.cpp and the iterated update in carries_iterated.cpp
// and carries_iterated_ud.cpp. The information forms refuse every carry but the reset: that is a compile error
// (Models/compile_errors.cpp).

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

TYPED_TEST(CarriesForms, LinearizedAgreesUnderEachCarry)
{
    expectAgrees<TypeParam>(methods::linearized(), methods::linearized(), carries::local());
    expectAgrees<TypeParam>(methods::linearized(), methods::linearized(), carries::parent());
    expectAgrees<TypeParam>(methods::linearized(), methods::linearized(), carries::reset());
}

// The three carries give three covariances here, so the agreement above is not that of one covariance.
TEST(CarriesForms, TheCarriesDifferAtThisStep)
{
    auto const covarianceAfter = [](auto const & carry) {
        auto filter = Emrys::SqrtKalmanFilter{hold(), *Emrys::toSqrt(prior())};
        EXPECT_TRUE(filter.update(Emrys::observe(methods::linearized(), sightings(), observed(), carry)).has_value());
        return Matrix14{Emrys::toGaussian(filter.state())->covarianceLower().template selfadjointView<Eigen::Lower>()};
    };
    Matrix14 const local = covarianceAfter(carries::local());
    Matrix14 const parent = covarianceAfter(carries::parent());
    Matrix14 const reset = covarianceAfter(carries::reset());
    EXPECT_GT((local - parent).norm(), 1e-3 * local.norm());
    EXPECT_GT((local - reset).norm(), 1e-3 * local.norm());
    EXPECT_GT((parent - reset).norm(), 1e-3 * local.norm());
    // The linear block before the pose keeps its covariance under every carry, whose matrix is the identity there.
    EXPECT_LT((local.topLeftCorner<2, 2>() - parent.topLeftCorner<2, 2>()).norm(), 1e-12);
}

}  // namespace
