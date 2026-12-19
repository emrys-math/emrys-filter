// The square-root filters under each method (decisions.md [filters-and-recursions], [gaussian-forms]): on an affine
// model and on a range-bearing measurement SqrtKalmanFilter and SqrtInfoFilter equal KalmanFilter under Linearized,
// Unscented, and Cubature, which stands for the point sets, spread from each form's axes
// ([sigma-point-axes]), in state, log-likelihood, and NIS. The other cases are in sqrt_filters.cpp and
// sqrt_filter_attitude.cpp, apart because the memory a test file takes to compile follows the filters it instantiates.
// Headers under test: Filters/SqrtKalmanFilter.h, Filters/SqrtInfoFilter.h, Models/FormSteps.h.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/sqrt_filters.h"

using namespace EmrysTest::FormFilters;
using EmrysTest::SqrtFilters::expectBothMatchOverTheStep;

using Emrys::InfoFilter;
using Emrys::KalmanFilter;
using Emrys::SqrtInfoFilter;
using Emrys::SqrtInfoGaussianParams;
using Emrys::SqrtKalmanFilter;
using Emrys::toInfo;
using Emrys::toSqrt;
using Emrys::toSqrtInfo;

namespace methods = Emrys::methods;

namespace
{

template <typename Method>
class SqrtFilterMethodTest : public ::testing::Test
{};

// One method of each transform: Linearized, Unscented, and Cubature for the point sets, which share one transform
// (Cubature, SphericalSimplex, GaussHermite) and differ only in their points and weights.
using Methods = ::testing::Types<methods::Linearized, methods::Unscented<>, Emrys::methods::Cubature>;


}  // namespace

TYPED_TEST_SUITE(SqrtFilterMethodTest, Methods);

// Over five fixes, each method's propagate() and update() in both square-root filters equal the
// Kalman filter's state, log-likelihood, and NIS to rounding: the triangularizations factor the
// same covariances the Kalman filter forms.
TYPED_TEST(SqrtFilterMethodTest, MatchTheKalmanFilterOnAnAffineModel)
{
    expectBothMatchOverTheStep(makeModel(), TypeParam{}, 5, 1e-10);
}

// Alternating a fix with a range-bearing measurement, whose innovation has a periodic bearing,
// each form filter agrees to rounding under each method with the Kalman filter spread from the form's own axes
// ([sigma-point-axes]): the square-root filter with the Kalman filter itself, both spreading from the Cholesky factor,
// which the covariance form factorizes and the square-root form holds; and the two information filters with the
// Kalman filter spread from the upper-triangular root, R^-1, which they hold. The spherical simplex, whose result turns
// with the root more than the symmetric sets' do, shows it most.
TYPED_TEST(SqrtFilterMethodTest, MatchTheKalmanFilterOnRangeBearing)
{
    double const kalmanTolerance = 1e-9;
    auto const upper = spreadAsIn<SqrtInfoGaussianParams<State>>(TypeParam{});
    auto kalman = KalmanFilter{makeModel(), makeInitial(), TypeParam{}};
    auto upperKalman = KalmanFilter{makeModel(), makeInitial(), upper};
    auto root = SqrtKalmanFilter{makeModel(), toSqrt(makeInitial()).value(), TypeParam{}};
    auto rootInfo = SqrtInfoFilter{makeModel(), toSqrtInfo(makeInitial()).value(), TypeParam{}};
    auto info = InfoFilter{makeModel(), toInfo(makeInitial()).value(), TypeParam{}};
    for (int k = 1; k <= 6; ++k)
    {
        kalman.propagate(timeStep);
        upperKalman.propagate(timeStep);
        ASSERT_TRUE(root.propagate(timeStep));
        ASSERT_TRUE(rootInfo.propagate(timeStep));
        ASSERT_TRUE(info.propagate(timeStep));
        if (k % 2 == 0)
        {
            auto const expected = kalman.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            auto const upperExpected = upperKalman.update(makeRangeBearing(rangeBearingAt(k), upper));
            auto const fromRoot = root.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            auto const fromRootInfo = rootInfo.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            auto const fromInfo = info.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            ASSERT_TRUE(expected && upperExpected && fromRoot && fromRootInfo && fromInfo);
            EXPECT_NEAR(fromRoot->logLikelihood(), expected->logLikelihood(), kalmanTolerance);
            EXPECT_NEAR(fromRootInfo->logLikelihood(), upperExpected->logLikelihood(), kalmanTolerance);
            EXPECT_NEAR(fromInfo->logLikelihood(), upperExpected->logLikelihood(), kalmanTolerance);
        }
        else
        {
            ASSERT_TRUE(kalman.update(makeFix(fixAt(k), TypeParam{})));
            ASSERT_TRUE(upperKalman.update(makeFix(fixAt(k), upper)));
            ASSERT_TRUE(root.update(makeFix(fixAt(k), TypeParam{})));
            ASSERT_TRUE(rootInfo.update(makeFix(fixAt(k), TypeParam{})));
            ASSERT_TRUE(info.update(makeFix(fixAt(k), TypeParam{})));
        }
        expectSameState(root.state(), kalman.state(), kalmanTolerance);
        expectSameState(rootInfo.state(), upperKalman.state(), kalmanTolerance);
        expectSameState(info.state(), upperKalman.state(), kalmanTolerance);
    }
}
