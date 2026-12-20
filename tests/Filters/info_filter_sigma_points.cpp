// The information filter under Unscented and Cubature, which stands for the point sets (decisions.md
// [filters-and-recursions], [gaussian-forms]), spread from the form's axes ([sigma-point-axes]): on an affine model
// and on a range-bearing measurement it equals KalmanFilter in state, log-likelihood, and NIS.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"

#include <Eigen/LU>

#include <cmath>
#include <type_traits>

using namespace EmrysTest::FormFilters;
using Emrys::InfoFilter;
using Emrys::InfoGaussianParams;
using Emrys::KalmanFilter;
using Emrys::toInfo;

namespace methods = Emrys::methods;

namespace
{

template <typename Method>
class InfoFilterSigmaPointTest : public ::testing::Test
{};

// One method of each transform: Linearized, Unscented, and Cubature for the point sets, which share one transform
// (Cubature, SphericalSimplex, GaussHermite) and differ only in their points and weights.
using Methods = ::testing::Types<methods::Unscented<>, Emrys::methods::Cubature>;

}  // namespace

TYPED_TEST_SUITE(InfoFilterSigmaPointTest, Methods);

// Over five fixes, each method's propagate() and update() equal the Kalman filter's state,
// log-likelihood, and NIS to rounding: the propagation goes through the same moments, and the
// update adds the information the Kalman gain conditions on.
TYPED_TEST(InfoFilterSigmaPointTest, MatchesTheKalmanFilterOnAnAffineModel)
{
    auto kalman = KalmanFilter{makeModel(), makeInitial(), TypeParam{}};
    auto info = InfoFilter{makeModel(), toInfo(makeInitial()).value(), TypeParam{}};
    for (int k = 1; k <= 5; ++k)
    {
        kalman.propagate(timeStep);
        ASSERT_TRUE(info.propagate(timeStep));
        auto const expected = kalman.update(makeFix(fixAt(k), TypeParam{}));
        auto const actual = info.update(makeFix(fixAt(k), TypeParam{}));
        ASSERT_TRUE(expected && actual);
        EXPECT_TRUE(actual->accepted);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-10);
        EXPECT_NEAR(actual->branches[0].nis(), expected->branches[0].nis(), 1e-10);
        expectSameState(info.state(), kalman.state(), 1e-10);
    }
}

// Alternating a fix with a range-bearing measurement, whose innovation has a periodic bearing,
// every method equals the Kalman filter spread from the information form's axes to rounding: the statistical
// linearization the information update takes is the one the Kalman gain is made of, and both spread their sigma points
// from the upper-triangular root of the same covariance, R^-1, the information form's own axes ([sigma-point-axes]),
// the covariance form by naming them and the information form from the root it holds.
TYPED_TEST(InfoFilterSigmaPointTest, MatchesTheKalmanFilterOnRangeBearing)
{
    double const tolerance = 1e-9;
    auto const spread = spreadAsIn<InfoGaussianParams<State>>(TypeParam{});
    auto kalman = KalmanFilter{makeModel(), makeInitial(), spread};
    auto info = InfoFilter{makeModel(), toInfo(makeInitial()).value(), TypeParam{}};
    for (int k = 1; k <= 6; ++k)
    {
        kalman.propagate(timeStep);
        ASSERT_TRUE(info.propagate(timeStep));
        if (k % 2 == 0)
        {
            auto const expected = kalman.update(makeRangeBearing(rangeBearingAt(k), spread));
            auto const actual = info.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), tolerance);
        }
        else
        {
            ASSERT_TRUE(kalman.update(makeFix(fixAt(k), spread)));
            ASSERT_TRUE(info.update(makeFix(fixAt(k), TypeParam{})));
        }
        expectSameState(info.state(), kalman.state(), tolerance);
    }
}
