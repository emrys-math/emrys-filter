// The U-D Kalman filter under each method (decisions.md [filters-and-recursions], [gaussian-forms]): on an affine
// model and on a range-bearing measurement UdKalmanFilter equals KalmanFilter under Linearized, Unscented, and
// Cubature, which stands for the point sets, with a fixed-step model too, in state,
// log-likelihood, NIS, and innovation covariance, under an Unscented with a negative center weight, about a
// linearizedAbout() reference, and under an Iterated method, the Kalman filter spreading its points from the U-D
// form's axes where the model is not affine ([sigma-point-axes]); and with the lower axes named it spreads the Kalman
// filter's own points. The other cases are in ud_filter.cpp,
// ud_filter_attitude.cpp, and ud_filter_returned_jacobian.cpp, apart because the memory a test file takes to compile
// follows the filters it instantiates. Headers under test: Filters/UdKalmanFilter.h and Models/UdSteps.h.

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/UdSteps.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "Filters/ud_filter.h"

using namespace EmrysTest::FormFilters;

using EmrysTest::UdFilters::expectFactors;

using Emrys::FixedStepModel;
using Emrys::KalmanFilter;
using Emrys::linearizedAbout;
using Emrys::toGaussian;
using Emrys::toUd;
using Emrys::UdGaussianParams;
using Emrys::UdKalmanFilter;

namespace methods = Emrys::methods;

namespace
{

template <typename Method>
class UdFilterMethodTest : public ::testing::Test
{};

// One method of each transform: Linearized, Unscented, and Cubature for the point sets, which share one transform
// (Cubature, SphericalSimplex, GaussHermite) and differ only in their points and weights.
using Methods = ::testing::Types<methods::Linearized, methods::Unscented<>, Emrys::methods::Cubature>;

// Runs steps of a position fix by method on the Kalman filter and on the U-D filter, propagating each with
// propagate, and checks the U-D filter's state, log-likelihood, NIS, and innovation covariance against the Kalman
// filter's at each step, the innovation covariance's lower triangle, the part the update forms.
template <typename Kalman, typename Ud, typename Method, typename Propagate>
void
expectMatchesTheKalmanFilter(
    Kalman & kalman,
    Ud & ud,
    Method const & method,
    Propagate propagate,
    int steps,
    double tolerance
)
{
    for (int k = 1; k <= steps; ++k)
    {
        propagate(kalman);
        ASSERT_TRUE(propagate(ud));
        expectSameState(ud.state(), kalman.state(), tolerance);
        auto const expected = kalman.update(makeFix(fixAt(k), method));
        auto const actual = ud.update(makeFix(fixAt(k), method));
        ASSERT_TRUE(expected && actual);
        EXPECT_TRUE(actual->accepted);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), tolerance);
        EXPECT_NEAR(actual->branches[0].nis(), expected->branches[0].nis(), tolerance);
        EXPECT_LT(
            (actual->branches[0].innovation.covarianceLower() - expected->branches[0].innovation.covarianceLower())
                .template triangularView<Eigen::Lower>()
                .toDenseMatrix()
                .norm(),
            tolerance
        );
        expectSameState(ud.state(), kalman.state(), tolerance);
        expectFactors(ud);
    }
}

// expectMatchesTheKalmanFilter() over a model that takes a step, on filters propagating by method.
template <typename Model, typename Method>
void
expectMatchesOverTheStep(Model const & model, Method const & method, int steps, double tolerance)
{
    auto kalman = KalmanFilter{model, makeInitial(), method};
    auto ud = UdKalmanFilter{model, toUd(makeInitial()).value(), method};
    expectMatchesTheKalmanFilter(
        kalman,
        ud,
        method,
        [](auto & filter) {
            return filter.propagate(timeStep);
        },
        steps,
        tolerance
    );
}

}  // namespace

TYPED_TEST_SUITE(UdFilterMethodTest, Methods);

// Over five fixes, each method's propagate() and update() in the U-D filter equal the Kalman filter's state,
// log-likelihood, NIS, and innovation covariance to rounding: the Gram-Schmidt factorization and the scalar updates
// factor the covariances the Kalman filter forms.
TYPED_TEST(UdFilterMethodTest, MatchesTheKalmanFilterOnAnAffineModel)
{
    expectMatchesOverTheStep(makeModel(), TypeParam{}, 5, 1e-10);
}

// Alternating a fix with a range-bearing measurement, whose innovation has a periodic bearing, the U-D filter and
// the Kalman filter spread from the U-D form's axes agree to rounding under each method: the U-D form spreads its
// sigma points from its own axes, its root U D^{1/2} as it is, the upper-triangular root of the covariance that the
// Kalman filter takes when it names them ([sigma-point-axes]).
TYPED_TEST(UdFilterMethodTest, MatchesTheKalmanFilterOnRangeBearing)
{
    auto const spread = spreadAsIn<UdGaussianParams<State>>(TypeParam{});
    auto kalman = KalmanFilter{makeModel(), makeInitial(), spread};
    auto ud = UdKalmanFilter{makeModel(), toUd(makeInitial()).value(), TypeParam{}};
    for (int k = 1; k <= 6; ++k)
    {
        kalman.propagate(timeStep);
        ASSERT_TRUE(ud.propagate(timeStep));
        if (k % 2 == 0)
        {
            auto const expected = kalman.update(makeRangeBearing(rangeBearingAt(k), spread));
            auto const actual = ud.update(makeRangeBearing(rangeBearingAt(k), TypeParam{}));
            ASSERT_TRUE(expected && actual);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
            EXPECT_NEAR(actual->branches[0].nis(), expected->branches[0].nis(), 1e-9);
        }
        else
        {
            ASSERT_TRUE(kalman.update(makeFix(fixAt(k), spread)));
            ASSERT_TRUE(ud.update(makeFix(fixAt(k), TypeParam{})));
        }
        expectSameState(ud.state(), kalman.state(), 1e-9);
        expectFactors(ud);
    }
}

// Named in spread(), the lower axes, cholesky(pivoted()), spread the U-D filter's points as the Kalman filter spreads
// its own, from the Cholesky factor, its root triangularized: alternating a fix with a range-bearing measurement under
// Unscented, the two agree to rounding, and the U-D filter's own axes give another posterior, since the rule does not
// integrate the range and bearing exactly ([sigma-point-axes]).
TEST(UdFilter, TheLowerAxesNamedSpreadTheKalmanFiltersPoints)
{
    auto const lower = methods::spread(methods::unscented(), Emrys::roots::cholesky(Emrys::roots::pivoted()));
    auto kalman = KalmanFilter{makeModel(), makeInitial(), methods::unscented()};
    auto ud = UdKalmanFilter{makeModel(), toUd(makeInitial()).value(), lower};
    auto own = UdKalmanFilter{makeModel(), toUd(makeInitial()).value(), methods::unscented()};
    for (int k = 1; k <= 4; ++k)
    {
        kalman.propagate(timeStep);
        ASSERT_TRUE(ud.propagate(timeStep));
        ASSERT_TRUE(own.propagate(timeStep));
        auto const expected = kalman.update(makeRangeBearing(rangeBearingAt(k), methods::unscented()));
        auto const actual = ud.update(makeRangeBearing(rangeBearingAt(k), lower));
        ASSERT_TRUE(own.update(makeRangeBearing(rangeBearingAt(k), methods::unscented())));
        ASSERT_TRUE(expected && actual);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
        expectSameState(ud.state(), kalman.state(), 1e-9);
    }
    auto const ownGaussian = toGaussian(own.state()).value();
    EXPECT_GT((ownGaussian.covarianceLower() - kalman.state().covarianceLower()).norm(), 1e-6);
}

// With a FixedStepModel the filter takes the model's method and propagates over its step, matching the Kalman
// filter under the cached transition, whose product with U is stacked beside the cached root of the noise, and
// under Unscented.
TEST(UdFilter, AFixedStepModelMatchesTheKalmanFilter)
{
    auto const check = [](auto const & model, auto const & method) {
        auto kalman = KalmanFilter{model, makeInitial()};
        auto ud = UdKalmanFilter{model, toUd(makeInitial()).value()};
        expectMatchesTheKalmanFilter(
            kalman,
            ud,
            method,
            [](auto & filter) {
                return filter.propagate();
            },
            4,
            1e-10
        );
    };
    check(FixedStepModel{makeModel(), State{}, timeStep}, methods::linearized());
    check(FixedStepModel{makeModel(), State{}, timeStep, methods::unscented<0.5>()}, methods::unscented<0.5>());
}

// An Unscented with alpha 0.5 and beta 0 gives the center point a negative covariance weight, so the U-D
// propagation subtracts its term from the formed covariance and factorizes that; the result still equals the
// Kalman filter's under the same method.
TEST(UdFilter, ANegativeCenterWeightPropagatesThroughTheFactorizedCovariance)
{
    auto const method = methods::unscented<0.5, 0.0>();
    auto const weights = Emrys::internal::sigmaWeights<double, 4>(method, 4);
    ASSERT_LT(weights.centerCov, 0.0);
    expectMatchesOverTheStep(makeModel(), method, 3, 1e-9);
}

// The update about a linearizedAbout() reference and the propagation about one equal the Kalman filter's about
// the same reference [linearization-reference], on a range-bearing measurement about a point away from the mean
// and on a step about the prior; and an Iterated update, under Linearized and under Cubature, equals the Kalman
// filter's spread from the U-D form's axes, the iterates placed by the root U D^{1/2}, the points at each spread from
// the upper-triangular root of its posterior, and the last linearization folded into the factors.
TEST(UdFilter, AReferenceAndAnIteratedMethodMatchTheKalmanFilter)
{
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    auto ud = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
    for (int k = 1; k <= 3; ++k)
    {
        GaussianParams<State> const prior = kalman.state();
        auto const before = linearizedAbout(prior);
        kalman.propagate(timeStep, before);
        ASSERT_TRUE(ud.propagate(timeStep, before));
        expectSameState(ud.state(), kalman.state(), 1e-10);

        Vector4 point = kalman.state().mean();
        point(0) += 0.3;
        point(1) -= 0.2;
        auto const about = linearizedAbout(point);
        auto const measurement = makeRangeBearing(rangeBearingAt(k), methods::linearized());
        auto const expected = kalman.update(measurement, about);
        auto const actual = ud.update(measurement, about);
        ASSERT_TRUE(expected && actual);
        EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-9);
        expectSameState(ud.state(), kalman.state(), 1e-9);
    }

    auto const check = [](auto const & method) {
        auto iteratedKalman = KalmanFilter{makeModel(), makeInitial()};
        auto iteratedUd = UdKalmanFilter{makeModel(), toUd(makeInitial()).value()};
        for (int k = 1; k <= 4; ++k)
        {
            iteratedKalman.propagate(timeStep);
            ASSERT_TRUE(iteratedUd.propagate(timeStep));
            auto const expected =
                iteratedKalman.update(makeRangeBearing(rangeBearingAt(k), spreadAsIn<UdGaussianParams<State>>(method)));
            auto const actual = iteratedUd.update(makeRangeBearing(rangeBearingAt(k), method));
            ASSERT_TRUE(expected && actual);
            EXPECT_EQ(actual->branches[0].iterations, expected->branches[0].iterations);
            EXPECT_EQ(actual->branches[0].converged, expected->branches[0].converged);
            EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), 1e-8);
            expectSameState(iteratedUd.state(), iteratedKalman.state(), 1e-8);
        }
    };
    check(methods::iterated(methods::linearized(), {.tolerance = 1e-10, .maxIterations = 20}));
    check(methods::iterated(methods::cubature(), {.tolerance = 1e-10, .maxIterations = 20}));
}
