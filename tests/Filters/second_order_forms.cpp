// The forms of the Kalman filter under methods::secondOrder() ([second-order-methods], [gaussian-forms]): propagating
// through a process model quadratic in the velocity and updated by a fix quadratic in the position and by range and
// bearing, the square-root, information, square-root information, and U-D filters equal the Kalman filter in state and
// log-likelihood over several steps, the root forms factoring Omega by its pair columns and the others taking it as a
// covariance, with the Hessians differentiated, written by the process model, and differenced at the sigma points.
// The closed forms are in Models/second_order.cpp.

#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>

#include <gtest/gtest.h>

#include "Filters/ud_filter.h"
#include "Models/second_order_problem.h"

using namespace EmrysTest::SecondOrderProblem;

namespace methods = Emrys::methods;

namespace
{

// Runs the Kalman filter and the other four forms from makeInitial() under model and method over four steps, each a
// propagation and updates by the quadratic fix and by range and bearing, and checks each form's state and
// log-likelihood against the Kalman filter's.
template <typename Model, typename Method>
void
expectFormsEqualKalman(Model const & model, Method const & method, double tolerance)
{
    auto kalman = Emrys::KalmanFilter{model, makeInitial(), method};
    auto root = Emrys::SqrtKalmanFilter{model, Emrys::toSqrt(makeInitial()).value(), method};
    auto info = Emrys::InfoFilter{model, Emrys::toInfo(makeInitial()).value(), method};
    auto rootInfo = Emrys::SqrtInfoFilter{model, Emrys::toSqrtInfo(makeInitial()).value(), method};
    auto ud = Emrys::UdKalmanFilter{model, Emrys::toUd(makeInitial()).value(), method};
    auto const expectEach = [&](auto const & expected, auto const &... actual) {
        ASSERT_TRUE(expected);
        (
            [&] {
                ASSERT_TRUE(actual);
                EXPECT_NEAR(actual->logLikelihood(), expected->logLikelihood(), tolerance);
            }(),
            ...
        );
        expectSameState(root.state(), kalman.state(), tolerance);
        expectSameState(info.state(), kalman.state(), tolerance);
        expectSameState(rootInfo.state(), kalman.state(), tolerance);
        expectSameState(ud.state(), kalman.state(), tolerance);
        EmrysTest::UdFilters::expectFactors(ud);
    };
    for (int k = 1; k <= 4; ++k)
    {
        kalman.propagate(timeStep);
        ASSERT_TRUE(root.propagate(timeStep));
        ASSERT_TRUE(info.propagate(timeStep));
        ASSERT_TRUE(rootInfo.propagate(timeStep));
        ASSERT_TRUE(ud.propagate(timeStep));
        expectSameState(root.state(), kalman.state(), tolerance);
        expectSameState(info.state(), kalman.state(), tolerance);
        expectSameState(rootInfo.state(), kalman.state(), tolerance);
        expectSameState(ud.state(), kalman.state(), tolerance);

        auto const fix = observe(method, quadraticFixModel(), fixAt(k));
        auto const expectedFix = kalman.update(fix);
        expectEach(expectedFix, root.update(fix), info.update(fix), rootInfo.update(fix), ud.update(fix));

        auto const rangeBearing = makeRangeBearing(rangeBearingAt(k), method);
        auto const expectedRange = kalman.update(rangeBearing);
        expectEach(
            expectedRange,
            root.update(rangeBearing),
            info.update(rangeBearing),
            rootInfo.update(rangeBearing),
            ud.update(rangeBearing)
        );
    }
}

}  // namespace

// The Hessians by automatic differentiation forward over forward.
TEST(SecondOrderForms, TheFormsEqualTheKalmanFilter)
{
    expectFormsEqualKalman(quadraticDrift(), methods::secondOrder(), 1e-9);
}

// The process model's Hessians written by its function, the measurements' differentiated.
TEST(SecondOrderForms, TheFormsEqualTheKalmanFilterWithWrittenHessians)
{
    expectFormsEqualKalman(writtenQuadraticDrift(), methods::secondOrder(), 1e-9);
}

// The Hessians from the differences at the sigma points, which each form takes along the root of the same covariance.
TEST(SecondOrderForms, TheFormsEqualTheKalmanFilterWithSigmaPointDifferences)
{
    expectFormsEqualKalman(quadraticDrift(), methods::secondOrder(Emrys::sigmaPointDifferences()), 1e-8);
}
